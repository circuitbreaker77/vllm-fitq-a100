# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 vllm-fitq-a100 contributors
"""Advisory cross-chunk Engram prefetch (page-cache lookahead).

The n-gram row ids of a prefill token are a pure function of the request's
token history.  While the engine computes one prefill chunk, a background
thread can compute the local row ids of the next chunks from the prompt token
ids and ask the OS to pull those rows into the page cache before the layer
lookup reaches them.  This is advisory only: nothing here feeds the model.  A
wrong, late or missing prefetch costs time, never correctness, and any failure
is counted and disables the prefetcher instead of reaching the engine.

Two related default-off switches share this module:

* ``VLLM_ENGRAM_LOOKAHEAD=<chunks>`` (0..16, default 0 = off) enables the
  prefetcher; ``VLLM_ENGRAM_LOOKAHEAD_MODE`` is ``advise`` (``posix_fadvise``
  ``WILLNEED``, asynchronous kernel readahead) or ``read`` (``pread`` rows
  into a scratch buffer to fault them into page cache now).
* ``VLLM_ENGRAM_CHAIN_L1_L14=1`` records chain-pair counters for the
  always-used L1→L14 target order.  It is diagnostic only and does not change
  scheduling or create a stream: the model already issues both layers' lookups
  before the decoder layers on one shared prefetch stream.
* ``VLLM_ENGRAM_WARM_L1_SCALES=1`` is the diagnostic layer-1 scale warm at
  open.  With ``VLLM_ENGRAM_RESIDENT_SCALES=1`` (the default) the scale table
  is already loaded into host RAM at open and the flag only records
  ``resident_scales`` with no I/O; with resident scales disabled the flag
  warms the layer-1 local scale range in page cache.

The CPU hash below is a NumPy twin of the host ``NgramHashState`` Triton
kernel (compressed token map, sticky dead/image-sentinel blocking, pad id,
per-layer multipliers and prime bucket offsets; Apache-2.0, Copyright
contributors to the vLLM project); ``build_lookahead`` runs a short self-check
against an independent scalar reference before enabling.  The chain, L1 scale
warm and cross-chunk lookahead design ideas follow adrienbrault's
DeepSeek-V4.1 Flash recipe and domrockt's file-backed Engram lookahead; this
implementation is clean-room and no code was copied.
"""
from __future__ import annotations

import atexit
import functools
import json
import os
import sys
import threading
import time
import traceback
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, NamedTuple

import numpy as np

ENV = "VLLM_ENGRAM_LOOKAHEAD"
ENV_MODE = "VLLM_ENGRAM_LOOKAHEAD_MODE"
ENV_PIECE = "VLLM_ENGRAM_LOOKAHEAD_PIECE_TOKENS"
ENV_MIN_TOKENS = "VLLM_ENGRAM_LOOKAHEAD_MIN_TOKENS"
ENV_MAX_QUEUE = "VLLM_ENGRAM_LOOKAHEAD_MAX_QUEUE"
ENV_MAX_ERRORS = "VLLM_ENGRAM_LOOKAHEAD_MAX_ERRORS"
ENV_GAP_PAGES = "VLLM_ENGRAM_LOOKAHEAD_MERGE_GAP_PAGES"
ENV_CHAIN = "VLLM_ENGRAM_CHAIN_L1_L14"
ENV_WARM_SCALES = "VLLM_ENGRAM_WARM_L1_SCALES"
ENV_RESIDENT_SCALES = "VLLM_ENGRAM_RESIDENT_SCALES"

MODES = {"advise": 0, "read": 1}
MAX_CHUNKS = 16
PAGE_SIZE = 4096
DEFAULT_PIECE_TOKENS = 1024
DEFAULT_MIN_TOKENS = 256
DEFAULT_MAX_QUEUE = 64
DEFAULT_MAX_ERRORS = 16
DEFAULT_GAP_PAGES = 0
LOOKAHEAD_TARGET_STATS = (
    "calls",
    "pieces",
    "tokens",
    "rows",
    "ranges",
    "bytes",
    "ns",
)

Truthy = ("1", "true", "on", "yes")
Falsy = ("0", "false", "off", "no")


class Settings(NamedTuple):
    chunks: int
    mode: int
    mode_name: str
    piece_tokens: int
    min_tokens: int
    max_queue: int
    max_errors: int
    merge_gap_pages: int
    chain_l1_l14: bool
    warm_l1_scales: bool
    off_reason: str
    problems: tuple[str, ...]


def _parse_bool(name: str, env: Mapping[str, str], default: bool, problems: list[str]) -> bool:
    raw = env.get(name)
    if raw is None or str(raw).strip() == "":
        return default
    text = str(raw).strip().lower()
    if text in Truthy:
        return True
    if text in Falsy:
        return False
    problems.append(f"{name}={raw!r} is not a boolean (0|1), using {int(default)}")
    return default


def _parse_int(
    name: str,
    env: Mapping[str, str],
    default: int,
    lo: int,
    hi: int,
    problems: list[str],
) -> int:
    raw = env.get(name)
    if raw is None or str(raw).strip() == "":
        return default
    try:
        value = int(str(raw).strip())
    except ValueError:
        problems.append(f"{name}={raw!r} is not an integer, using {default}")
        return default
    if value < lo:
        problems.append(f"{name}={raw!r} is below {lo}, using {lo}")
        return lo
    if value > hi:
        problems.append(f"{name}={raw!r} is above {hi}, using {hi}")
        return hi
    return value


def read_settings(env: Mapping[str, str] | None = None) -> Settings:
    """Parse the lookahead environment; never raises and never logs."""
    env = os.environ if env is None else env
    problems: list[str] = []
    chunks = 0
    off_reason = ""
    raw = env.get(ENV)
    if raw is None or str(raw).strip() == "":
        off_reason = f"{ENV} is not set"
    else:
        value: int | None
        try:
            value = int(str(raw).strip())
        except ValueError:
            value = None
            off_reason = f"{ENV}={raw!r} is not an integer (expected 0..{MAX_CHUNKS})"
            problems.append(off_reason)
        if value is not None:
            if value < 0:
                off_reason = f"{ENV}={raw!r} is negative (expected 0..{MAX_CHUNKS})"
                problems.append(off_reason)
            elif value == 0:
                off_reason = f"{ENV}=0"
            elif value > MAX_CHUNKS:
                chunks = MAX_CHUNKS
                problems.append(f"{ENV}={raw!r} is above the maximum, using {MAX_CHUNKS}")
            else:
                chunks = value
    mode_name = "advise"
    raw = env.get(ENV_MODE)
    if raw is not None and str(raw).strip() != "":
        text = str(raw).strip().lower()
        if text in MODES:
            mode_name = text
        else:
            problems.append(
                f"{ENV_MODE}={raw!r} is not one of {'|'.join(MODES)}, using advise"
            )
    piece_tokens = _parse_int(ENV_PIECE, env, DEFAULT_PIECE_TOKENS, 1, 16384, problems)
    min_tokens = _parse_int(ENV_MIN_TOKENS, env, DEFAULT_MIN_TOKENS, 0, 1 << 20, problems)
    max_queue = _parse_int(ENV_MAX_QUEUE, env, DEFAULT_MAX_QUEUE, 1, 1024, problems)
    max_errors = _parse_int(ENV_MAX_ERRORS, env, DEFAULT_MAX_ERRORS, 1, 1000, problems)
    gap_pages = _parse_int(ENV_GAP_PAGES, env, DEFAULT_GAP_PAGES, 0, 64, problems)
    chain = _parse_bool(ENV_CHAIN, env, False, problems)
    warm_scales = _parse_bool(ENV_WARM_SCALES, env, False, problems)
    return Settings(
        chunks=chunks,
        mode=MODES[mode_name],
        mode_name=mode_name,
        piece_tokens=piece_tokens,
        min_tokens=min_tokens,
        max_queue=max_queue,
        max_errors=max_errors,
        merge_gap_pages=gap_pages,
        chain_l1_l14=chain,
        warm_l1_scales=warm_scales,
        off_reason=off_reason,
        problems=tuple(problems),
    )


def read_bool_env(name: str, default: bool = False, env: Mapping[str, str] | None = None) -> bool:
    """Read a boolean plugin env variable with the C++ parser's fallback semantics."""
    env = os.environ if env is None else env
    raw = env.get(name)
    if raw is None or str(raw).strip() == "":
        return default
    text = str(raw).strip().lower()
    if text in Falsy:
        return False
    if text in Truthy:
        return True
    return default


def resolve_warm_l1_scales(env: Mapping[str, str] | None = None) -> bool:
    return read_bool_env(ENV_WARM_SCALES, False, env)


def resolve_resident_scales(env: Mapping[str, str] | None = None) -> bool:
    return read_bool_env(ENV_RESIDENT_SCALES, True, env)


def exc_summary(exc: BaseException | None = None, frames: int = 4) -> str:
    """One-line exception summary with the innermost source frames."""
    try:
        if exc is None:
            exc = sys.exc_info()[1]
        if exc is None:
            return "unknown error"
        head = "".join(traceback.format_exception_only(type(exc), exc)).strip().replace("\n", " | ")
        tb = traceback.extract_tb(exc.__traceback__)[-frames:]
        where = " < ".join(
            f"{os.path.basename(f.filename)}:{f.lineno} {f.name}" for f in reversed(tb)
        )
        return f"{head} [{where}]" if where else head
    except Exception:  # noqa: BLE001
        return "error (no summary available)"


class NgramHasher:
    """Vectorised NumPy model of the host n-gram hash kernel for one rank."""

    def __init__(
        self,
        *,
        token_map: np.ndarray,
        pad_id: int,
        multipliers: np.ndarray,
        primes: np.ndarray,
        offsets: np.ndarray,
        dead_token: int,
        layer_ids: Sequence[int] | None = None,
    ) -> None:
        self.token_map = np.ascontiguousarray(token_map, dtype=np.int32)
        if self.token_map.ndim != 1 or self.token_map.size == 0:
            raise ValueError(f"token_map must be a non-empty 1-D array, got {self.token_map.shape}")
        self.pad_id = int(pad_id)
        self.dead_token = int(dead_token)
        self.multipliers = np.ascontiguousarray(multipliers, dtype=np.int64)
        if self.multipliers.ndim != 2 or self.multipliers.shape[1] < 2:
            raise ValueError(f"multipliers must be [layers, max_ngram>=2], got {self.multipliers.shape}")
        self.num_layers, self.max_ngram = self.multipliers.shape
        num_cols_mult = self.max_ngram - 1
        self.primes = np.ascontiguousarray(primes, dtype=np.int64).reshape(self.num_layers, -1)
        self.offsets = np.ascontiguousarray(offsets, dtype=np.int64).reshape(self.num_layers, -1)
        if self.primes.shape != self.offsets.shape:
            raise ValueError(
                f"primes {self.primes.shape} and offsets {self.offsets.shape} shapes differ"
            )
        if self.primes.shape[1] == 0 or self.primes.shape[1] % num_cols_mult:
            raise ValueError(
                f"hash columns {self.primes.shape[1]} are not a multiple of max_ngram-1={num_cols_mult}"
            )
        if int((self.primes <= 0).any()):
            raise ValueError("hash primes must all be positive")
        self.heads = self.primes.shape[1] // num_cols_mult
        self.cols = self.primes.shape[1]
        self.layer_ids = tuple(
            int(x) for x in (layer_ids if layer_ids is not None else range(self.num_layers))
        )
        if len(self.layer_ids) != self.num_layers:
            raise ValueError(
                f"layer_ids has {len(self.layer_ids)} entries, multipliers has {self.num_layers}"
            )

    @property
    def lookback_depth(self) -> int:
        return self.max_ngram - 1

    def hash_positions(
        self,
        tokens: np.ndarray,
        start: int,
        end: int,
        layer: int,
        col0: int,
        ncols: int,
    ) -> np.ndarray:
        """Row ids of positions ``[start, end)``, columns ``[col0, col0+ncols)``.

        ``tokens`` is a 1-D integer window whose index 0 is the earliest token
        the slice [start, end) may look back to (or the request start).  The
        returned array is int32 ``[end-start, ncols]``.
        """
        n = int(end) - int(start)
        if n <= 0:
            return np.empty((0, int(ncols)), dtype=np.int32)
        tokens = np.asarray(tokens)
        if tokens.ndim != 1:
            raise ValueError("tokens must be 1-D")
        if start < 0 or end > tokens.shape[0]:
            raise ValueError(f"token window {tokens.shape} too small for positions [{start}, {end})")
        if not 0 <= layer < self.num_layers:
            raise ValueError(f"layer {layer} outside 0..{self.num_layers - 1}")
        if col0 < 0 or ncols < 0 or col0 + ncols > self.cols:
            raise ValueError(f"column slice [{col0}, {col0 + ncols}) outside 0..{self.cols}")
        out = np.empty((n, int(ncols)), dtype=np.int32)
        positions = np.arange(start, end, dtype=np.int64)
        rolling = np.zeros(n, dtype=np.int64)
        blocked = np.zeros(n, dtype=bool)
        vocab_n = self.token_map.shape[0]
        for shift in range(self.max_ngram):
            idx = positions - shift
            negative = idx < 0
            safe = np.where(negative, 0, idx)
            tok = tokens[safe].astype(np.int64, copy=False)
            in_range = (~negative) & (tok >= 0) & (tok < vocab_n)
            dead = (~negative) & ((tok == self.dead_token) | ~in_range)
            blocked = blocked | negative | dead
            compressed = np.where(
                in_range,
                self.token_map[np.clip(tok, 0, vocab_n - 1)].astype(np.int64, copy=False),
                self.pad_id,
            )
            value = np.where(blocked, self.pad_id, compressed)
            rolling ^= value * self.multipliers[layer, shift]
            if shift > 0:
                first = (shift - 1) * self.heads
                last = first + self.heads
                lo = max(first, col0)
                hi = min(last, col0 + ncols)
                if lo < hi:
                    cols = np.arange(lo, hi, dtype=np.int64)
                    hashed = (rolling[:, None] % self.primes[layer, cols][None, :] + self.offsets[layer, cols][None, :])
                    out[:, lo - col0 : hi - col0] = hashed.astype(np.int32)
        return out


def slow_hash_positions(
    *,
    tokens: Any,
    start: int,
    end: int,
    layer: int,
    col0: int,
    ncols: int,
    token_map: np.ndarray,
    pad_id: int,
    multipliers: np.ndarray,
    primes: np.ndarray,
    offsets: np.ndarray,
    dead_token: int,
) -> np.ndarray:
    """Independent scalar reference of :meth:`NgramHasher.hash_positions`."""
    tokens = [int(x) for x in tokens]
    multipliers = np.asarray(multipliers, dtype=np.int64)
    num_layers, max_ngram = multipliers.shape
    heads = int(np.asarray(primes).reshape(num_layers, -1).shape[1]) // (max_ngram - 1)
    primes2 = np.asarray(primes, dtype=np.int64).reshape(num_layers, -1)
    offsets2 = np.asarray(offsets, dtype=np.int64).reshape(num_layers, -1)
    token_map = np.asarray(token_map, dtype=np.int64)
    out = np.empty((max(0, end - start), ncols), dtype=np.int32)
    for i, position in enumerate(range(start, end)):
        rolling = 0
        blocked = False
        for shift in range(max_ngram):
            idx = position - shift
            if idx < 0:
                blocked = True
                source = int(pad_id)
            else:
                tok = tokens[idx]
                if tok == dead_token or tok < 0 or tok >= token_map.shape[0]:
                    blocked = True
                    source = int(pad_id)
                elif blocked:
                    source = int(pad_id)
                else:
                    source = int(token_map[tok])
            value = int(pad_id) if blocked else source
            rolling ^= int(value) * int(multipliers[layer, shift])
            if shift > 0:
                first = (shift - 1) * heads
                for head in range(heads):
                    col = first + head
                    if col0 <= col < col0 + ncols:
                        out[i, col - col0] = int(
                            rolling % int(primes2[layer, col]) + int(offsets2[layer, col])
                        )
    return out


def coalesce_page_ranges(
    offsets: np.ndarray,
    lengths: np.ndarray,
    *,
    page_size: int = PAGE_SIZE,
    merge_gap_pages: int = 0,
) -> list[tuple[int, int]]:
    """Merge byte ranges into sorted page-aligned ``(offset, length)`` runs."""
    offsets = np.asarray(offsets, dtype=np.int64).reshape(-1)
    lengths = np.asarray(lengths, dtype=np.int64).reshape(-1)
    if offsets.shape != lengths.shape:
        raise ValueError("offsets and lengths must have the same length")
    keep = lengths > 0
    if not bool(keep.any()):
        return []
    offsets = offsets[keep]
    lengths = lengths[keep]
    starts = offsets & ~(int(page_size) - 1)
    ends = (offsets + lengths + page_size - 1) & ~(int(page_size) - 1)
    order = np.argsort(starts, kind="stable")
    starts = starts[order].tolist()
    ends = ends[order].tolist()
    gap = int(merge_gap_pages) * int(page_size)
    merged: list[tuple[int, int]] = []
    cur_start = int(starts[0])
    cur_end = int(ends[0])
    for start, end in zip(starts[1:], ends[1:]):
        start = max(int(start), cur_start)
        end = max(int(end), cur_end)
        if start <= cur_end + gap:
            cur_end = max(cur_end, end)
        else:
            merged.append((cur_start, cur_end - cur_start))
            cur_start, cur_end = start, end
    merged.append((cur_start, cur_end - cur_start))
    return merged


def warm_file_ranges(
    fd: int,
    ranges: Sequence[tuple[int, int]],
    mode: str,
    *,
    advise_fn: Callable[[int, int, int, int], Any] | None = None,
) -> dict[str, Any]:
    """Ask the OS to pull ``ranges`` of ``fd`` into page cache.

    ``mode='advise'`` calls ``posix_fadvise(WILLNEED)`` (falling back to
    ``read`` where the call is unavailable); ``mode='read'`` preads the ranges
    into a discarded buffer so the pages are resident when the call returns.
    Returns ``{"mode", "ranges", "bytes", "ns"}``.
    """
    ranges = [(int(off), int(length)) for off, length in ranges if int(length) > 0]
    t0 = time.monotonic_ns()
    if not ranges:
        return {"mode": mode, "ranges": 0, "bytes": 0, "ns": 0}
    if mode == "advise":
        fn = advise_fn if advise_fn is not None else getattr(os, "posix_fadvise", None)
        if fn is not None:
            flag = getattr(os, "POSIX_FADV_WILLNEED", 3)
            for off, length in ranges:
                fn(fd, off, length, flag)
            return {
                "mode": "advise",
                "ranges": len(ranges),
                "bytes": sum(length for _, length in ranges),
                "ns": time.monotonic_ns() - t0,
            }
        mode = "read_fallback"
    total = 0
    for off, length in ranges:
        remaining = length
        pos = off
        while remaining > 0:
            step = min(remaining, 1 << 20)
            chunk = os.pread(fd, step, pos)
            if not chunk:
                break
            total += len(chunk)
            pos += len(chunk)
            remaining -= len(chunk)
    actual_mode = "read" if mode == "read" else "read_fallback"
    return {
        "mode": actual_mode,
        "ranges": len(ranges),
        "bytes": total,
        "ns": time.monotonic_ns() - t0,
    }


def warm_file_range(
    fd: int,
    offset: int,
    length: int,
    mode: str = "advise",
    *,
    advise_fn: Callable[[int, int, int, int], Any] | None = None,
) -> dict[str, Any]:
    """Warm one byte range; single-range convenience wrapper."""
    return warm_file_ranges(
        fd,
        coalesce_page_ranges(np.array([offset], dtype=np.int64), np.array([length], dtype=np.int64)),
        mode,
        advise_fn=advise_fn,
    )


@dataclass
class LookaheadTarget:
    """One Engram layer's local row range and its page-cache warmer."""

    layer_id: int
    layer_hash_index: int
    name: str
    hasher: NgramHasher
    fd: int
    data_offset: int
    scale_offset: int
    vocab_start: int
    vocab_end: int
    row_bytes: int
    rows: int
    piece_tokens: int = DEFAULT_PIECE_TOKENS
    merge_gap_pages: int = DEFAULT_GAP_PAGES
    page_size: int = PAGE_SIZE
    mode: str = "advise"
    advise_fn: Callable[[int, int, int, int], Any] | None = None
    stats: dict[str, int] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.fd = int(self.fd)
        self.data_offset = int(self.data_offset)
        self.scale_offset = int(self.scale_offset)
        self.vocab_start = int(self.vocab_start)
        self.vocab_end = int(self.vocab_end)
        self.row_bytes = int(self.row_bytes)
        self.rows = int(self.rows)
        self.stats = {name: 0 for name in LOOKAHEAD_TARGET_STATS}

    @property
    def head_width(self) -> int:
        return int(self._head_width)

    def bind_columns(self, head_start: int, ncols: int) -> None:
        if head_start < 0 or ncols <= 0 or head_start + ncols > self.hasher.cols:
            raise ValueError(
                f"{self.name}: column slice [{head_start}, {head_start + ncols}) outside "
                f"0..{self.hasher.cols}"
            )
        self._head_start = int(head_start)
        self._head_width = int(ncols)

    def local_ids(self, hashes: np.ndarray) -> np.ndarray:
        """Map global hash ids to unique sorted local row ids in this rank's range."""
        flat = np.asarray(hashes, dtype=np.int64).reshape(-1)
        mask = (flat >= self.vocab_start) & (flat < self.vocab_end)
        if not bool(mask.any()):
            return np.empty((0,), dtype=np.int64)
        return np.unique(flat[mask] - self.vocab_start)

    def warm_piece(
        self,
        tokens_window: np.ndarray,
        start_rel: int,
        end_rel: int,
    ) -> dict[str, int]:
        """Hash and warm the rows for one piece of tokens (positions relative)."""
        n = end_rel - start_rel
        t0 = time.monotonic_ns()
        hashes = self.hasher.hash_positions(
            tokens_window,
            start_rel,
            end_rel,
            self.layer_hash_index,
            self._head_start,
            self._head_width,
        )
        ids = self.local_ids(hashes)
        before = dict(self.stats)
        self.stats["calls"] += 1
        self.stats["pieces"] += 1
        self.stats["tokens"] += int(n)
        if ids.size:
            offsets = self.data_offset + ids * self.row_bytes
            lengths = np.full(ids.shape, self.row_bytes, dtype=np.int64)
            ranges = coalesce_page_ranges(
                offsets,
                lengths,
                page_size=self.page_size,
                merge_gap_pages=self.merge_gap_pages,
            )
            result = warm_file_ranges(self.fd, ranges, self.mode, advise_fn=self.advise_fn)
            self.stats["rows"] += int(ids.size)
            self.stats["ranges"] += int(result["ranges"])
            self.stats["bytes"] += int(result["bytes"])
        self.stats["ns"] += time.monotonic_ns() - t0
        return {key: self.stats[key] - before[key] for key in LOOKAHEAD_TARGET_STATS}

    def snapshot(self) -> dict[str, int]:
        out = {key: int(self.stats.get(key, 0)) for key in LOOKAHEAD_TARGET_STATS}
        out["layer_id"] = int(self.layer_id)
        out["layer_hash_index"] = int(self.layer_hash_index)
        return out

    def close(self) -> None:
        fd, self.fd = self.fd, -1
        if fd >= 0:
            try:
                os.close(fd)
            except OSError:
                pass


class _Req:
    __slots__ = ("tokens", "total", "req_id", "gen", "lo", "hwm", "end", "chunk")

    def __init__(self, tokens: np.ndarray, total: int, req_id: Any, gen: int, start: int) -> None:
        self.tokens = tokens
        self.total = total
        self.req_id = req_id
        self.gen = gen
        self.lo = start
        self.hwm = start
        self.end = start
        self.chunk = 0


class EngramLookahead:
    """Background prefetcher for one worker process (one TP rank)."""

    def __init__(
        self,
        targets: Sequence[LookaheadTarget],
        settings: Settings,
        *,
        rank: int = -1,
        log: Any = None,
        name: str = "engram-lookahead",
        start: bool = True,
    ) -> None:
        if not targets:
            raise ValueError("lookahead needs at least one target")
        if settings.chunks < 1:
            raise ValueError("lookahead needs chunks >= 1")
        if settings.piece_tokens < 1 or settings.max_queue < 1:
            raise ValueError("bad lookahead piece/queue size")
        self.targets = list(targets)
        self.settings = settings
        self.chunks = int(settings.chunks)
        self.piece = int(settings.piece_tokens)
        self.min_tokens = int(settings.min_tokens)
        self.max_queue = int(settings.max_queue)
        self.max_errors = int(settings.max_errors)
        self.rank = int(rank)
        self._log = log
        layers = [t.layer_id for t in self.targets]
        self.chain_active = bool(
            settings.chain_l1_l14 and len(self.targets) >= 2 and layers == sorted(layers)
        )
        self.ctx = max(int(t.hasher.max_ngram) - 1 for t in self.targets)
        self._cond = threading.Condition(threading.Lock())
        self._reqs: dict[int, _Req] = {}
        self._by_id: dict[Any, int] = {}
        self._q: deque[tuple[int, int, int, int]] = deque()
        self._gen = 0
        self._stop = False
        self._active = False
        self.off = False
        self.off_reason = ""
        self._err_lock = threading.Lock()
        self._err_seen: set[str] = set()
        self._n_req = self._n_skip = self._n_removed = self._n_done = self._n_rng = 0
        self._n_dropped = self._n_dropped_tok = 0
        self._n_tok = self._n_pieces = self._n_rows = self._n_ranges = self._n_bytes = 0
        self._n_stale = self._n_cancel = self._n_err = self._n_chain = 0
        self._busy_ns = 0
        self._thread: threading.Thread | None = None
        if start:
            self._thread = threading.Thread(target=self._loop, name=name, daemon=True)
            self._thread.start()

    # ---------------------------------------------------------- engine thread: O(1)

    def add_request(self, slot: int, req_id: Any, token_ids: Any, start: int = 0) -> None:
        if self.off:
            return
        start = max(0, int(start))
        if token_ids is None:
            self._n_skip += 1
            return
        try:
            arr = np.asarray(token_ids, dtype=np.int32).reshape(-1)
        except Exception:  # noqa: BLE001 - unusual token container
            try:
                arr = np.fromiter((int(x) for x in token_ids), dtype=np.int32)
            except Exception:  # noqa: BLE001
                arr = np.empty((0,), dtype=np.int32)
        total = int(arr.shape[0])
        dropped: list[_Req] = []
        with self._cond:
            self._gen += 1
            old = self._reqs.pop(slot, None)
            if old is not None:
                dropped.append(old)
                if self._by_id.get(old.req_id) == slot:
                    del self._by_id[old.req_id]
            prev = self._by_id.pop(req_id, None)
            if prev is not None:
                other = self._reqs.get(prev)
                if other is not None and other.req_id == req_id:
                    dropped.append(self._reqs.pop(prev))
            if total - start < self.min_tokens:
                self._n_skip += 1
                arr = None
            else:
                self._reqs[slot] = _Req(arr, total, req_id, self._gen, start)
                self._by_id[req_id] = slot
                self._n_req += 1
        del dropped

    def remove_request(self, req_id: Any) -> None:
        if not self._by_id:
            return
        with self._cond:
            slot = self._by_id.pop(req_id, None)
            if slot is None:
                return
            req = self._reqs.get(slot)
            if req is not None and req.req_id == req_id:
                del self._reqs[slot]
                self._n_removed += 1
            else:
                req = None
        del req

    def step(
        self,
        slots: np.ndarray,
        computed: np.ndarray,
        scheduled: np.ndarray,
        prefilling: np.ndarray,
    ) -> None:
        if self.off or not self._reqs:
            return
        idx = np.flatnonzero(np.asarray(prefilling, dtype=bool))
        if idx.shape[0] == 0:
            return
        slots = np.asarray(slots)[idx].tolist()
        computed = np.asarray(computed)[idx].tolist()
        scheduled = np.asarray(scheduled)[idx].tolist()
        notify = False
        done: list[_Req] = []
        with self._cond:
            reqs, by_id, q = self._reqs, self._by_id, self._q
            for k in range(len(slots)):
                slot = int(slots[k])
                req = reqs.get(slot)
                if req is None:
                    continue
                total = req.total
                cur = max(0, int(computed[k]))
                sched = max(0, int(scheduled[k]))
                end = min(cur + sched, total)
                if cur < req.lo:
                    req.lo = cur
                    req.hwm = end
                req.end = end
                if sched > req.chunk:
                    req.chunk = sched
                lo = max(req.hwm, end)
                hi = min(total, end + self.chunks * req.chunk)
                if hi > lo and req.chunk > 0:
                    req.hwm = hi
                    if len(q) >= self.max_queue:
                        old = q.popleft()
                        self._n_dropped += 1
                        self._n_dropped_tok += old[3] - old[2]
                    q.append((slot, req.gen, lo, hi))
                    self._n_rng += 1
                    notify = True
                if end >= total:
                    done.append(reqs.pop(slot))
                    if by_id.get(req.req_id) == slot:
                        del by_id[req.req_id]
                    self._n_done += 1
            if notify:
                self._cond.notify()
        del done

    def hook_failed(self, where: str) -> None:
        try:
            self._record_error(where, sys.exc_info()[1])
        except Exception:  # noqa: BLE001
            pass

    # ---------------------------------------------------------- any thread

    def counters(self) -> dict[str, int]:
        return {
            "req": self._n_req,
            "skip": self._n_skip,
            "removed": self._n_removed,
            "done": self._n_done,
            "rng": self._n_rng,
            "dropped": self._n_dropped,
            "dropped_tok": self._n_dropped_tok,
            "tok": self._n_tok,
            "pieces": self._n_pieces,
            "rows": self._n_rows,
            "ranges": self._n_ranges,
            "bytes": self._n_bytes,
            "stale": self._n_stale,
            "cancel": self._n_cancel,
            "err": self._n_err,
            "busy_ns": self._busy_ns,
            "queue": len(self._q),
            "live": len(self._reqs),
            "chain_pairs": self._n_chain,
            "chain_active": int(self.chain_active),
            "off": int(self.off),
        }

    def idle(self) -> bool:
        with self._cond:
            return not self._q and not self._active

    def wait_idle(self, timeout: float = 10.0) -> bool:
        end = time.monotonic() + timeout
        while not self.idle():
            if time.monotonic() >= end:
                return False
            time.sleep(0.001)
        return True

    def thread_alive(self) -> bool:
        t = self._thread
        return t is not None and t.is_alive()

    def close(self, timeout: float = 5.0) -> bool:
        self._shutdown("closed")
        t = self._thread
        if t is not None and t is not threading.current_thread():
            t.join(timeout)
        ended = not self.thread_alive()
        if ended:
            for target in self.targets:
                target.close()
        return ended

    # ---------------------------------------------------------- internals

    def _shutdown(self, reason: str) -> None:
        self.off = True
        if not self.off_reason:
            self.off_reason = reason
        with self._cond:
            self._stop = True
            self._q.clear()
            reqs, self._reqs = self._reqs, {}
            self._by_id.clear()
            self._cond.notify_all()
        del reqs

    def _record_error(self, where: str, exc: BaseException | None) -> None:
        with self._err_lock:
            self._n_err += 1
            n = self._n_err
            first = where not in self._err_seen
            self._err_seen.add(where)
            trip = n >= self.max_errors and not self.off
            if trip:
                self.off = True
                self.off_reason = f"{n} errors"
        log = self._log
        if first and log is not None:
            log.warning(
                "engram lookahead rank %d: %s failed: %s -- advisory only; further failures "
                "are counted (la_err) and the lookahead switches off at %d errors",
                self.rank,
                where,
                exc_summary(exc),
                self.max_errors,
            )
        if trip:
            if log is not None:
                log.warning(
                    "engram lookahead rank %d: switched off after %d errors (last: %s in %s)",
                    self.rank,
                    n,
                    exc_summary(exc),
                    where,
                )
            self._shutdown(f"{n} errors")

    def _loop(self) -> None:
        cond, q = self._cond, self._q
        while True:
            with cond:
                self._active = False
                while not q and not self._stop:
                    cond.wait()
                if self._stop:
                    return
                item = q.popleft()
                self._active = True
            t0 = time.monotonic_ns()
            try:
                self._run(*item)
            except Exception as exc:  # noqa: BLE001 - advisory
                try:
                    with cond:
                        req = self._reqs.get(item[0])
                        if req is not None and req.gen == item[1]:
                            del self._reqs[item[0]]
                            if self._by_id.get(req.req_id) == item[0]:
                                del self._by_id[req.req_id]
                    self._record_error("lookahead thread", exc)
                except Exception:  # noqa: BLE001
                    pass
            self._busy_ns += time.monotonic_ns() - t0

    def _run(self, slot: int, gen: int, a: int, b: int) -> None:
        cond, reqs = self._cond, self._reqs
        piece, ctx = self.piece, self.ctx
        while a < b:
            with cond:
                req = reqs.get(slot)
                if req is None or req.gen != gen or self._stop:
                    self._n_cancel += b - a
                    return
                if a < req.end:
                    e = req.end if req.end < b else b
                    self._n_stale += e - a
                    a = e
                    continue
                e = a + piece if a + piece < b else b
                lo_tok = max(0, a - ctx)
                part = req.tokens[lo_tok:e]
                start_rel = a - lo_tok
                end_rel = e - lo_tok
                req = None
            if start_rel < 0 or end_rel > part.shape[0] or not bool(part.size):
                raise ValueError(
                    f"token slice [{lo_tok}:{e}) for slot {slot} has shape {part.shape}"
                )
            chain = self.chain_active
            for target in self.targets:
                delta = target.warm_piece(part, start_rel, end_rel)
                if not chain and self._stop:
                    return
                self._n_rows += int(delta["rows"])
                self._n_ranges += int(delta["ranges"])
                self._n_bytes += int(delta["bytes"])
            if chain:
                self._n_chain += 1
            if self._stop:
                return
            self._n_tok += end_rel - start_rel
            self._n_pieces += 1
            a = e


class EngineHooks:
    """Thread-safe glue between the model state and the prefetcher."""

    def __init__(
        self,
        settings: Settings,
        build: Callable[[Settings], EngramLookahead | None],
        rank: int,
        log: Any,
    ) -> None:
        self.settings = settings
        self._build = build
        self.rank = int(rank)
        self._log = log
        self.la: EngramLookahead | None = None
        self._built = False

    @classmethod
    def create(
        cls,
        build: Callable[[Settings], EngramLookahead | None],
        rank: int,
        log: Any,
        env: Mapping[str, str] | None = None,
    ) -> "EngineHooks | None":
        try:
            settings = read_settings(env)
            for problem in settings.problems:
                if problem != settings.off_reason and log is not None:
                    log.warning("engram lookahead rank %d: config: %s", rank, problem)
            if settings.chunks <= 0:
                if settings.problems and log is not None:
                    log.warning("engram lookahead rank %d: off (%s)", rank, settings.off_reason)
                return None
            return cls(settings, build, rank, log)
        except Exception:  # noqa: BLE001
            try:
                if log is not None:
                    log.warning("engram lookahead rank %d: off (set-up failed: %s)", rank, exc_summary())
            except Exception:  # noqa: BLE001
                pass
            return None

    def _try_build(self) -> None:
        if self._built:
            return
        self._built = True
        if self.settings.chunks <= 0:
            return
        try:
            la = self._build(self.settings)
            if la is not None:
                self.la = la
        except Exception:  # noqa: BLE001
            self.la = None
            try:
                if self._log is not None:
                    self._log.warning(
                        "engram lookahead rank %d: off (build failed: %s)",
                        self.rank,
                        exc_summary(),
                    )
            except Exception:  # noqa: BLE001
                pass

    def on_add(
        self,
        req_index: int,
        req_id: Any,
        token_ids: Any,
        num_computed_tokens: int,
    ) -> None:
        if not self._built:
            self._try_build()
        la = self.la
        if la is None or la.off:
            return
        try:
            la.add_request(req_index, req_id, token_ids, num_computed_tokens)
        except Exception:  # noqa: BLE001
            la.hook_failed("add_request")

    def on_add_request_data(self, req_index: int, new_req_data: Any) -> None:
        self.on_add(
            req_index,
            getattr(new_req_data, "req_id", None),
            getattr(new_req_data, "prefill_token_ids", None),
            int(getattr(new_req_data, "num_computed_tokens", 0) or 0),
        )

    def on_remove(self, req_id: Any) -> None:
        la = self.la
        if la is None or la.off:
            return
        try:
            la.remove_request(req_id)
        except Exception:  # noqa: BLE001
            la.hook_failed("remove_request")

    def on_step(self, input_batch: Any) -> None:
        la = self.la
        if la is None or la.off or not la._reqs:
            return
        try:
            if not bool(getattr(input_batch, "has_prefill", False)):
                return
            n = int(input_batch.num_reqs)
            la.step(
                input_batch.idx_mapping_np[:n],
                input_batch.num_computed_prefill_tokens_np[:n],
                input_batch.num_scheduled_tokens[:n],
                input_batch.is_prefilling_np[:n],
            )
        except Exception:  # noqa: BLE001
            la.hook_failed("step")


_ACTIVE: list[EngramLookahead] = []
_ATEXIT = False


def _default_log() -> Any:
    try:
        from vllm.logger import init_logger

        return init_logger("vllm_fitq.engram_lookahead")
    except Exception:  # noqa: BLE001 - CPU unit tests without the host logger
        import logging

        return logging.getLogger("vllm_fitq.engram_lookahead")


def _current_rank() -> int:
    try:
        import torch.distributed as dist

        if dist.is_available() and dist.is_initialized():
            return int(dist.get_rank())
    except Exception:  # noqa: BLE001
        pass
    return -1


def _copy_numpy(value: Any, dtype: Any) -> np.ndarray:
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.ascontiguousarray(np.asarray(value, dtype=dtype))


def _find_hash_state(model: Any) -> Any:
    if not hasattr(model, "modules"):
        return None
    for module in model.modules():
        layout = getattr(module, "layout", None)
        if (
            layout is not None
            and hasattr(module, "token_map")
            and hasattr(module, "multipliers")
            and hasattr(module, "primes")
            and hasattr(module, "offsets")
            and hasattr(module, "pad_id")
            and hasattr(layout, "layer_ids")
        ):
            return module
    return None


def _find_engram_embeddings(model: Any) -> list[tuple[Any, int]]:
    """(embedding module, layer hash index) pairs of this rank's Engram layers."""
    found: list[tuple[Any, int]] = []
    if not hasattr(model, "modules"):
        return found
    for module in model.modules():
        embed = getattr(module, "embed_tokens", None)
        if embed is None:
            continue
        if not all(
            hasattr(embed, attr)
            for attr in ("table", "head_start", "part_n_hash_cols", "vocab_start_idx", "vocab_end_idx")
        ):
            continue
        index = getattr(module, "layer_hash_index", None)
        if index is None:
            index = getattr(embed, "layer_hash_index", None)
        if index is None:
            continue
        found.append((embed, int(index)))
    return found


def _dead_token_id() -> int:
    from vllm.models.deepseek_v41.common.mm_preprocess import IMAGE_SENTINEL_BASE_ID

    return int(IMAGE_SENTINEL_BASE_ID)


def build_lookahead(
    model: Any,
    settings: Settings,
    *,
    rank: int = -1,
    log: Any = None,
    dead_token: int | None = None,
) -> EngramLookahead | None:
    """Build this rank's prefetcher from the model's Engram tables, or None off."""
    log = log if log is not None else _default_log()

    def off(why: str) -> None:
        log.warning(
            "engram lookahead rank %d: off (%s=%d requested, but %s)",
            rank,
            ENV,
            settings.chunks,
            why,
        )
        return None

    if _ACTIVE:
        return off("a lookahead already runs in this process")
    if settings.chunks < 1:
        return None
    embeddings = _find_engram_embeddings(model)
    if not embeddings:
        return off("this rank has no FITQ Engram row tables")
    hash_state = _find_hash_state(model)
    if hash_state is None:
        return off("the model has no NgramHashState")
    try:
        from .engram import FitqInt8RowTable
    except Exception as exc:  # noqa: BLE001
        return off(f"cannot import the Engram table module: {exc_summary(exc)}")
    try:
        dead = int(dead_token) if dead_token is not None else _dead_token_id()
        token_map = _copy_numpy(hash_state.token_map, np.int32)
        multipliers = _copy_numpy(hash_state.multipliers, np.int64)
        primes = _copy_numpy(hash_state.primes, np.int64)
        offsets = _copy_numpy(hash_state.offsets, np.int64)
        layout_ids = tuple(int(x) for x in hash_state.layout.layer_ids)
        pad_id = int(hash_state.pad_id)
        hasher = NgramHasher(
            token_map=token_map,
            pad_id=pad_id,
            multipliers=multipliers,
            primes=primes,
            offsets=offsets,
            dead_token=dead,
            layer_ids=layout_ids,
        )
    except Exception as exc:  # noqa: BLE001
        return off(f"bad hash parameters: {exc_summary(exc)}")

    # Self-check the vectorised hash against an independent scalar reference.
    try:
        rng = np.random.default_rng(rank + 1)
        probe = rng.integers(0, token_map.shape[0], size=64).astype(np.int32)
        probe[37] = dead
        for layer in range(hasher.num_layers):
            for col0, ncols in ((0, hasher.cols), (hasher.heads, hasher.heads)):
                got = hasher.hash_positions(probe, 0, 64, layer, col0, ncols)
                ref = slow_hash_positions(
                    tokens=probe,
                    start=0,
                    end=64,
                    layer=layer,
                    col0=col0,
                    ncols=ncols,
                    token_map=token_map,
                    pad_id=pad_id,
                    multipliers=multipliers,
                    primes=primes,
                    offsets=offsets,
                    dead_token=dead,
                )
                if not np.array_equal(got, ref):
                    return off(
                        f"CPU hash self-check failed for layer {layer} columns [{col0}, {col0 + ncols})"
                    )
    except Exception as exc:  # noqa: BLE001
        return off(f"CPU hash self-check raised: {exc_summary(exc)}")

    plan: list[tuple[int, Any, int]] = []
    for embed, index in embeddings:
        layer_id = getattr(embed, "layer_id", None)
        if layer_id is None:
            if not 0 <= index < len(layout_ids):
                return off(f"Engram layer index {index} outside layout layers {layout_ids}")
            layer_id = layout_ids[index]
        layer_id = int(layer_id)
        if layer_id not in layout_ids:
            return off(f"Engram layer {layer_id} is not in layout layers {layout_ids}")
        if int(index) >= len(layout_ids) or layout_ids[int(index)] != layer_id:
            return off(f"Engram layer {layer_id} index {index} does not match hash layout {layout_ids}")
        table = getattr(embed, "table", None)
        if not isinstance(table, FitqInt8RowTable):
            return off(f"layer {layer_id} table is {type(table).__name__}, not FitqInt8RowTable")
        spec = table.spec
        if spec.placement != "ssd":
            return off(f"layer {layer_id} placement {spec.placement!r} is not SSD")
        if spec.row_bytes <= 0 or spec.rows <= 0:
            return off(f"layer {layer_id} table geometry is empty")
        if not 0 <= int(index) < hasher.num_layers:
            return off(f"Engram layer {layer_id} index {index} outside {hasher.num_layers} hash layers")
        head_start = int(embed.head_start)
        part = int(embed.part_n_hash_cols)
        width = min(part, hasher.cols - head_start)
        if head_start < 0 or width <= 0:
            return off(f"layer {layer_id} hash columns [{head_start}, +{part}) outside {hasher.cols}")
        vocab_start = int(embed.vocab_start_idx)
        vocab_end = int(embed.vocab_end_idx)
        rows = vocab_end - vocab_start
        if rows != int(embed.part_num_embeddings) or rows != int(spec.rows):
            return off(
                f"layer {layer_id} local rows {rows} / {embed.part_num_embeddings} != table rows {spec.rows}"
            )
        if int(spec.row_start) != vocab_start:
            return off(f"layer {layer_id} table row_start {spec.row_start} != vocab_start {vocab_start}")
        plan.append((layer_id, embed, int(index)))

    plan.sort(key=lambda item: item[0])
    targets: list[LookaheadTarget] = []
    try:
        for layer_id, embed, index in plan:
            table = embed.table
            if table.handle is None:
                table.open()
            if table._fd is None or table._fd < 0:
                raise RuntimeError(f"layer {layer_id} table has no open file descriptor")
            if not isinstance(table.layer_id, int):
                table.layer_id = layer_id
            if settings.warm_l1_scales and layer_id == plan[0][0]:
                table.scale_warm_on_open = True
                if hasattr(table, "ensure_scale_warm"):
                    table.ensure_scale_warm()
            fd = os.dup(int(table._fd))
            spec = table.spec
            target = LookaheadTarget(
                layer_id=layer_id,
                layer_hash_index=index,
                name=spec.name,
                hasher=hasher,
                fd=fd,
                data_offset=int(spec.data_offset),
                scale_offset=int(spec.scale_offset),
                vocab_start=int(embed.vocab_start_idx),
                vocab_end=int(embed.vocab_end_idx),
                row_bytes=int(spec.row_bytes),
                rows=int(spec.rows),
                piece_tokens=settings.piece_tokens,
                merge_gap_pages=settings.merge_gap_pages,
                mode=settings.mode_name,
            )
            target.bind_columns(int(embed.head_start), min(int(embed.part_n_hash_cols), hasher.cols - int(embed.head_start)))
            targets.append(target)
        la = EngramLookahead(
            targets,
            settings,
            rank=rank,
            log=log,
            name=f"engram-lookahead-r{rank}",
        )
        for target, (_, embed, _) in zip(targets, plan):
            def _snapshot(t=target, la=la):
                snap = t.snapshot()
                snap["chain_active"] = int(la.chain_active)
                snap["chain_pairs"] = int(la._n_chain)
                return snap

            embed.table.prefetch_counters_fn = _snapshot
    except Exception:
        for target in targets:
            target.close()
        raise

    global _ATEXIT
    _ACTIVE.append(la)
    if not _ATEXIT:
        _ATEXIT = True
        atexit.register(close_all_lookaheads, 1.0)
    chain_note = ""
    if settings.chain_l1_l14:
        chain_note = (
            f", chain L1->L{plan[-1][0]} layers {[p[0] for p in plan]}"
            if la.chain_active
            else ", chain requested but inactive (needs >=2 ordered layers)"
        )
    log.info(
        "engram lookahead rank %d: on, %d chunk(s) ahead, mode %s, layers %s, "
        "head columns %s, piece %d tokens, queue %d ranges, min %d tokens%s, warm_l1_scales=%s",
        rank,
        settings.chunks,
        settings.mode_name,
        [p[0] for p in plan],
        [(int(e.head_start), min(int(e.part_n_hash_cols), hasher.cols - int(e.head_start))) for _, e, _ in plan],
        settings.piece_tokens,
        settings.max_queue,
        settings.min_tokens,
        chain_note,
        int(settings.warm_l1_scales),
    )
    return la


def close_all_lookaheads(timeout: float = 5.0) -> bool:
    """Stop every lookahead in this process and close its duplicated fds."""
    ended = True
    while _ACTIVE:
        la = _ACTIVE.pop()
        try:
            ended = la.close(timeout) and ended
        except Exception:  # noqa: BLE001
            ended = False
    return ended


def _patch_model_state_class(
    cls: Any,
    *,
    log: Any,
    model_state_name: str = "DeepseekV41ModelState",
) -> bool:
    """Wrap a model state class's hooks; returns False (with a log line) on drift."""
    required = ("add_request", "remove_request", "prepare_inputs")
    missing = [name for name in required if not callable(getattr(cls, name, None))]
    if missing:
        log.warning(
            "engram lookahead: off (%s interface changed: missing %s)",
            model_state_name,
            ", ".join(missing),
        )
        return False
    marker = "_fitq_engram_lookahead_installed"
    if getattr(cls, marker, False):
        return True
    orig_add = cls.add_request
    orig_remove = cls.remove_request
    orig_prepare = cls.prepare_inputs

    def _hooks_for(instance: Any) -> EngineHooks | None:
        if getattr(instance, "_fitq_engram_la_built", False):
            return getattr(instance, "_fitq_engram_hooks", None)
        try:
            rank = _current_rank()
            settings = read_settings()
            model = getattr(instance, "model", None)
            for problem in settings.problems:
                if problem != settings.off_reason:
                    log.warning("engram lookahead rank %d: config: %s", rank, problem)
            hooks = EngineHooks.create(
                lambda s: build_lookahead(model, s, rank=rank, log=log),
                rank,
                log,
            )
        except Exception:  # noqa: BLE001
            hooks = None
            try:
                log.warning(
                    "engram lookahead: hooks set-up failed (engine unaffected): %s",
                    exc_summary(),
                )
            except Exception:  # noqa: BLE001
                pass
        setattr(instance, "_fitq_engram_hooks", hooks)
        setattr(instance, "_fitq_engram_la_built", True)
        return hooks

    @functools.wraps(orig_add)
    def add_request(self: Any, req_index: int, new_req_data: Any) -> Any:
        result = orig_add(self, req_index, new_req_data)
        try:
            hooks = _hooks_for(self)
            if hooks is not None:
                hooks.on_add_request_data(req_index, new_req_data)
        except Exception:  # noqa: BLE001
            pass
        return result

    @functools.wraps(orig_remove)
    def remove_request(self: Any, req_id: Any) -> Any:
        result = orig_remove(self, req_id)
        try:
            hooks = _hooks_for(self)
            if hooks is not None:
                hooks.on_remove(req_id)
        except Exception:  # noqa: BLE001
            pass
        return result

    @functools.wraps(orig_prepare)
    def prepare_inputs(self: Any, input_batch: Any, req_states: Any) -> Any:
        result = orig_prepare(self, input_batch, req_states)
        try:
            # Only use hooks built by add_request: dummy/profile batches run
            # before the first request and must not build or wake the thread.
            if getattr(self, "_fitq_engram_la_built", False):
                hooks = getattr(self, "_fitq_engram_hooks", None)
                if hooks is not None:
                    hooks.on_step(input_batch)
        except Exception:  # noqa: BLE001
            try:
                hooks = getattr(self, "_fitq_engram_hooks", None)
                if hooks is not None and hooks.la is not None:
                    hooks.la.hook_failed("prepare_inputs hook")
            except Exception:  # noqa: BLE001
                pass
        return result

    cls.add_request = add_request
    cls.remove_request = remove_request
    cls.prepare_inputs = prepare_inputs
    setattr(cls, marker, True)
    return True


def _validate_host_fields(log: Any, new_request_cls: Any = None, input_batch_cls: Any = None) -> bool:
    try:
        if new_request_cls is None:
            from vllm.v1.core.sched.output import NewRequestData as new_request_cls
        if input_batch_cls is None:
            from vllm.v1.worker.gpu.input_batch import InputBatch as input_batch_cls
        new_fields = set(getattr(new_request_cls, "__annotations__", {}))
        for name in ("req_id", "prefill_token_ids", "num_computed_tokens"):
            if name not in new_fields:
                log.warning(
                    "engram lookahead: off (NewRequestData interface changed: no %s field)",
                    name,
                )
                return False
        batch_fields = set(getattr(input_batch_cls, "__annotations__", {}))
        for name in (
            "num_reqs",
            "idx_mapping_np",
            "num_computed_prefill_tokens_np",
            "num_scheduled_tokens",
            "is_prefilling_np",
            "has_prefill",
        ):
            if name not in batch_fields:
                log.warning(
                    "engram lookahead: off (InputBatch interface changed: no %s field)",
                    name,
                )
                return False
        return True
    except Exception as exc:  # noqa: BLE001
        log.warning(
            "engram lookahead: off (host interface modules unavailable: %s)",
            exc_summary(exc),
        )
        return False


def install_model_state_hooks(
    *,
    log: Any = None,
    env: Mapping[str, str] | None = None,
    model_state_cls: Any = None,
    new_request_cls: Any = None,
    input_batch_cls: Any = None,
) -> bool:
    """Install the default-off lookahead hooks on the host DeepseekV41 model state.

    Returns True when hooks are installed (or were already installed).  With
    the env unset/0 this is inert and patches nothing.
    """
    log = log if log is not None else _default_log()
    try:
        settings = read_settings(env)
    except Exception:  # noqa: BLE001
        return False
    for problem in settings.problems:
        log.warning("engram lookahead config: %s", problem)
    if settings.chunks <= 0:
        return False
    if not _validate_host_fields(log, new_request_cls, input_batch_cls):
        return False
    if model_state_cls is None:
        try:
            from vllm.models.deepseek_v41.nvidia import model_state as host_model_state

            model_state_cls = host_model_state.DeepseekV41ModelState
        except Exception as exc:  # noqa: BLE001
            log.warning(
                "engram lookahead: off (cannot import DeepseekV41ModelState: %s)",
                exc_summary(exc),
            )
            return False
    return _patch_model_state_class(
        model_state_cls,
        log=log,
        model_state_name=getattr(model_state_cls, "__name__", "DeepseekV41ModelState"),
    )


__all__ = [
    "ENV",
    "ENV_CHAIN",
    "ENV_MODE",
    "ENV_WARM_SCALES",
    "EngineHooks",
    "EngramLookahead",
    "LookaheadTarget",
    "NgramHasher",
    "Settings",
    "coalesce_page_ranges",
    "close_all_lookaheads",
    "exc_summary",
    "install_model_state_hooks",
    "read_bool_env",
    "read_settings",
    "resolve_resident_scales",
    "resolve_warm_l1_scales",
    "slow_hash_positions",
    "warm_file_range",
    "warm_file_ranges",
]
