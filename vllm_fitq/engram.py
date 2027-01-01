# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 vllm-fitq-a100 contributors
"""Direct ``int8row`` Engram lookup tables from FITQ files.

DeepSeek-V4.1 n-gram tables are ``int8row`` records: one uint8 value per
element with a per-row fp16 scale, decoded as ``(u8 - 128) * scale``.  The
table can be served in two ways:

* ``ssd`` -- keep the table in the FITQ file on disk, read rows with
  ``pread`` on a bounded host-RAM row cache.  This is the default on hosts
  that cannot hold the whole table (about 184.5 GiB for the two tables).
  ``VLLM_ENGRAM_ROW_CACHE_GIB`` is an aggregate budget per table across TP
  ranks, allocated pro-rata by local rows with integer flooring.
* ``ram`` -- read the whole table into host RAM and copy rows from there.
  Intended for hosts with enough memory (roughly 200 GiB usable RAM).

``auto`` selects ``ram`` when the table and scales fit in the currently
available host memory, and ``ssd`` otherwise.  The 4-bit ``packedrow`` table
kind is rejected.

All GPU transfers use fixed staging buffers and a host callback on the
issuing stream, so the lookup can be captured and replayed by a CUDA graph.
When vLLM's prefetch path is enabled (``VLLM_ENGRAM_PREFETCH`` or the default
on a CUDA host), the host callback and decode run on a side stream and both
Engram layers overlap their row fetch with decoder compute.

The SSD row cache is set-associative LRU (``VLLM_ENGRAM_CACHE_WAYS``, default
8), keeps the local scale table resident by default
(``VLLM_ENGRAM_RESIDENT_SCALES=1``, one pread per miss instead of two), dedupes
and sorts row IDs within a lookup and fetches misses with a bounded worker
pool (``VLLM_ENGRAM_FETCH_THREADS``, default 8).  Counters stay available via
``counters()`` / ``stats()``; ``VLLM_ENGRAM_COUNTER_LOG=<path>`` writes one
JSONL line per lookup (or per ``VLLM_ENGRAM_COUNTER_LOG_INTERVAL`` seconds),
and without a path the logger reports cumulative/delta counters every 30 s.
"""
from __future__ import annotations

import json
import logging
import os
import time
from dataclasses import dataclass
from typing import Any

import torch

from .fitqfile import FitqFile

logger = logging.getLogger(__name__)

ENGRAM_PLACEMENTS = ("auto", "ssd", "ram")
PLACEMENT_ENV = "VLLM_ENGRAM_PLACEMENT"
ROW_CACHE_GIB_ENV = "VLLM_ENGRAM_ROW_CACHE_GIB"
PREFETCH_ENV = "VLLM_ENGRAM_PREFETCH"
COUNTER_LOG_ENV = "VLLM_ENGRAM_COUNTER_LOG"
COUNTER_LOG_INTERVAL_ENV = "VLLM_ENGRAM_COUNTER_LOG_INTERVAL"
DEFAULT_ROW_CACHE_GIB = 14.0
# DeepSeek-V4.1 with Mooncake services resident: 24 GiB/layer is the first
# safe rung from the 121.5 GiB host budget (50-57 GiB actual cache + ~1.5 GiB
# resident scales + ~18.5 GiB Mooncake owner, ~28-33 GiB spare).  It is used
# only as the DeepSeek adapter default when the env var is unset; the generic
# plugin default stays 14 and an explicit env value always wins.
DS_DEFAULT_ROW_CACHE_GIB = 24.0
GIB = 1 << 30
STATS_FIELDS = (
    "hits",
    "misses",
    "reads",
    "slots",
    "rows_requested",
    "duplicate_hits",
    "evictions",
    "pread_ops",
    "data_read_ns",
    "scale_read_ns",
    "fetch_wall_ns",
    "lookup_calls",
    "cache_ways",
    "cache_sets",
    "resident_scales",
    "fetch_threads",
)


def normalize_engram_placement(value: str | None) -> str:
    """Return one of ``auto``, ``ssd``, ``ram`` or raise ``ValueError``."""
    text = "auto" if value is None or not str(value).strip() else str(value).strip().lower()
    if text not in ENGRAM_PLACEMENTS:
        raise ValueError(
            f"unknown Engram placement {value!r}; expected one of {ENGRAM_PLACEMENTS}"
        )
    return text


def available_memory_bytes() -> int | None:
    """Best-effort ``MemAvailable`` of the host, or ``None`` if unknown."""
    try:
        with open("/proc/meminfo", encoding="ascii") as fh:
            for line in fh:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) * 1024
    except OSError:
        pass
    try:
        return int(os.sysconf("SC_AVPHYS_PAGES")) * int(os.sysconf("SC_PAGE_SIZE"))
    except (AttributeError, OSError, ValueError):
        return None


def resolve_engram_placement(
    requested: str | None = "auto",
    *,
    table_bytes: int,
    scale_bytes: int = 0,
    available_memory_bytes: int | None = None,
) -> str:
    """Resolve a placement request to ``ssd`` or ``ram``."""
    mode = normalize_engram_placement(requested)
    if mode in ("ssd", "ram"):
        return mode
    if table_bytes <= 0:
        return "ssd"
    if available_memory_bytes is None:
        available_memory_bytes = globals()["available_memory_bytes"]()
    needed = int(table_bytes) + max(0, int(scale_bytes))
    if available_memory_bytes is not None and int(available_memory_bytes) >= needed:
        return "ram"
    return "ssd"


def parse_row_cache_gib(value: str | float | None, default: float = DEFAULT_ROW_CACHE_GIB) -> float:
    """Parse ``VLLM_ENGRAM_ROW_CACHE_GIB``; 0 disables the row cache."""
    if value is None or value == "":
        return float(default)
    try:
        gib = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"invalid {ROW_CACHE_GIB_ENV} value {value!r}") from exc
    if gib < 0 or gib != gib:  # negative or NaN
        raise ValueError(f"{ROW_CACHE_GIB_ENV} must be a non-negative number, got {value!r}")
    return gib


def resolve_engram_prefetch(
    requested: bool | None = None, *, cuda_available: bool | None = None
) -> bool:
    """Resolve whether the plugin enables vLLM's Engram prefetch stream.

    ``VLLM_ENGRAM_PREFETCH=1`` / ``0`` overrides.  When unset the default is
    automatic: enabled on a CUDA host (the real serving path), disabled where
    CUDA is unavailable (CPU unit tests and hosts without a card).
    """
    if requested is not None:
        return bool(requested)
    raw = os.environ.get(PREFETCH_ENV)
    if raw is not None and str(raw).strip():
        text = str(raw).strip().lower()
        if text in ("1", "true", "on", "yes"):
            return True
        if text in ("0", "false", "off", "no"):
            return False
        raise ValueError(f"invalid {PREFETCH_ENV} value {raw!r}; expected 0 or 1")
    if cuda_available is None:
        try:
            cuda_available = bool(torch.cuda.is_available())
        except Exception:
            cuda_available = False
    return bool(cuda_available)


def row_cache_bytes(gib: float) -> int:
    return int(float(gib) * GIB)


def row_cache_slots(cache_bytes: int, row_bytes: int) -> int:
    """How many rows fit in the row cache (data bytes plus one fp16 scale)."""
    entry = int(row_bytes) + 2
    if cache_bytes <= 0 or entry <= 0:
        return 0
    return int(cache_bytes) // entry


def decode_int8row_rows(
    data: torch.Tensor, scales: torch.Tensor, *, out_dtype: torch.dtype = torch.bfloat16
) -> torch.Tensor:
    """Decode ``int8row`` rows: ``(uint8 - 128) * fp16_scale``."""
    if data.ndim != 2:
        raise ValueError(f"data must be 2-D, got shape {tuple(data.shape)}")
    if scales.ndim != 1 or scales.shape[0] != data.shape[0]:
        raise ValueError(
            f"scales shape {tuple(scales.shape)} does not match data rows {data.shape[0]}"
        )
    if data.dtype != torch.uint8:
        raise ValueError(f"data must be uint8, got {data.dtype}")
    values = (data.to(torch.float32) - 128.0) * scales.to(torch.float32).unsqueeze(1)
    return values.to(out_dtype)


@dataclass(frozen=True)
class EngramTableSpec:
    """Resolved location and placement of an ``int8row`` table or local row range."""

    name: str
    path: str
    data_offset: int
    scale_offset: int
    row_bytes: int
    rows: int
    placement: str
    cache_bytes: int = 0
    row_start: int = 0
    full_rows: int | None = None

    @property
    def total_rows(self) -> int:
        return self.full_rows if self.full_rows is not None else self.rows + self.row_start

    @property
    def table_bytes(self) -> int:
        return self.rows * self.row_bytes

    @property
    def scale_bytes(self) -> int:
        return self.rows * 2

    @property
    def full_table_bytes(self) -> int:
        return self.total_rows * self.row_bytes

    @property
    def full_scale_bytes(self) -> int:
        return self.total_rows * 2

    @property
    def num_rows(self) -> int:
        return self.rows

    @classmethod
    def from_model_file(
        cls,
        file: FitqFile,
        name: str,
        *,
        placement: str | None = None,
        available_memory_bytes: int | None = None,
        row_cache_gib: float | None = None,
        default_row_cache_gib: float = DEFAULT_ROW_CACHE_GIB,
        row_range: tuple[int, int] | None = None,
    ) -> "EngramTableSpec":
        if name not in file.tensors:
            raise ValueError(f"{name}: not in the FITQ file")
        rec = file.tensors[name]
        kind = rec.get("kind")
        if kind == "packedrow":
            raise NotImplementedError(
                f"{name}: 4-bit packedrow Engram tables are not supported; use int8row"
            )
        if kind != "int8row":
            raise ValueError(f"{name}: Engram table must be int8row, got {kind!r}")
        shape = rec.get("shape")
        if not isinstance(shape, (list, tuple)) or len(shape) != 2:
            raise ValueError(f"{name}: int8row table must be 2-D, got {shape!r}")
        full_rows, dim = int(shape[0]), int(shape[1])
        if full_rows <= 0 or dim <= 0:
            raise ValueError(f"{name}: int8row table has empty shape {shape!r}")
        if full_rows > (1 << 31) - 1:
            raise ValueError(f"{name}: table has too many rows for int32 ids ({full_rows})")
        start, end = row_range or (0, full_rows)
        if not 0 <= start < end <= full_rows:
            raise ValueError(f"{name}: invalid local row range {(start, end)} for {full_rows} rows")
        rows = end - start
        parts = rec.get("parts", {})
        if "u8" not in parts or "scale" not in parts:
            raise ValueError(f"{name}: int8row record needs u8 and scale parts")
        if int(parts["u8"][1]) != full_rows * dim:
            raise ValueError(
                f"{name}: u8 part is {parts['u8'][1]} bytes, expected {full_rows * dim}"
            )
        if int(parts["scale"][1]) != full_rows * 2:
            raise ValueError(
                f"{name}: scale part is {parts['scale'][1]} bytes, expected {full_rows * 2}"
            )
        data_path, data_offset = file.where(name, "u8")
        scale_path, scale_offset = file.where(name, "scale")
        if os.path.abspath(data_path) != os.path.abspath(scale_path):
            raise NotImplementedError(f"{name}: u8 and scale parts are in different files")
        data_offset += start * dim
        scale_offset += start * 2
        requested = placement if placement is not None else os.environ.get(PLACEMENT_ENV, "auto")
        resolved = resolve_engram_placement(
            requested,
            table_bytes=full_rows * dim,
            scale_bytes=full_rows * 2,
            available_memory_bytes=available_memory_bytes,
        )
        if resolved == "ram":
            cache_bytes = 0
        else:
            gib = (
                row_cache_gib
                if row_cache_gib is not None
                else parse_row_cache_gib(
                    os.environ.get(ROW_CACHE_GIB_ENV), default_row_cache_gib
                )
            )
            # Aggregate per-table budget across TP ranks.  Flooring each
            # rank's pro-rata share can leave a small remainder unallocated,
            # but the sum across ranks never exceeds the requested budget.
            cache_bytes = row_cache_bytes(gib) * rows // full_rows
        return cls(
            name=name,
            path=data_path,
            data_offset=int(data_offset),
            scale_offset=int(scale_offset),
            row_bytes=dim,
            rows=rows,
            placement=resolved,
            cache_bytes=cache_bytes,
            row_start=start,
            full_rows=full_rows,
        )


def _scalar_list(value: Any) -> list[int] | None:
    try:
        if hasattr(value, "tolist"):
            listed = value.tolist()
        else:
            listed = list(value)
        return [int(item) for item in listed]
    except (TypeError, ValueError):
        return None


def _counter_log_interval(path: str | None) -> float:
    raw = os.environ.get(COUNTER_LOG_INTERVAL_ENV)
    if raw is not None and str(raw).strip():
        try:
            value = float(raw)
        except ValueError as exc:
            raise ValueError(f"invalid {COUNTER_LOG_INTERVAL_ENV} value {raw!r}") from exc
        if value != value:
            raise ValueError(f"{COUNTER_LOG_INTERVAL_ENV} must not be NaN")
        return max(0.0, value)
    # A log path requests per-lookup JSONL by default; otherwise log
    # cumulative/delta counters to the Python logger every 30 seconds.
    return 0.0 if path is not None else 30.0


class FitqInt8RowTable:
    """Host-side backing table and fixed device staging for one ``int8row`` record."""

    def __init__(
        self,
        spec: EngramTableSpec,
        *,
        file: FitqFile | None = None,
        ops_module: Any | None = None,
        pin_memory: bool | None = None,
    ) -> None:
        if spec.placement not in ENGRAM_PLACEMENTS or spec.placement == "auto":
            raise ValueError(f"unresolved Engram placement: {spec.placement!r}")
        self.spec = spec
        self.file = file
        self.ops_module = ops_module
        self.pin_memory = pin_memory
        self.handle: int | None = None
        self._fd: int | None = None
        self._ram_table: torch.Tensor | None = None
        self._ram_scales: torch.Tensor | None = None
        self._empty_u8 = torch.empty((0,), dtype=torch.uint8)
        self._empty_f16 = torch.empty((0,), dtype=torch.float16)
        self.max_rows = 0
        self.device: torch.device | None = None
        self.host_ids: torch.Tensor | None = None
        self.stage_data: torch.Tensor | None = None
        self.stage_scales: torch.Tensor | None = None
        self.raw_data: torch.Tensor | None = None
        self.raw_scales: torch.Tensor | None = None
        self._counter_log_path = (os.environ.get(COUNTER_LOG_ENV) or "").strip() or None
        self._counter_log_interval = _counter_log_interval(self._counter_log_path)
        self._last_counter_time = 0.0
        self._last_counter_stats: dict[str, int] | None = None
        # Set by the DeepSeek adapter for per-layer counter identity and the
        # default-off L1 scale warm; the lookahead build attaches the
        # prefetch stats callback once its target is created.
        self.layer_id: int | None = None
        self.scale_warm_on_open = False
        self.scale_warm: dict[str, Any] | None = None
        self.prefetch_counters_fn: Any | None = None
        self._last_prefetch_stats: dict[str, int] | None = None

    @classmethod
    def from_model_file(
        cls,
        file: FitqFile,
        name: str,
        *,
        placement: str | None = None,
        available_memory_bytes: int | None = None,
        row_cache_gib: float | None = None,
        default_row_cache_gib: float = DEFAULT_ROW_CACHE_GIB,
        ops_module: Any | None = None,
        pin_memory: bool | None = None,
        row_range: tuple[int, int] | None = None,
    ) -> "FitqInt8RowTable":
        spec = EngramTableSpec.from_model_file(
            file,
            name,
            placement=placement,
            available_memory_bytes=available_memory_bytes,
            row_cache_gib=row_cache_gib,
            default_row_cache_gib=default_row_cache_gib,
            row_range=row_range,
        )
        return cls(spec, file=file, ops_module=ops_module, pin_memory=pin_memory)

    def _ops(self) -> Any:
        if self.ops_module is not None:
            return self.ops_module
        from .quant import ops

        return ops()

    def open(self) -> int:
        if self.handle is not None:
            return self.handle
        ops_mod = self._ops()
        if self.spec.placement == "ram":
            if self.file is None:
                raise ValueError("RAM Engram placement needs the source FitqFile")
            rows, dim = self.spec.rows, self.spec.row_bytes
            full_rows = self.spec.total_rows
            start = self.spec.row_start
            rec = self.file.tensors[self.spec.name]
            data = self.file.record_part(self.spec.name, rec, "u8", torch.uint8, (full_rows, dim))
            scales = self.file.record_part(self.spec.name, rec, "scale", torch.float16, (full_rows,))
            self._ram_table = torch.empty((rows, dim), dtype=torch.uint8, device="cpu")
            self._ram_table.copy_(data[start:start + rows])
            self._ram_scales = torch.empty((rows,), dtype=torch.float16, device="cpu")
            self._ram_scales.copy_(scales[start:start + rows])
            fd, data_base, scale_base, cache_bytes = -1, 0, 0, 0
        else:
            try:
                fd = os.open(self.spec.path, os.O_RDONLY)
                if hasattr(os, "posix_fadvise"):
                    os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_RANDOM)
            except OSError as exc:
                raise OSError(f"cannot open Engram table {self.spec.path}: {exc}") from exc
            self._fd = fd
            data_base, scale_base = self.spec.data_offset, self.spec.scale_offset
            cache_bytes = self.spec.cache_bytes
        try:
            self.handle = int(
                ops_mod.engram_create(
                    int(fd),
                    int(data_base),
                    int(scale_base),
                    int(self.spec.row_bytes),
                    int(self.spec.rows),
                    int(cache_bytes),
                )
            )
        except Exception:
            if self._fd is not None:
                os.close(self._fd)
                self._fd = None
            raise
        if self.scale_warm_on_open and self.scale_warm is None:
            self._maybe_warm_l1_scales(fd)
        return self.handle

    def _maybe_warm_l1_scales(self, fd: int) -> dict[str, Any]:
        """Record (or perform) the default-off layer-1 scale warm."""
        from .engram_lookahead import exc_summary, read_settings, resolve_resident_scales, warm_file_range

        info: dict[str, Any] = {"enabled": True, "layer_id": self.layer_id}
        if self.spec.placement != "ssd" or int(fd) < 0:
            info.update({"mode": "skipped_placement", "bytes": 0, "extra_bytes": 0, "ns": 0})
        elif resolve_resident_scales():
            info.update(
                {
                    "mode": "resident_scales",
                    "bytes": int(self.spec.rows) * 2,
                    "extra_bytes": 0,
                    "ns": 0,
                    "note": "scales already loaded into host RAM at open by VLLM_ENGRAM_RESIDENT_SCALES=1",
                }
            )
        else:
            try:
                mode = read_settings().mode_name
                result = warm_file_range(
                    int(fd), int(self.spec.scale_offset), int(self.spec.rows) * 2, mode
                )
                logical_bytes = int(self.spec.rows) * 2
                info.update(
                    {
                        "mode": result["mode"],
                        "bytes": logical_bytes,
                        "read_bytes": int(result["bytes"]),
                        "extra_bytes": logical_bytes,
                        "ranges": int(result["ranges"]),
                        "ns": int(result["ns"]),
                    }
                )
            except Exception as exc:  # noqa: BLE001 - warm is advisory
                info.update(
                    {"mode": "failed", "bytes": 0, "extra_bytes": 0, "ns": 0, "error": exc_summary(exc)}
                )
                logger.warning("Engram L1 scale warm failed for %s: %s", self.spec.name, info["error"])
        self.scale_warm = info
        return info

    def ensure_scale_warm(self) -> dict[str, Any] | None:
        """Ensure the configured L1 scale warm has run once the table is open."""
        if not self.scale_warm_on_open:
            return self.scale_warm
        if self.scale_warm is None and self._fd is not None:
            self._maybe_warm_l1_scales(self._fd)
        return self.scale_warm

    def prepare(self, max_rows: int, device: torch.device | str) -> None:
        """Allocate fixed staging/device buffers for up to ``max_rows`` ids."""
        if max_rows <= 0:
            raise ValueError("max_rows must be positive")
        dev = torch.device(device)
        pin = self.pin_memory
        if pin is None:
            pin = dev.type == "cuda" and torch.cuda.is_available()
        self.max_rows, self.device = int(max_rows), dev
        self.host_ids = torch.empty(self.max_rows, dtype=torch.int32, device="cpu", pin_memory=pin)
        self.stage_data = torch.empty(
            (self.max_rows, self.spec.row_bytes), dtype=torch.uint8, device="cpu", pin_memory=pin
        )
        self.stage_scales = torch.empty(
            self.max_rows, dtype=torch.float16, device="cpu", pin_memory=pin
        )
        self.raw_data = torch.empty(
            (self.max_rows, self.spec.row_bytes), dtype=torch.uint8, device=dev
        )
        self.raw_scales = torch.empty(self.max_rows, dtype=torch.float16, device=dev)

    def lookup(self, indices: torch.Tensor, out: torch.Tensor, background: bool = False) -> None:
        """Decode the rows for ``indices`` into ``out`` (same row-major layout)."""
        del background
        if indices.numel() == 0:
            return
        if self.handle is None:
            self.open()
        n = indices.numel()
        if self.raw_data is None or self.max_rows == 0:
            self.prepare(n, indices.device)
        if n > self.max_rows:
            raise ValueError(
                f"Engram lookup for {n} rows exceeds staging capacity {self.max_rows}"
            )
        if out.numel() != n * self.spec.row_bytes:
            raise ValueError(
                f"Engram output has {out.numel()} elements, expected {n * self.spec.row_bytes}"
            )
        ids = indices.reshape(-1).to(dtype=torch.int32, device=indices.device).contiguous()
        ram_table = self._ram_table if self._ram_table is not None else self._empty_u8
        ram_scales = self._ram_scales if self._ram_scales is not None else self._empty_f16
        start_ns = time.perf_counter_ns()
        self._ops().engram_lookup(
            int(self.handle),
            ids,
            self.host_ids,
            self.stage_data,
            self.stage_scales,
            self.raw_data,
            self.raw_scales,
            ram_table,
            ram_scales,
        )
        rows = decode_int8row_rows(
            self.raw_data[:n],
            self.raw_scales[:n],
            out_dtype=out.dtype,
        )
        out.copy_(rows.reshape(out.shape))
        elapsed_ns = time.perf_counter_ns() - start_ns
        self._maybe_log_counters(n, elapsed_ns)

    def counters(self) -> torch.Tensor | None:
        if self.handle is None:
            return None
        ops_mod = self._ops()
        if not hasattr(ops_mod, "engram_counters"):
            return None
        return ops_mod.engram_counters(int(self.handle))

    def stats(self) -> dict[str, int] | None:
        """Host row-store counters/stats as a dict, or ``None`` if unavailable."""
        if self.handle is None:
            return None
        ops_mod = self._ops()
        if hasattr(ops_mod, "engram_stats"):
            values = _scalar_list(ops_mod.engram_stats(int(self.handle)))
            if values is not None and len(values) >= len(STATS_FIELDS):
                return {name: int(value) for name, value in zip(STATS_FIELDS, values)}
        if hasattr(ops_mod, "engram_counters"):
            values = _scalar_list(ops_mod.engram_counters(int(self.handle)))
            if values is not None and len(values) >= 4:
                return {
                    name: int(value)
                    for name, value in zip(("hits", "misses", "reads", "slots"), values)
                }
        return None

    def _maybe_log_counters(self, rows: int, elapsed_ns: int) -> None:
        now = time.monotonic()
        interval = self._counter_log_interval
        path = self._counter_log_path
        if path is not None:
            due = interval <= 0.0 or self._last_counter_time == 0.0 or now - self._last_counter_time >= interval
        else:
            due = interval > 0.0 and (self._last_counter_time == 0.0 or now - self._last_counter_time >= interval)
        if not due:
            return
        stats = self.stats()
        if stats is None:
            return
        previous = self._last_counter_stats or {}
        delta = {
            name: int(value) - int(previous.get(name, 0))
            for name, value in stats.items()
            if name in STATS_FIELDS
        }
        hits = stats.get("hits", 0)
        misses = stats.get("misses", 0)
        total = hits + misses
        entry = {
            "ts": round(time.time(), 3),
            "pid": os.getpid(),
            "table": self.spec.name,
            "layer": self.layer_id,
            "row_start": self.spec.row_start,
            "rows": int(rows),
            "lookup_ms": round(elapsed_ns / 1e6, 3),
            "hits": int(hits),
            "misses": int(misses),
            "reads": int(stats.get("reads", 0)),
            "slots": int(stats.get("slots", 0)),
            "hit_rate": round(hits / total, 6) if total else None,
            "delta": delta,
        }
        if self.scale_warm is not None:
            entry["scale_warm"] = self.scale_warm
        if self.prefetch_counters_fn is not None:
            try:
                lookahead = self.prefetch_counters_fn()
            except Exception:  # noqa: BLE001 - logging must not fail a lookup
                lookahead = None
            if isinstance(lookahead, dict):
                previous_look = self._last_prefetch_stats or {}
                look_delta = {
                    key: int(value) - int(previous_look.get(key, 0))
                    for key, value in lookahead.items()
                    if isinstance(value, (int, bool))
                }
                entry["lookahead"] = lookahead
                entry["lookahead_delta"] = look_delta
                self._last_prefetch_stats = dict(lookahead)
        if path is not None:
            line = (json.dumps(entry, separators=(",", ":")) + "\n").encode()
            try:
                fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
                try:
                    os.write(fd, line)
                finally:
                    os.close(fd)
            except OSError as exc:
                logger.warning("cannot write %s: %s", path, exc)
        else:
            logger.info(
                "ENGRAM_COUNTERS table=%s rows=%d hits=%d misses=%d reads=%d slots=%d "
                "hit_rate=%.3f lookup_ms=%.2f delta_hits=%d delta_misses=%d "
                "delta_fetch_ms=%.2f delta_evictions=%d delta_duplicates=%d",
                self.spec.name,
                rows,
                stats.get("hits", 0),
                stats.get("misses", 0),
                stats.get("reads", 0),
                stats.get("slots", 0),
                (hits / total) if total else 0.0,
                elapsed_ns / 1e6,
                delta.get("hits", 0),
                delta.get("misses", 0),
                delta.get("fetch_wall_ns", 0) / 1e6,
                delta.get("evictions", 0),
                delta.get("duplicate_hits", 0),
            )
        self._last_counter_stats = dict(stats)
        self._last_counter_time = now

    def close(self) -> None:
        if self.handle is not None:
            try:
                self._ops().engram_destroy(int(self.handle))
            finally:
                self.handle = None
        if self._fd is not None:
            try:
                os.close(self._fd)
            except OSError:
                pass
            self._fd = None
        self._ram_table = None
        self._ram_scales = None

    def __enter__(self) -> "FitqInt8RowTable":
        self.open()
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


__all__ = [
    "COUNTER_LOG_ENV",
    "COUNTER_LOG_INTERVAL_ENV",
    "DEFAULT_ROW_CACHE_GIB",
    "DS_DEFAULT_ROW_CACHE_GIB",
    "ENGRAM_PLACEMENTS",
    "PREFETCH_ENV",
    "STATS_FIELDS",
    "EngramTableSpec",
    "FitqInt8RowTable",
    "available_memory_bytes",
    "decode_int8row_rows",
    "normalize_engram_placement",
    "parse_row_cache_gib",
    "resolve_engram_placement",
    "resolve_engram_prefetch",
    "row_cache_bytes",
    "row_cache_slots",
]
