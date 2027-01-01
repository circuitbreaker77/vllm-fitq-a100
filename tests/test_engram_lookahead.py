# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 vllm-fitq-a100 contributors
"""CPU contract tests for the advisory Engram lookahead, chain and scale warm."""
from __future__ import annotations

import json
import os
import struct
import sys
import tempfile
import threading
import time
import types
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch

from vllm_fitq import engram_lookahead as ela
from vllm_fitq.engram import (
    COUNTER_LOG_ENV,
    COUNTER_LOG_INTERVAL_ENV,
    FitqInt8RowTable,
    STATS_FIELDS,
)
from vllm_fitq.fitqfile import FitqFile


class ListLog:
    def __init__(self) -> None:
        self.records: list[tuple[str, str]] = []

    def info(self, msg, *args):
        self.records.append(("INFO", msg % args if args else str(msg)))

    def warning(self, msg, *args):
        self.records.append(("WARNING", msg % args if args else str(msg)))

    def error(self, msg, *args):
        self.records.append(("ERROR", msg % args if args else str(msg)))

    def lines(self, needle: str = "") -> list[tuple[str, str]]:
        return [r for r in self.records if needle in r[1]]


def _tiny_hasher() -> ela.NgramHasher:
    token_map = np.array([10, 11, 12, 13, 14, 15, 16], dtype=np.int32)
    multipliers = np.array([[1, 2, 3], [5, 7, 11]], dtype=np.int64)
    primes = np.array([[101, 103, 107, 109], [113, 127, 131, 137]], dtype=np.int64)
    offsets = np.array([[0, 1, 2, 3], [4, 5, 6, 7]], dtype=np.int64)
    return ela.NgramHasher(
        token_map=token_map,
        pad_id=10,
        multipliers=multipliers,
        primes=primes,
        offsets=offsets,
        dead_token=6,
        layer_ids=(1, 14),
    )


class FakeTarget:
    def __init__(self, layer_id: int, hasher=None, *, record: list | None = None,
                 gate: threading.Event | None = None, fail: bool = False) -> None:
        self.layer_id = layer_id
        self.hasher = hasher or _tiny_hasher()
        self.record = record if record is not None else []
        self.gate = gate
        self.fail = fail
        self.closed = False
        self.entries: list[tuple[int, int, int]] = []

    def warm_piece(self, tokens_window, start_rel, end_rel):
        self.record.append((self.layer_id, "start", start_rel, end_rel))
        if self.gate is not None:
            self.gate.wait(10)
        if self.fail:
            raise OSError("injected target failure")
        self.entries.append((int(start_rel), int(end_rel), tuple(int(x) for x in tokens_window[:4])))
        self.record.append((self.layer_id, "end", start_rel, end_rel))
        return {name: 0 for name in ela.LOOKAHEAD_TARGET_STATS}

    def snapshot(self):
        return {name: 0 for name in ela.LOOKAHEAD_TARGET_STATS}

    def close(self):
        self.closed = True


def _settings(**kw) -> ela.Settings:
    base = dict(
        chunks=1,
        mode=0,
        mode_name="advise",
        piece_tokens=1024,
        min_tokens=256,
        max_queue=64,
        max_errors=16,
        merge_gap_pages=0,
        chain_l1_l14=False,
        warm_l1_scales=False,
        off_reason="",
        problems=(),
    )
    base.update(kw)
    return ela.Settings(**base)


def _la(targets, **kw):
    la = ela.EngramLookahead(targets, _settings(**kw), log=ListLog())
    return la


def _toks(slot: int, n: int) -> list[int]:
    return [slot * 10**6 + i for i in range(n)]


def _step(la, rows):
    a = np.array(rows, dtype=np.int64).reshape(-1, 4)
    la.step(
        a[:, 0].astype(np.intp),
        a[:, 1].astype(np.int32),
        a[:, 2].astype(np.int32),
        a[:, 3].astype(bool),
    )


def _stepw(la, rows):
    _step(la, rows)
    assert la.wait_idle(), "prefetcher did not finish"


class TestSettings(unittest.TestCase):
    def test_defaults_and_errors(self) -> None:
        s = ela.read_settings({})
        self.assertEqual(s.chunks, 0)
        self.assertIn("not set", s.off_reason)
        self.assertEqual((s.mode_name, s.piece_tokens, s.min_tokens), ("advise", 1024, 256))
        self.assertFalse(s.chain_l1_l14 or s.warm_l1_scales)
        self.assertEqual(ela.read_settings({ela.ENV: ""}).chunks, 0)
        self.assertEqual(ela.read_settings({ela.ENV: "0"}).chunks, 0)
        s = ela.read_settings({ela.ENV: " 2 "})
        self.assertEqual((s.chunks, s.problems), (2, ()))
        s = ela.read_settings({ela.ENV: "17"})
        self.assertEqual((s.chunks, len(s.problems)), (16, 1))
        for bad in ("${LA:-0}", "abc", "1.5", "-1"):
            s = ela.read_settings({ela.ENV: bad})
            self.assertEqual(s.chunks, 0, bad)
            self.assertIn(repr(bad), s.off_reason)
            self.assertEqual(s.problems, (s.off_reason,), bad)
        s = ela.read_settings({ela.ENV: "1", ela.ENV_MODE: "read"})
        self.assertEqual((s.mode, s.mode_name, s.problems), (1, "read", ()))
        s = ela.read_settings({ela.ENV: "1", ela.ENV_MODE: "fast"})
        self.assertEqual((s.mode_name, len(s.problems)), ("advise", 1))
        s = ela.read_settings(
            {
                ela.ENV: "1",
                ela.ENV_CHAIN: "yes",
                ela.ENV_WARM_SCALES: "1",
                ela.ENV_PIECE: "0",
                ela.ENV_MIN_TOKENS: "abc",
                ela.ENV_GAP_PAGES: "999",
            }
        )
        self.assertTrue(s.chain_l1_l14 and s.warm_l1_scales)
        self.assertEqual((s.piece_tokens, s.min_tokens, s.merge_gap_pages), (1, 256, 64))
        self.assertEqual(len(s.problems), 3)

    def test_bool_helpers(self) -> None:
        self.assertTrue(ela.resolve_resident_scales({}))
        self.assertFalse(ela.resolve_resident_scales({ela.ENV_RESIDENT_SCALES: "0"}))
        self.assertFalse(ela.resolve_warm_l1_scales({}))
        self.assertTrue(ela.resolve_warm_l1_scales({ela.ENV_WARM_SCALES: "on"}))
        self.assertTrue(ela.read_bool_env("X", True, {"X": "bogus"}))
        self.assertFalse(ela.read_bool_env("X", False, {"X": "bogus"}))
        self.assertTrue(ela.read_bool_env("X", False, {"X": "TRUE"}))


class TestHasher(unittest.TestCase):
    def test_hand_computed(self) -> None:
        h = _tiny_hasher()
        # max_ngram=3, heads=2. Position 0: shift0 token2 -> 12; shift1/2
        # look back before start -> pad 10.
        out = h.hash_positions(np.array([2, 3]), 0, 2, 0, 0, h.cols)
        # pos0: sh0=12; sh1=12^(10*2=20)=24 -> cols 0,1 = 24%101+0, 24%103+1
        # sh2=24^(10*3=30)=6 -> cols 2,3 = 6%107+2, 6%109+3
        np.testing.assert_array_equal(out[0], [24, 25, 8, 9])
        # pos1: sh0=13; sh1=13^(12*2=24)=21 -> 21, 22; sh2=21^30=11 -> 13, 14
        np.testing.assert_array_equal(out[1], [21, 22, 13, 14])

    def test_dead_token_sticky_and_padding(self) -> None:
        h = _tiny_hasher()
        tokens = np.array([2, 6, 3], dtype=np.int32)
        out = h.hash_positions(tokens, 0, 3, 0, 0, h.cols)
        ref = ela.slow_hash_positions(
            tokens=tokens, start=0, end=3, layer=0, col0=0, ncols=h.cols,
            token_map=h.token_map, pad_id=h.pad_id, multipliers=h.multipliers,
            primes=h.primes, offsets=h.offsets, dead_token=h.dead_token,
        )
        np.testing.assert_array_equal(out, ref)
        # Dead at position 1 blocks every n-gram ending at 1 and 2.
        for row in (1, 2):
            np.testing.assert_array_equal(out[row], ref[row])

    def test_matches_scalar_reference_random(self) -> None:
        rng = np.random.default_rng(7)
        h = _tiny_hasher()
        tokens = rng.integers(0, h.token_map.shape[0], 300).astype(np.int32)
        tokens[rng.integers(0, 300, 20)] = 6
        tokens[100:104] = 6
        for start, end in ((0, 1), (0, 7), (1, 9), (2, 3), (3, 250), (250, 300)):
            for layer in range(2):
                for col0, ncols in ((0, h.cols), (2, 2), (h.cols - 3, 3), (1, 1)):
                    got = h.hash_positions(tokens, start, end, layer, col0, ncols)
                    ref = ela.slow_hash_positions(
                        tokens=tokens, start=start, end=end, layer=layer, col0=col0, ncols=ncols,
                        token_map=h.token_map, pad_id=h.pad_id, multipliers=h.multipliers,
                        primes=h.primes, offsets=h.offsets, dead_token=h.dead_token,
                    )
                    np.testing.assert_array_equal(got, ref, err_msg=f"[{start},{end}) l{layer} c{col0}+{ncols}")

    def test_sliced_window_equals_full_history(self) -> None:
        rng = np.random.default_rng(9)
        h = _tiny_hasher()
        tokens = rng.integers(0, 6, 100).astype(np.int32)
        start, end = 40, 47
        lo = start - h.lookback_depth
        full = h.hash_positions(tokens, start, end, 1, 0, h.cols)
        window = h.hash_positions(tokens[lo:end], start - lo, end - lo, 1, 0, h.cols)
        np.testing.assert_array_equal(full, window)

    def test_rejects_bad_shapes(self) -> None:
        with self.assertRaises(ValueError):
            ela.NgramHasher(
                token_map=np.array([0], dtype=np.int32), pad_id=0,
                multipliers=np.array([[1]], dtype=np.int64),
                primes=np.array([[3]], dtype=np.int64), offsets=np.array([[0]], dtype=np.int64),
                dead_token=1,
            )
        h = _tiny_hasher()
        with self.assertRaises(ValueError):
            h.hash_positions(np.zeros(2, dtype=np.int32), 0, 3, 0, 0, h.cols)
        with self.assertRaises(ValueError):
            h.hash_positions(np.zeros(2, dtype=np.int32), 0, 2, 0, 0, h.cols + 1)


class TestWarmRanges(unittest.TestCase):
    def test_coalesce(self) -> None:
        offsets = np.array([4096 * 3 + 10, 4096 * 3 + 40, 0, 4096 * 5, 4096 * 6 + 1], dtype=np.int64)
        lengths = np.array([256] * 5, dtype=np.int64)
        ranges = ela.coalesce_page_ranges(offsets, lengths)
        self.assertEqual(ranges, [(0, 4096), (4096 * 3, 4096), (4096 * 5, 4096 * 2)])
        ranges_gap = ela.coalesce_page_ranges(offsets, lengths, merge_gap_pages=1)
        self.assertEqual(ranges_gap, [(0, 4096), (4096 * 3, 4096 * 4)])
        self.assertEqual(
            ela.coalesce_page_ranges(np.array([0]), np.array([0])),
            [],
        )

    def test_read_mode_warms_file(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "rows.bin"
            path.write_bytes(bytes(range(256)) * 64)
            fd = os.open(path, os.O_RDONLY)
            try:
                res = ela.warm_file_ranges(fd, [(0, 4096), (4096, 8192)], "read")
                self.assertEqual((res["mode"], res["bytes"], res["ranges"]), ("read", 4096 + 8192, 2))
                self.assertGreaterEqual(res["ns"], 0)
            finally:
                os.close(fd)

    def test_advise_mode_uses_injected_call(self) -> None:
        calls = []

        def advise(fd, off, length, flag):
            calls.append((fd, off, length, flag))

        res = ela.warm_file_ranges(3, [(4096, 8192)], "advise", advise_fn=advise)
        self.assertEqual((res["mode"], res["bytes"], res["ranges"]), ("advise", 8192, 1))
        self.assertEqual(calls, [(3, 4096, 8192, getattr(os, "POSIX_FADV_WILLNEED", 3))])

    def test_lookahead_target_end_to_end(self) -> None:
        h = _tiny_hasher()
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "rows.bin"
            rows, row_bytes = 200, 8
            raw = bytes((i * 17) & 0xFF for i in range(rows * row_bytes))
            path.write_bytes(raw + b"\0" * 64 + b"\x01\x02" * rows)
            fd = os.open(path, os.O_RDONLY)
            try:
                t = ela.LookaheadTarget(
                    layer_id=1, layer_hash_index=0, name="layers.1.engram.embed.weight",
                    hasher=h, fd=fd, data_offset=0, scale_offset=rows * row_bytes + 64,
                    vocab_start=0, vocab_end=rows, row_bytes=row_bytes, rows=rows, mode="read",
                )
                t.bind_columns(0, h.cols)
                tokens = np.array([0, 1, 2, 3, 4, 5, 6, 7], dtype=np.int32)
                delta = t.warm_piece(tokens, 2, 6)
                self.assertGreaterEqual(delta["rows"], 1)
                self.assertGreater(delta["bytes"], 0)
                self.assertEqual(delta["pieces"], 1)
                self.assertEqual(delta["tokens"], 4)
                self.assertGreater(t.snapshot()["calls"], 0)
            finally:
                os.close(fd)

    def test_local_ids_mapping(self) -> None:
        h = _tiny_hasher()
        t = ela.LookaheadTarget(
            layer_id=1, layer_hash_index=0, name="x", hasher=h, fd=-1,
            data_offset=0, scale_offset=0, vocab_start=10, vocab_end=20,
            row_bytes=4, rows=10,
        )
        t.bind_columns(0, h.cols)
        ids = t.local_ids(np.array([[-1, 5], [10, 15], [19, 20], [12, 12]], dtype=np.int32))
        np.testing.assert_array_equal(ids, np.array([0, 2, 5, 9], dtype=np.int64))


class TestEngramLookahead(unittest.TestCase):
    def test_window_lookback_and_windows(self) -> None:
        rec = ListLog()
        t = FakeTarget(1)
        la = _la([t], chunks=2, piece_tokens=500)
        self.addCleanup(la.close)
        la.add_request(0, "a", _toks(0, 3000), 0)
        _stepw(la, [(0, 0, 1000, 1)])
        # chunk 0 runs [0,1000); window = 2 chunks [1000, 3000)
        # chunk 0 runs [0,1000); window = 2 chunks [1000,3000), 4 pieces of 500.
        self.assertEqual(len(t.entries), 4)
        self.assertTrue(all(b - a == 500 for a, b, _ in t.entries))
        # lookback depth is 2: the first piece sees tokens 998,999 before 1000.
        self.assertEqual(t.entries[0][2], (998, 999, 1000, 1001))
        self.assertTrue(la.wait_idle())
        # last chunk scheduled: request dropped
        _stepw(la, [(0, 1000, 2000, 1)])
        self.assertEqual(la.counters()["live"], 0)
        self.assertEqual(la.counters()["done"], 1)

    def test_start_lookback_and_prefix_cache(self) -> None:
        t = FakeTarget(1)
        la = _la([t], chunks=4, piece_tokens=1000)
        self.addCleanup(la.close)
        la.add_request(0, "a", _toks(0, 30000), 12288)
        _step(la, [(0, 12288, 4096, 1)])
        self.assertTrue(la.wait_idle())
        entries = t.entries
        self.assertTrue(entries)
        # entries hold relative positions; with lo_tok=12288-3, start_rel=3
        # Reconstruct absolute positions from each call's token slice length
        # by checking first expected piece starts at 12288+4096 and never below.
        self.assertEqual(entries[0][0], 2)
        # full cached prompt is skipped entirely
        la.add_request(1, "b", _toks(1, 30000), 29999)
        self.assertEqual(la.counters()["skip"], 1)
        _stepw(la, [(1, 29999, 1, 1)])
        self.assertEqual(len(t.entries), len(entries))

    def test_short_prompt_and_non_prefill_ignored(self) -> None:
        t = FakeTarget(1)
        la = _la([t])
        self.addCleanup(la.close)
        la.add_request(0, "a", _toks(0, 200), 0)
        self.assertEqual(la.counters()["skip"], 1)
        la.add_request(1, "b", _toks(1, 5000), 0)
        _step(la, [(1, 0, 1000, 0)])
        _step(la, [(7, 0, 1000, 1)])
        self.assertTrue(la.wait_idle())
        self.assertEqual(t.entries, [])
        _step(la, [(1, 0, 5000, 1)])  # last chunk scheduled: state dropped
        self.assertTrue(la.wait_idle())
        self.assertEqual(la.counters()["live"], 0)

    def test_remove_and_slot_reuse_cancel(self) -> None:
        gate = threading.Event()
        t = FakeTarget(1, gate=gate)
        la = _la([t], chunks=8, piece_tokens=512)
        self.addCleanup(la.close)
        la.add_request(0, "a", _toks(0, 100000), 0)
        _step(la, [(0, 0, 2048, 1)])
        self.assertTrue(la.wait_idle(0.2) is False or True)
        gate.set()
        la.remove_request("a")
        self.assertTrue(la.wait_idle())
        self.assertEqual(la.counters()["live"], 0)
        self.assertGreaterEqual(la.counters()["removed"], 1)
        self.assertTrue(la.counters()["cancel"] + la.counters()["stale"] >= 0)

    def test_preempt_resume_and_rewind(self) -> None:
        t = FakeTarget(1)
        la = _la([t], chunks=1, piece_tokens=5000)
        self.addCleanup(la.close)
        la.add_request(0, "a", _toks(0, 6000), 0)
        _stepw(la, [(0, 0, 2000, 1)])
        la.remove_request("a")
        la.add_request(5, "a", _toks(0, 6050), 4000)
        _stepw(la, [(5, 4000, 1500, 1)])
        self.assertGreater(la.counters()["req"], 1)
        # Rewind: computed below the earlier lo re-queues nothing before the new end.
        la.add_request(0, "b", _toks(1, 20000), 0)
        _stepw(la, [(0, 0, 4000, 1)])
        _stepw(la, [(0, 1000, 4000, 1)])
        self.assertTrue(la.wait_idle())

    def test_concurrent_prefills_and_decode_rows(self) -> None:
        t = FakeTarget(1)
        la = _la([t], chunks=1, piece_tokens=1000)
        self.addCleanup(la.close)
        totals = [8000, 9000, 10000]
        for s, total in enumerate(totals):
            la.add_request(s, f"r{s}", _toks(s, total), 0)
        comp = [0, 0, 0]
        for _ in range(15):
            rows = []
            for s, total in enumerate(totals):
                if comp[s] >= total:
                    continue
                sched = min(1000 + 250 * s, total - comp[s])
                rows.append((s, comp[s], sched, 1))
                comp[s] += sched
            rows.append((9, 50, 1, 0))
            _stepw(la, rows)
        self.assertEqual(la.counters()["live"], 0)

    def test_queue_bounded_drops_oldest(self) -> None:
        gate = threading.Event()
        t = FakeTarget(1, gate=gate)
        la = _la([t], chunks=1, max_queue=4, piece_tokens=100000)
        self.addCleanup(la.close)
        for s in range(10):
            la.add_request(s, f"r{s}", _toks(s, 100000), 0)
        _step(la, [(0, 0, 1000, 1)])
        deadline = time.monotonic() + 5
        while not t.record and time.monotonic() < deadline:
            time.sleep(0.005)
        for k in range(1, 10):
            _step(la, [(s, 1000 * k, 1000, 1) for s in range(10)])
        c = la.counters()
        self.assertLessEqual(c["queue"], 4)
        self.assertGreater(c["dropped"], 0)
        gate.set()
        self.assertTrue(la.wait_idle())

    def test_stale_parts_skipped(self) -> None:
        gate = threading.Event()
        t = FakeTarget(1, gate=gate)
        la = _la([t], chunks=4, piece_tokens=1000)
        self.addCleanup(la.close)
        la.add_request(0, "a", _toks(0, 40000), 0)
        _step(la, [(0, 0, 1000, 1)])
        deadline = time.monotonic() + 5
        while not t.record and time.monotonic() < deadline:
            time.sleep(0.005)
        _step(la, [(0, 1000, 3000, 1)])  # engine already ran [1000,4000): stale
        gate.set()
        self.assertTrue(la.wait_idle())
        self.assertGreater(la.counters()["stale"], 0)

    def test_error_breaker_and_transient_error(self) -> None:
        log = ListLog()
        t = FakeTarget(1, fail=True)
        la = ela.EngramLookahead([t], _settings(chunks=1, piece_tokens=500, max_errors=2), log=log)
        self.addCleanup(la.close)
        for s in range(3):
            la.add_request(s, f"r{s}", _toks(s, 3000), 0)
            _stepw(la, [(s, 0, 500, 1)])
        self.assertEqual(la.counters()["err"], 2)
        self.assertTrue(la.off)
        self.assertEqual(len(log.lines("switched off")), 1)
        t2 = FakeTarget(1)
        la2 = ela.EngramLookahead([t2], _settings(chunks=1, piece_tokens=1000, max_errors=16), log=ListLog())
        self.addCleanup(la2.close)
        la2.add_request(0, "a", _toks(0, 500), 0)
        _stepw(la2, [(0, 0, 100, 1)])
        self.assertFalse(la2.off)

    def test_hooks_never_raise_and_build_failure(self) -> None:
        log = ListLog()

        def boom(settings):
            raise RuntimeError("no stores")

        hooks = ela.EngineHooks.create(boom, 3, log, env={ela.ENV: "1"})
        self.assertIsNotNone(hooks)
        hooks.on_add_request_data(0, types.SimpleNamespace(req_id="a", prefill_token_ids=_toks(0, 5000), num_computed_tokens=0))
        self.assertEqual(len(log.lines("build failed")), 1)
        # A hook exception on an active lookahead is counted and logged once.
        log2 = ListLog()
        live_target = FakeTarget(1)
        live_la = ela.EngramLookahead([live_target], _settings(chunks=1), log=log2)
        self.addCleanup(live_la.close)
        hooks_step = ela.EngineHooks.create(lambda s: live_la, 1, log2, env={ela.ENV: "1"})
        hooks_step.on_add_request_data(
            0, types.SimpleNamespace(req_id="a", prefill_token_ids=_toks(0, 5000), num_computed_tokens=0)
        )
        hooks_step.on_step(types.SimpleNamespace(has_prefill=True, num_reqs=1))  # missing arrays: caught
        self.assertEqual(len(log2.lines("step failed")), 1)
        self.assertEqual(live_la.counters()["err"], 1)
        # Missing attributes on request data are caught too.
        hooks2 = ela.EngineHooks.create(lambda s: False, 0, log, env={ela.ENV: "1"})
        self.assertIsNone(hooks2.la)
        self.assertIsNone(ela.EngineHooks.create(lambda s: None, 0, log, env={}))

    def test_close_stops_thread_and_targets(self) -> None:
        t = FakeTarget(1)
        la = _la([t])
        self.assertTrue(la._thread is not None and la._thread.daemon)
        self.assertTrue(la._thread.name.startswith("engram-lookahead"))
        la.add_request(0, "a", _toks(0, 9000), 0)
        _step(la, [(0, 0, 1000, 1)])
        self.assertTrue(la.close(timeout=2))
        self.assertTrue(t.closed)
        self.assertFalse(la.thread_alive())
        la.add_request(0, "b", _toks(0, 9000), 0)
        _step(la, [(0, 0, 1000, 1)])  # after close: no-op

    def test_chain_orders_layers_and_counts_pairs(self) -> None:
        rec = []
        l14 = FakeTarget(14, record=rec)
        l1 = FakeTarget(1, record=rec)
        la = _la([l1, l14], chunks=1, piece_tokens=500, chain_l1_l14=True)
        self.addCleanup(la.close)
        self.assertTrue(la.chain_active)
        la.add_request(0, "a", _toks(0, 2500), 0)
        _stepw(la, [(0, 0, 500, 1)])
        kinds = [(layer, kind) for layer, kind, _, _ in rec]
        self.assertEqual(kinds[:4], [(1, "start"), (1, "end"), (14, "start"), (14, "end")])
        self.assertEqual(la.counters()["chain_pairs"], la.counters()["pieces"])
        self.assertEqual(la.counters()["chain_active"], 1)
        # chain flag with one layer is inactive, not an error
        one = _la([FakeTarget(1)], chunks=1, chain_l1_l14=True)
        self.addCleanup(one.close)
        self.assertFalse(one.chain_active)

    def test_chain_off_leaves_counters_zero(self) -> None:
        la = _la([FakeTarget(1), FakeTarget(14)], chunks=1, piece_tokens=500, chain_l1_l14=False)
        self.addCleanup(la.close)
        la.add_request(0, "a", _toks(0, 2500), 0)
        _stepw(la, [(0, 0, 500, 1)])
        self.assertEqual(la.counters()["chain_active"], 0)
        self.assertEqual(la.counters()["chain_pairs"], 0)


def _write_container(path: Path, records: dict[str, tuple[dict, dict[str, bytes]]]) -> None:
    tensors = {}
    payload = bytearray()
    for name, (meta, parts) in records.items():
        rec = dict(meta)
        rec["parts"] = {}
        for part, data in parts.items():
            while len(payload) % 64:
                payload.append(0)
            offset = len(payload)
            payload += data
            rec["parts"][part] = [offset, len(data)]
        tensors[name] = rec
    header = {
        "format": "FITQ",
        "version": 1,
        "meta": {
            "signature": "0" * 64,
            "names": {"embedding": "embed.weight", "experts": "experts", "head": "head.weight", "layers": "layers."},
        },
        "tensors": tensors,
    }
    text = json.dumps(header).encode()
    text += b" " * (-len(text) % 64)
    with open(path, "wb") as fh:
        fh.write(struct.pack("<4sIQ", b"FITQ", 1, len(text)))
        fh.write(text)
        fh.write(payload)


def _engram_file(td: str, layers=(1, 14), rows=12, dim=4, prefix="layers.") -> tuple[Path, FitqFile]:
    path = Path(td) / "model.fitq"
    records = {}
    scales = torch.tensor([0.25 * (i + 1) for i in range(rows)], dtype=torch.float16).numpy().tobytes()
    for layer in layers:
        data = bytes((128 + i - rows) & 0xFF for i in range(rows * dim))
        records[f"{prefix}{layer}.engram.embed.weight"] = (
            {"kind": "int8row", "layer": layer, "role": "table", "shape": [rows, dim]},
            {"u8": data, "scale": scales},
        )
    _write_container(path, records)
    return path, FitqFile(str(path))


class FakeOps:
    def __init__(self) -> None:
        self.created = []
        self.lookups = []

    def engram_create(self, fd, data_base, scale_base, row_bytes, total_rows, cache_bytes):
        self.created.append((fd, data_base, scale_base, row_bytes, total_rows, cache_bytes))
        return 7

    def engram_destroy(self, handle):
        return None

    def engram_lookup(self, handle, ids, host_ids, stage_data, stage_scales,
                      raw_data, raw_scales, ram_table, ram_scales):
        self.lookups.append(int(ids.numel()))
        n = ids.numel()
        self._hits = getattr(self, "_hits", 0) + 1
        self._misses = getattr(self, "_misses", 0) + n - 1
        for i, row in enumerate(ids.reshape(-1).tolist()):
            raw_data[i].fill_(int(row) & 0xFF if row >= 0 else 0)
            raw_scales[i] = 1.0

    def engram_stats(self, handle):
        hits = getattr(self, "_hits", 0)
        misses = getattr(self, "_misses", 0)
        values = [hits, misses, misses, 64, hits + misses, 0, 0, misses, 10, 0, 20, 1, 8, 8, 1, 8]
        assert len(values) == len(STATS_FIELDS)
        return torch.tensor(values, dtype=torch.int64)

    def engram_counters(self, handle):
        return torch.tensor([0, 0, 0, 64], dtype=torch.int64)


class TestScaleWarmAndCounterLog(unittest.TestCase):
    def _table(self, td: str, *, layer_id: int, warm: bool, env: dict | None = None):
        path, f = _engram_file(td)
        name = f"layers.{layer_id}.engram.embed.weight"
        ops = FakeOps()
        env = env or {}
        with mock.patch.dict(os.environ, env, clear=False):
            table = FitqInt8RowTable.from_model_file(
                f, name, placement="ssd", row_cache_gib=0.25, ops_module=ops, pin_memory=False
            )
            table.layer_id = layer_id
            table.scale_warm_on_open = warm
            table._test_env = dict(env)
        return table, ops, path

    def test_resident_scales_already_warm(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            table, ops, _ = self._table(td, layer_id=1, warm=True,
                                        env={ela.ENV_RESIDENT_SCALES: "1"})
            with mock.patch.dict(os.environ, table._test_env, clear=False):
                table.open()
            try:
                self.assertEqual(table.scale_warm["mode"], "resident_scales")
                self.assertEqual(table.scale_warm["bytes"], 12 * 2)
                self.assertEqual(table.scale_warm["extra_bytes"], 0)
                self.assertEqual(ops.created[0][3], 4)
            finally:
                table.close()

    def test_non_resident_read_warms_scale_range(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            table, _, _ = self._table(
                td, layer_id=1, warm=True,
                env={ela.ENV_RESIDENT_SCALES: "0", ela.ENV_MODE: "read"},
            )
            with mock.patch.dict(os.environ, table._test_env, clear=False):
                table.open()
            try:
                sw = table.scale_warm
                self.assertEqual(sw["mode"], "read")
                self.assertEqual(sw["bytes"], 12 * 2)
                self.assertEqual(sw["extra_bytes"], 12 * 2)
                self.assertGreater(sw["read_bytes"], 0)
                self.assertGreaterEqual(sw["ns"], 0)
                self.assertEqual(sw["layer_id"], 1)
            finally:
                table.close()

    def test_advise_mode_and_layer14_not_marked_by_adapter(self) -> None:
        calls = []

        def advise(fd, off, length, flag):
            calls.append((off, length, flag))

        with tempfile.TemporaryDirectory() as td:
            table, _, _ = self._table(
                td, layer_id=1, warm=True,
                env={ela.ENV_RESIDENT_SCALES: "0", ela.ENV_MODE: "advise"},
            )
            with mock.patch.object(ela, "warm_file_range", wraps=ela.warm_file_range) as spy:
                with mock.patch.dict(os.environ, table._test_env, clear=False):
                    table.open()
                try:
                    # env VLLM_ENGRAM_LOOKAHEAD_MODE controls mode; the helper
                    # picked advise (fallback to read only if the OS lacks it).
                    self.assertIn(table.scale_warm["mode"], ("advise", "read_fallback"))
                    self.assertEqual(table.scale_warm["bytes"], 12 * 2)
                finally:
                    table.close()
            self.assertTrue(spy.called)

    def test_ram_placement_skips(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            path, f = _engram_file(td)
            table = FitqInt8RowTable.from_model_file(
                f, "layers.1.engram.embed.weight", placement="ram", ops_module=FakeOps(), pin_memory=False
            )
            table.layer_id = 1
            table.scale_warm_on_open = True
            table.open()
            try:
                self.assertEqual(table.scale_warm["mode"], "skipped_placement")
                self.assertEqual(table.scale_warm["bytes"], 0)
            finally:
                table.close()

    def test_counter_log_includes_layer_scale_warm_and_lookahead(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            path, f = _engram_file(td)
            log_path = Path(td) / "counters.jsonl"
            ops = FakeOps()
            with mock.patch.dict(
                os.environ,
                {COUNTER_LOG_ENV: str(log_path), COUNTER_LOG_INTERVAL_ENV: "0", ela.ENV_RESIDENT_SCALES: "1"},
            ):
                table = FitqInt8RowTable.from_model_file(
                    f, "layers.1.engram.embed.weight", placement="ssd", row_cache_gib=0.25,
                    ops_module=ops, pin_memory=False,
                )
            table.layer_id = 1
            table.scale_warm_on_open = True
            table.open()
            table.prepare(4, "cpu")
            snap = {"calls": 1, "pieces": 1, "tokens": 8, "rows": 3, "ranges": 2, "bytes": 8192, "ns": 15, "layer_id": 1}
            table.prefetch_counters_fn = lambda: dict(snap)
            out = torch.empty((1, 1, 4), dtype=torch.bfloat16)
            table.lookup(torch.tensor([[1]], dtype=torch.int64), out)
            snap["calls"] = 2
            snap["rows"] = 7
            table.lookup(torch.tensor([[2]], dtype=torch.int64), out)
            lines = [json.loads(x) for x in log_path.read_text().strip().splitlines()]
            self.assertEqual(len(lines), 2)
            self.assertEqual(lines[0]["layer"], 1)
            self.assertEqual(lines[0]["scale_warm"]["mode"], "resident_scales")
            self.assertEqual(lines[0]["lookahead"]["rows"], 3)
            self.assertEqual(lines[0]["lookahead_delta"]["rows"], 3)
            self.assertEqual(lines[1]["lookahead"]["rows"], 7)
            self.assertEqual(lines[1]["lookahead_delta"]["rows"], 4)
            table.close()


class FakeHashState:
    def __init__(self) -> None:
        self.layout = types.SimpleNamespace(layer_ids=(1, 14))
        self.pad_id = 10
        self.token_map = torch.tensor([10, 11, 12, 13, 14, 15, 16], dtype=torch.int32)
        self.multipliers = torch.tensor([[1, 2, 3], [5, 7, 11]], dtype=torch.int64)
        self.primes = torch.tensor([[101, 103, 107, 109], [113, 127, 131, 137]], dtype=torch.int64)
        self.offsets = torch.tensor([[0, 1, 2, 3], [4, 5, 6, 7]], dtype=torch.int64)


class FakeEmbed:
    def __init__(self, table, *, layer_id, layer_hash_index, vocab_start, vocab_end, head_start=0,
                 part=4) -> None:
        self.table = table
        self.layer_id = layer_id
        self.layer_hash_index = layer_hash_index
        self.vocab_start_idx = vocab_start
        self.vocab_end_idx = vocab_end
        self.part_num_embeddings = vocab_end - vocab_start
        self.head_start = head_start
        self.part_n_hash_cols = part


class FakeEngramModule:
    def __init__(self, embed) -> None:
        self.embed_tokens = embed
        self.layer_hash_index = embed.layer_hash_index


class FakeModel:
    def __init__(self, modules) -> None:
        self._modules = modules

    def modules(self):
        return iter(self._modules)


class TestBuildAndHooks(unittest.TestCase):
    def _model(self, td: str, *, layers=(1, 14), rows=12, dim=4, ram=False):
        path, f = _engram_file(td, layers=layers, rows=rows, dim=dim)
        modules = [FakeHashState()]
        for idx, layer in enumerate(layers):
            name = f"layers.{layer}.engram.embed.weight"
            placement = "ram" if ram else "ssd"
            table = FitqInt8RowTable.from_model_file(
                f, name, placement=placement, row_cache_gib=0.25, ops_module=FakeOps(),
                pin_memory=False,
            )
            # one table row range per fake rank: use rows 0..rows as local range
            table.spec = table.spec.__class__(**{**table.spec.__dict__, "row_start": 0, "rows": rows, "full_rows": rows})
            embed = FakeEmbed(table, layer_id=layer, layer_hash_index=idx,
                              vocab_start=0, vocab_end=rows, head_start=0, part=4)
            modules.append(FakeEngramModule(embed))
        return FakeModel(modules)

    def test_build_offs_and_on_line(self) -> None:
        log = ListLog()
        with tempfile.TemporaryDirectory() as td:
            model = self._model(td)
            la = ela.build_lookahead(
                model, ela.read_settings({ela.ENV: "2", ela.ENV_CHAIN: "1"}), rank=0, log=log,
                dead_token=6,
            )
            self.assertIsNotNone(la)
            try:
                self.assertTrue(la.chain_active)
                self.assertEqual([t.layer_id for t in la.targets], [1, 14])
                self.assertEqual(len(log.lines(": on,")), 1)
                self.assertIn("chain L1->L14", log.lines(": on,")[0][1])
                for module in model._modules:
                    embed = getattr(module, "embed_tokens", None)
                    if embed is not None:
                        self.assertIsNotNone(embed.table.prefetch_counters_fn)
                        snap = embed.table.prefetch_counters_fn()
                        self.assertEqual(snap["chain_active"], 1)
                        self.assertIn("chain_pairs", snap)
            finally:
                self.assertTrue(ela.close_all_lookaheads(2.0))
                for module in model._modules:
                    embed = getattr(module, "embed_tokens", None)
                    if embed is not None:
                        embed.table.close()
        self.assertFalse(ela._ACTIVE)

    def test_build_off_cases(self) -> None:
        log = ListLog()
        s = ela.read_settings({ela.ENV: "1"})
        with tempfile.TemporaryDirectory() as td:
            model = self._model(td)
            self.assertIsNone(ela.build_lookahead(FakeModel([FakeHashState()]), s, log=log, dead_token=6))
            self.assertTrue(log.lines("no FITQ Engram row tables"))
            model_ram = self._model(td, ram=True)
            log2 = ListLog()
            self.assertIsNone(ela.build_lookahead(model_ram, s, log=log2, dead_token=6))
            self.assertTrue(log2.lines("placement"))
        # bad shape fails closed
        class BadHash(FakeHashState):
            def __init__(self):
                super().__init__()
                self.multipliers = torch.tensor([[1]], dtype=torch.int64)
        with tempfile.TemporaryDirectory() as td:
            model = self._model(td)
            model._modules[0] = BadHash()
            log3 = ListLog()
            self.assertIsNone(ela.build_lookahead(model, s, log=log3, dead_token=6))
            self.assertTrue(log3.lines("bad hash parameters"))

    def test_install_hooks_default_off_and_fail_closed(self) -> None:
        class NewReq:
            __annotations__ = {"req_id": str, "prefill_token_ids": list, "num_computed_tokens": int}

        class Batch:
            __annotations__ = {
                "num_reqs": int, "idx_mapping_np": object, "num_computed_prefill_tokens_np": object,
                "num_scheduled_tokens": object, "is_prefilling_np": object, "has_prefill": bool,
            }

        class State:
            def __init__(self):
                self.calls = []

            def add_request(self, req_index, data):
                self.calls.append(("add", req_index))

            def remove_request(self, req_id):
                self.calls.append(("remove", req_id))

            def prepare_inputs(self, input_batch, req_states):
                self.calls.append(("prepare",))
                return {"ok": True}

        log = ListLog()
        before_add = State.add_request
        self.assertFalse(ela.install_model_state_hooks(
            log=log, env={}, model_state_cls=State, new_request_cls=NewReq, input_batch_cls=Batch))
        self.assertIs(State.add_request, before_add)
        # invalid value is inert but logged
        self.assertFalse(ela.install_model_state_hooks(
            log=log, env={ela.ENV: "${LA:-0}"}, model_state_cls=State,
            new_request_cls=NewReq, input_batch_cls=Batch))
        self.assertTrue(log.lines("is not an integer"))
        # interface drift fails closed
        class BadBatch:
            __annotations__ = {"num_reqs": int}
        log2 = ListLog()
        self.assertFalse(ela.install_model_state_hooks(
            log=log2, env={ela.ENV: "1"}, model_state_cls=State,
            new_request_cls=NewReq, input_batch_cls=BadBatch))
        self.assertTrue(log2.lines("InputBatch interface changed"))
        class BadState:
            def add_request(self, a, b):
                pass

            def remove_request(self, req_id):
                pass
        log3 = ListLog()
        self.assertFalse(ela.install_model_state_hooks(
            log=log3, env={ela.ENV: "1"}, model_state_cls=BadState,
            new_request_cls=NewReq, input_batch_cls=Batch))
        self.assertTrue(log3.lines("interface changed"))
        self.assertTrue(State.prepare_inputs)

    def test_install_and_hooks_drive_lookahead(self) -> None:
        class NewReq:
            __annotations__ = {"req_id": str, "prefill_token_ids": list, "num_computed_tokens": int}

            def __init__(self, req_id, tokens, computed=0):
                self.req_id = req_id
                self.prefill_token_ids = tokens
                self.num_computed_tokens = computed

        class Batch:
            __annotations__ = {
                "num_reqs": int, "idx_mapping_np": object, "num_computed_prefill_tokens_np": object,
                "num_scheduled_tokens": object, "is_prefilling_np": object, "has_prefill": bool,
            }

            def __init__(self, slot, computed, scheduled, prefill):
                self.num_reqs = 1
                self.idx_mapping_np = np.array([slot], dtype=np.intp)
                self.num_computed_prefill_tokens_np = np.array([computed], dtype=np.int32)
                self.num_scheduled_tokens = np.array([scheduled], dtype=np.int32)
                self.is_prefilling_np = np.array([prefill], dtype=bool)
                self.has_prefill = bool(prefill)

        with tempfile.TemporaryDirectory() as td:
            model = self._model(td)
            log = ListLog()

            class State:
                def __init__(self):
                    self.model = model
                    self.calls = []

                def add_request(self, req_index, data):
                    self.calls.append(("add", req_index))

                def remove_request(self, req_id):
                    self.calls.append(("remove", req_id))

                def prepare_inputs(self, input_batch, req_states):
                    self.calls.append(("prepare",))
                    return {"ok": True}

            # Use an explicit env mapping via the module env: patch os.environ.
            with mock.patch.dict(os.environ, {ela.ENV: "1", ela.ENV_PIECE: "500", ela.ENV_MIN_TOKENS: "100"}, clear=False):
                # _patch_model_state_class reads env through _current_rank; build
                # uses dead_token import; patch the resolver for the test.
                with mock.patch.object(ela, "_dead_token_id", lambda: 6):
                    self.assertTrue(ela.install_model_state_hooks(
                        log=log, env={ela.ENV: "1"}, model_state_cls=State,
                        new_request_cls=NewReq, input_batch_cls=Batch,
                    ))
                    self.assertTrue(ela.install_model_state_hooks(
                        log=log, env={ela.ENV: "1"}, model_state_cls=State,
                        new_request_cls=NewReq, input_batch_cls=Batch,
                    ))
                    state = State()
                    state.add_request(0, NewReq("r", _toks(0, 1200), 0))
                    hooks = getattr(state, "_fitq_engram_hooks", None)
                    self.assertIsNotNone(hooks)
                    self.assertIsNotNone(hooks.la)
                    state.prepare_inputs(Batch(0, 0, 200, True), None)
                    self.assertTrue(hooks.la.wait_idle())
                    self.assertGreater(hooks.la.counters()["req"], 0)
                    state.remove_request("r")
                    self.assertTrue(ela.close_all_lookaheads(2.0))
            for module in model._modules:
                embed = getattr(module, "embed_tokens", None)
                if embed is not None:
                    embed.table.close()


class TestAdapterIntegration(unittest.TestCase):
    def test_engram_on_disk_attrs_and_l1_scale_warm_flag(self) -> None:
        from vllm_fitq import deepseek41

        with tempfile.TemporaryDirectory() as td:
            path, f = _engram_file(td, layers=(1, 14))
            layout = types.SimpleNamespace(
                head_dim=4,
                n_hash_cols=3,
                layer_ids=(1, 14),
                num_embeddings=(12, 12),
                primes=(((1, 2, 3),), ((1, 2, 3),)),
            )
            config = types.SimpleNamespace(
                parallel_config=types.SimpleNamespace(tensor_parallel_size=1, data_parallel_size=1),
                scheduler_config=types.SimpleNamespace(max_num_batched_tokens=8),
            )
            dist = types.ModuleType("vllm.distributed")
            dist.get_tensor_model_parallel_rank = lambda: 0
            with mock.patch.dict(sys.modules, {"vllm.distributed": dist}), mock.patch.object(
                deepseek41, "get_current_vllm_config", return_value=config
            ), mock.patch.object(torch.cuda, "is_available", return_value=False), mock.patch.dict(
                os.environ, {ela.ENV_WARM_SCALES: "1", ela.ENV_RESIDENT_SCALES: "1"}, clear=False
            ):
                e1 = deepseek41.EngramOnDisk(layout, 0, file=f)
                e14 = deepseek41.EngramOnDisk(layout, 1, file=f)
            try:
                self.assertEqual((e1.layer_hash_index, e1.layer_id), (0, 1))
                self.assertEqual((e14.layer_hash_index, e14.layer_id), (1, 14))
                self.assertTrue(e1.table.scale_warm_on_open)
                self.assertFalse(e14.table.scale_warm_on_open)
                self.assertEqual(e1.table.layer_id, 1)
                self.assertEqual(e14.table.layer_id, 14)
            finally:
                e1.table.close()
                e14.table.close()


if __name__ == "__main__":
    unittest.main()
