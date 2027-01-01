# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 vllm-fitq-a100 contributors
"""CPU tests for the default-off DS indexer and V4 unpack production gates."""
from __future__ import annotations

import math
import os
import random
import sys
import types
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest import mock

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

from vllm_fitq import ds_indexer as idx  # noqa: E402
from vllm_fitq import ds_v4_unpack as v4  # noqa: E402


class _FakeKernel:
    """Kernel object recording launch args/kwargs without touching Triton."""

    def __init__(self, calls):
        self.calls = calls

    def __getitem__(self, grid):
        def launch(*args, **kwargs):
            self.calls.append({"grid": grid, "args": args, "kwargs": kwargs})

        return launch


class TestDsV4UnpackProduction(unittest.TestCase):
    def test_placement_and_single_fma_exact_scale_0_134(self) -> None:
        for code in range(256):
            self.assertEqual(v4.placed_old(code), v4.placed_new(code))
        for sc in range(135):
            comb = v4.combined_scale_bf16x2(sc)
            # Combined scale is a finite BF16x2 (except zero scale word 0).
            if sc > 0:
                self.assertNotEqual(comb >> 16, 0)
            self.assertLess(comb >> 16, 0x7F80)
            for code in range(256):
                old = v4.unpack_pair_old(code | (code << 8), 0, sc)
                new = v4.unpack_pair_new(code | (code << 8), 0, sc)
                self.assertEqual(old, new, (sc, code))
                half = old & 0xFFFF
                want = v4.f32_to_bf16_bits(
                    v4.e4m3_value(code) * math.ldexp(1.0, sc - 127)
                ) if sc else (0x8000 if code & 0x80 else 0)
                self.assertEqual(half, want, (sc, code))

    def test_fallback_bit_exact_scale_135_255(self) -> None:
        # Combined scale overflows at 135; the tagged fallback keeps exactness.
        self.assertGreaterEqual(v4.combined_scale_bf16x2(135) >> 16, 0x7F80)
        for sc in range(135, 256):
            word = v4.new_scale_word(sc)
            self.assertEqual(word >> 16, 1)
            self.assertEqual(word & 0xFF, sc)
            for code in range(256):
                pair = code | (((code * 37) & 0xFF) << 8)
                self.assertEqual(
                    v4.unpack_pair_old(pair, 0, sc),
                    v4.unpack_pair_new(pair, 0, sc),
                    (sc, code),
                )

    def test_install_default_off_and_patch_rollback(self) -> None:
        class FakeSparseMLA:
            def __init__(self):
                self.ue8m0_bf16x2 = lambda code: ("orig_scale", code)
                self.e4m3x2_bf16 = lambda word, pair, scale: ("orig_unpack", word, pair, scale)
                self.cache_clears = 0

                def clear():
                    self.cache_clears += 1

                self._kernel = types.SimpleNamespace(cache_clear=clear)

        clean = {
            k: v
            for k, v in os.environ.items()
            if not k.startswith("VLLM_FITQ_DS_V4")
        }
        mod = FakeSparseMLA()
        orig_scale, orig_unpack = mod.ue8m0_bf16x2, mod.e4m3x2_bf16
        with mock.patch.dict(os.environ, clean, clear=True):
            self.assertFalse(v4.install_ds_v4_unpack(module=mod))
            self.assertIs(mod.ue8m0_bf16x2, orig_scale)
            self.assertIs(mod.e4m3x2_bf16, orig_unpack)
        with mock.patch.dict(os.environ, {**clean, "VLLM_FITQ_DS_V4_UNPACK": "1"}, clear=True), \
                mock.patch.dict(sys.modules, {
                    "vllm.models.deepseek_v41": types.ModuleType("deepseek_v41"),
                    "vllm.models.deepseek_v41.nvidia": types.ModuleType("nvidia"),
                    "vllm.models.deepseek_v41.nvidia.specialized_decode": types.ModuleType("specialized_decode"),
                    "vllm.models.deepseek_v41.nvidia.specialized_decode.ampere": types.ModuleType("ampere"),
                }):
            # Without the upstream codecs module the gate fails loud instead of
            # silently leaving upstream unchanged (deterministic on stub and
            # real vLLM installs).
            with self.assertRaisesRegex(RuntimeError, "codecs"):
                v4.install_ds_v4_unpack(module=mod)
        scale_fn = lambda code: code
        unpack_fn = lambda word, pair, scale: word
        with mock.patch.dict(os.environ, {**clean, "VLLM_FITQ_DS_V4_UNPACK": "1"}, clear=True):
            self.assertTrue(
                v4.install_ds_v4_unpack(module=mod, functions=(scale_fn, unpack_fn))
            )
            self.assertIs(mod.ue8m0_bf16x2, scale_fn)
            self.assertIs(mod.e4m3x2_bf16, unpack_fn)
            self.assertTrue(getattr(mod, v4._MARK, False))
            self.assertGreaterEqual(mod.cache_clears, 1)
            self.assertTrue(
                v4.install_ds_v4_unpack(module=mod, functions=(scale_fn, unpack_fn))
            )
        # Interface drift fails loud and leaves the module untouched.
        bad = types.SimpleNamespace(ue8m0_bf16x2=lambda c: c)
        with self.assertRaisesRegex(RuntimeError, "e4m3x2_bf16"):
            v4._install_on_module(bad, scale_fn, unpack_fn)
        self.assertFalse(hasattr(bad, v4._MARK))


class TestDsIndexerProduction(unittest.TestCase):
    def _clean_env(self):
        return {
            k: v
            for k, v in os.environ.items()
            if not k.startswith("VLLM_FITQ_DS_INDEXER")
        }

    def _prefill_tensors(self, rows=16, heads=16, n_keys=32):
        q = torch.zeros((rows, heads, idx.BLOCK_BYTES), dtype=torch.uint8)
        q_scales = torch.full((rows, heads, idx.SCALE_BYTES), 127, dtype=torch.uint8)
        k = torch.zeros((n_keys, idx.BLOCK_BYTES), dtype=torch.uint8)
        k_scales = torch.full((n_keys, idx.SCALE_BYTES), 127, dtype=torch.uint8)
        weights = torch.zeros((rows, heads), dtype=torch.float32)
        row_starts = torch.zeros(rows, dtype=torch.int32)
        row_ends = torch.full((rows,), n_keys, dtype=torch.int32)
        return q, q_scales, k, k_scales, weights, row_starts, row_ends

    def _decode_tensors(self, rows=6, heads=16, blocks=4, block_size=8):
        q = torch.zeros((rows, heads, idx.BLOCK_BYTES), dtype=torch.uint8)
        q_scales = torch.full((rows, heads, idx.SCALE_BYTES), 127, dtype=torch.uint8)
        cache = torch.zeros((blocks, block_size, idx.KEY_BYTES), dtype=torch.uint8)
        weights = torch.zeros((rows, heads), dtype=torch.float32)
        lens = torch.full((rows,), block_size * 2, dtype=torch.int32)
        block_table = torch.zeros((2, blocks), dtype=torch.int32)
        return q, q_scales, cache, weights, lens, block_table

    def test_install_gate_dispatch_and_fallback(self) -> None:
        calls = []

        def orig_logits(*args, **kwargs):
            calls.append(("orig_logits", args))
            return "orig_logits"

        def orig_paged(*args, **kwargs):
            calls.append(("orig_paged", args, kwargs))
            return "orig_paged"

        mod = types.SimpleNamespace(
            mqa_logits=orig_logits, paged_mqa_logits=orig_paged
        )
        with mock.patch.dict(os.environ, self._clean_env(), clear=True):
            self.assertFalse(idx.install_ds_indexer_shim(module=mod))
            self.assertIs(mod.mqa_logits, orig_logits)
        with mock.patch.dict(
            os.environ, {**self._clean_env(), "VLLM_FITQ_DS_INDEXER_KREUSE": "1"}, clear=True
        ):
            self.assertTrue(idx.install_ds_indexer_shim(module=mod))
            self.assertTrue(idx.install_ds_indexer_shim(module=mod))
            self.assertTrue(getattr(mod, idx._MARK, False))

            prefill = self._prefill_tensors()
            rec = []
            with mock.patch.object(
                idx, "_run_prefill", side_effect=lambda *a, **k: rec.append(("prefill", a, k)) or "prefill_out"
            ):
                self.assertEqual(mod.mqa_logits(*prefill, 32), "prefill_out")
            self.assertEqual(rec[0][0], "prefill")
            self.assertNotIn("orig_logits", [c[0] for c in calls])

            # Unsupported head count falls back to the original unchanged.
            bad_prefill = self._prefill_tensors(heads=8)
            self.assertEqual(mod.mqa_logits(*bad_prefill, 32), "orig_logits")
            self.assertEqual(calls[-1][0], "orig_logits")
            # FP8 compact queries (q_scales None) fall back.
            fp8_prefill = list(prefill)
            fp8_prefill[1] = None
            self.assertEqual(mod.mqa_logits(*fp8_prefill, 32), "orig_logits")

            decode = self._decode_tensors()
            rec = []
            with mock.patch.object(
                idx, "_run_paged", side_effect=lambda *a, **k: rec.append(("paged", a, k)) or "paged_out"
            ):
                self.assertEqual(mod.paged_mqa_logits(*decode, 1, 64), "paged_out")
            self.assertEqual(rec[0][0], "paged")
            # Decode group != 1 is intentionally left to upstream.
            self.assertEqual(
                mod.paged_mqa_logits(*decode, 1, 64, group=2), "orig_paged"
            )
            self.assertEqual(calls[-1][0], "orig_paged")
            # Unsupported head count falls back.
            bad_decode = self._decode_tensors(heads=8)
            self.assertEqual(
                mod.paged_mqa_logits(*bad_decode, 1, 64), "orig_paged"
            )

    def test_prefill_config_is_g8_dynamic_and_mixed_starts_dispatch(self) -> None:
        self.assertEqual(idx.PREFILL_GROUP_ROWS, 8)
        self.assertEqual(idx.DECODE_GROUP_ROWS, 1)
        self.assertEqual(idx.STAGES, 2)
        for heads in (16, 32):
            calls = []
            prefill = self._prefill_tensors(rows=16, heads=heads)
            with mock.patch.object(
                idx, "_mxfp4_indexer_prefill_kernel", _FakeKernel(calls)
            ):
                out = idx._run_prefill(*prefill, 32)
            self.assertEqual(tuple(out.shape), (16, 32))
            kw = calls[-1]["kwargs"]
            self.assertEqual(kw["GROUP_ROWS"], 8)
            self.assertEqual(kw["N_COLS"], 8 * heads)
            self.assertEqual(kw["TILES_PER_CTA"], 8)
            self.assertEqual(kw["STAGES"], 2)
            self.assertEqual(kw["HEAD_PAD"], max(16, heads))
            self.assertEqual(kw["NUM_HEADS"], heads)
            # Mixed row_starts still dispatch to the kernel (in-kernel fallback).
            prefill_mixed = list(prefill)
            prefill_mixed[5] = torch.tensor(
                [0] * 8 + [10] * 8, dtype=torch.int32
            )
            self.assertTrue(idx._can_prefill(*prefill_mixed, 32))

    def test_decode_config_is_g1_dynamic(self) -> None:
        for heads in (16, 32, 64):
            calls = []
            decode = self._decode_tensors(rows=6, heads=heads)
            with mock.patch.object(
                idx, "_mxfp4_indexer_paged_kernel", _FakeKernel(calls)
            ):
                out = idx._run_paged(*decode, 1, 64, splits=1)
            self.assertEqual(tuple(out.shape), (6, 64))
            kw = calls[-1]["kwargs"]
            self.assertEqual(kw["N_COLS"], heads)
            self.assertEqual(kw["STAGES"], 2)
            self.assertEqual(kw["NUM_HEADS"], heads)
            self.assertEqual(calls[-1]["grid"], (1, 6))

    def test_mxfp4_decode_reference_values(self) -> None:
        # Nibbles 0..7 with scale 127 (2^0): 0, 0.5, 1, 1.5, 2, 3, 4, 6.
        values = torch.tensor([[0x10, 0x32, 0x54, 0x76] * 16], dtype=torch.uint8)
        scales = torch.full((1, 4), 127, dtype=torch.uint8)
        decoded = idx.decode_mxfp4_rows(values, scales).float()
        expected = torch.tensor(
            [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0] * 16, dtype=torch.float32
        )
        self.assertTrue(torch.equal(decoded[0], expected))
        # Sign bit: code 8 is -0, code 9 is -0.5, code 15 is -6.
        signed = torch.tensor([[0x88, 0x90, 0x00, 0x00] * 16], dtype=torch.uint8)
        dec_signed = idx.decode_mxfp4_rows(signed, scales).float()
        self.assertEqual(float(dec_signed[0, 0]), 0.0)
        self.assertEqual(math.copysign(1.0, float(dec_signed[0, 0])), -1.0)
        self.assertEqual(math.copysign(1.0, float(dec_signed[0, 1])), -1.0)
        self.assertEqual(float(dec_signed[0, 2]), 0.0)
        self.assertEqual(float(dec_signed[0, 3]), -0.5)
        zero_scaled = idx.decode_mxfp4_rows(values, torch.zeros((1, 4), dtype=torch.uint8))
        self.assertTrue(torch.all(zero_scaled == 0))

    def test_indexer_reference_parity_gate(self) -> None:
        generator = torch.Generator().manual_seed(41)
        rows, heads, n_keys, max_len = 16, 8, 48, 48
        q = torch.randint(0, 256, (rows, heads, 64), generator=generator, dtype=torch.uint8)
        q_scales = torch.randint(122, 131, (rows, heads, 4), generator=generator, dtype=torch.uint8)
        k = torch.randint(0, 256, (n_keys, 64), generator=generator, dtype=torch.uint8)
        k_scales = torch.randint(122, 131, (n_keys, 4), generator=generator, dtype=torch.uint8)
        weights = torch.randn(rows, heads, generator=generator, dtype=torch.float32)
        # Mixed row_starts across an 8-row group boundary.
        row_starts = torch.tensor([0] * 8 + [8] * 8, dtype=torch.int32)
        row_ends = torch.tensor(
            [10 + i for i in range(8)] + [20 + i for i in range(8)], dtype=torch.int32
        )
        ref = idx.mqa_logits_reference(
            q, q_scales, k, k_scales, weights, row_starts, row_ends, max_len
        )
        lens = row_ends - row_starts
        self.assertTrue(idx.logits_parity_gate(ref, ref, lens, topk=8)["pass"])
        # FP32-order-only perturbation (<= tolerance) keeps overlap 1.0.
        got = ref.clone()
        mask = torch.arange(max_len)[None, :] < lens[:, None]
        noise = (torch.rand(ref.shape, generator=generator) - 0.5) * 1e-4
        got = torch.where(mask, ref + noise, ref)
        gate = idx.logits_parity_gate(ref, got, lens, topk=8, max_abs_tol=2e-3)
        self.assertTrue(gate["pass"], gate)
        self.assertLessEqual(gate["max_abs"], 2e-3)
        self.assertEqual(gate["topk_overlap"]["min"], 1.0)
        # Exceeding the FP32-order tolerance fails.
        bad = ref.clone()
        bad[0, 0] = bad[0, 0] + 5e-3
        self.assertFalse(
            idx.logits_parity_gate(ref, bad, lens, topk=8, max_abs_tol=2e-3)["pass"]
        )
        # A changed top-k set fails the overlap gate.
        swapped = ref.clone()
        n0 = int(lens[0])
        top = int(torch.argmax(swapped[0, :n0]))
        other = (top + 1) % n0
        swapped[0, top], swapped[0, other] = swapped[0, other], swapped[0, top]
        overlap_gate = idx.logits_parity_gate(
            ref, swapped, lens, topk=1, max_abs_tol=1.0, min_topk_overlap=1.0
        )
        self.assertFalse(overlap_gate["pass"])

    def test_paged_reference_and_gate(self) -> None:
        generator = torch.Generator().manual_seed(43)
        rows, heads, blocks, block_size, max_len = 6, 8, 4, 8, 16
        q = torch.randint(0, 256, (rows, heads, 64), generator=generator, dtype=torch.uint8)
        q_scales = torch.randint(122, 131, (rows, heads, 4), generator=generator, dtype=torch.uint8)
        cache = torch.randint(0, 256, (blocks, block_size, idx.KEY_BYTES), generator=generator, dtype=torch.uint8)
        # Realistic UE8M0 scale bytes per key (64 value bytes + 4 scale bytes).
        flat = cache.reshape(-1)
        for blk in range(blocks):
            page = flat[blk * block_size * idx.KEY_BYTES : (blk + 1) * block_size * idx.KEY_BYTES]
            page = page.reshape(block_size, idx.KEY_BYTES)
            page[:, 64:68] = torch.randint(122, 131, (block_size, 4), generator=generator, dtype=torch.uint8)
        weights = torch.randn(rows, heads, generator=generator, dtype=torch.float32)
        lens = torch.tensor([16, 12, 9, 1, 0, 16], dtype=torch.int32)
        block_table = torch.tensor([[0, 1, 2, 3], [1, 2, 3, 0]], dtype=torch.int32)
        ref = idx.paged_mqa_logits_reference(
            q, q_scales, cache, weights, lens, block_table, 3, max_len
        )
        gate = idx.logits_parity_gate(ref, ref, lens, topk=4)
        self.assertTrue(gate["pass"], gate)


if __name__ == "__main__":
    unittest.main()
