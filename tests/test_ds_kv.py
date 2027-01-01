# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 vllm-fitq-a100 contributors
"""CPU tests for the SM80 DeepSeek-V4.1 KV shim and the plain BF16 fallback."""
from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vllm_fitq.ds_kv import (  # noqa: E402
    _is_plain_bf16_cache_dtype,
    dsv4_kv_layout,
    install_ds_kv_shim,
    sparse_mla_plain_bf16,
)


def _reference_plain(q, swa_cache, swa_indices, swa_lens, cmp_cache, cmp_indices, cmp_lens,
                     sink, scale, positions, cos_sin):
    out = torch.zeros_like(q)
    for t in range(q.shape[0]):
        keys = []
        for j in range(swa_indices.shape[1]):
            if j < int(swa_lens[t]) and int(swa_indices[t, j]) >= 0:
                slot = int(swa_indices[t, j])
                keys.append(swa_cache.view(-1, 512)[slot])
        if cmp_cache is not None:
            for j in range(cmp_indices.shape[1]):
                if j < int(cmp_lens[t]) and int(cmp_indices[t, j]) >= 0:
                    slot = int(cmp_indices[t, j])
                    keys.append(cmp_cache.view(-1, 512)[slot])
        for h in range(q.shape[1]):
            logits = [torch.dot(q[t, h].float(), k.float()) * scale for k in keys]
            logits.append(sink[h].float())
            probs = torch.softmax(torch.stack(logits), dim=0)
            val = torch.zeros(512, dtype=torch.float32)
            for j, k in enumerate(keys):
                val += probs[j] * k.float()
            val = val.to(torch.bfloat16)
            if positions is not None and cos_sin is not None:
                pos = int(positions[t])
                cs = cos_sin[pos]
                for p in range(32):
                    even = val[448 + 2 * p].float()
                    odd = val[449 + 2 * p].float()
                    c, s = cs[p].float(), cs[32 + p].float()
                    val[448 + 2 * p] = (even * c + odd * s).to(torch.bfloat16)
                    val[449 + 2 * p] = (odd * c - even * s).to(torch.bfloat16)
            out[t, h] = val
    return out


class TestPlainSparseMLA(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(0)
        self.swa = torch.randn(2, 4, 512, dtype=torch.bfloat16)
        self.cmp = torch.randn(1, 2, 512, dtype=torch.bfloat16)
        self.q = torch.randn(2, 2, 512, dtype=torch.bfloat16)
        self.sink = torch.tensor([0.3, -0.2], dtype=torch.float32)
        self.cos_sin = torch.randn(8, 64, dtype=torch.float32)
        self.swa_idx = torch.tensor([[0, 3, 999, -1], [5, 0, 0, 0]], dtype=torch.int32)
        self.swa_lens = torch.tensor([2, 1], dtype=torch.int32)
        self.cmp_idx = torch.tensor([[1, 77], [0, 0]], dtype=torch.int32)
        self.cmp_lens = torch.tensor([1, 0], dtype=torch.int32)
        self.pos = torch.tensor([1, 4], dtype=torch.int64)

    def test_both_caches_match_reference(self) -> None:
        out = torch.empty_like(self.q)
        sparse_mla_plain_bf16(
            self.q, self.swa, self.swa_idx, self.swa_lens,
            self.cmp, self.cmp_idx, self.cmp_lens, self.sink, 0.125,
            self.pos, self.cos_sin, out,
        )
        ref = _reference_plain(
            self.q, self.swa, self.swa_idx, self.swa_lens,
            self.cmp, self.cmp_idx, self.cmp_lens, self.sink, 0.125,
            self.pos, self.cos_sin,
        )
        torch.testing.assert_close(out, ref, atol=2e-2, rtol=2e-2)

    def test_swa_only_and_empty_keys(self) -> None:
        out = torch.empty_like(self.q)
        sparse_mla_plain_bf16(
            self.q, self.swa, self.swa_idx, self.swa_lens,
            None, None, None, self.sink, 0.125, None, None, out,
        )
        ref = _reference_plain(
            self.q, self.swa, self.swa_idx, self.swa_lens,
            None, None, None, self.sink, 0.125, None, None,
        )
        torch.testing.assert_close(out, ref, atol=2e-2, rtol=2e-2)

        empty_lens = torch.zeros_like(self.swa_lens)
        out2 = torch.full_like(self.q, 5.0)
        sparse_mla_plain_bf16(
            self.q, self.swa, self.swa_idx, empty_lens,
            None, None, None, self.sink, 0.125, self.pos, self.cos_sin, out2,
        )
        self.assertLess(out2.abs().max().item(), 1e-3)

    def test_zero_tokens_and_cache_validation(self) -> None:
        q = torch.empty((0, 2, 512), dtype=torch.bfloat16)
        sparse_mla_plain_bf16(
            q, self.swa, self.swa_idx[:0], self.swa_lens[:0],
            None, None, None, self.sink, 0.125, None, None,
            torch.empty_like(q),
        )
        with self.assertRaises(ValueError):
            sparse_mla_plain_bf16(
                self.q, self.swa.float(), self.swa_idx, self.swa_lens,
                None, None, None, self.sink, 0.125, None, None, torch.empty_like(self.q),
            )

    def test_cache_dtype_selection(self) -> None:
        self.assertTrue(_is_plain_bf16_cache_dtype("bfloat16"))
        self.assertFalse(_is_plain_bf16_cache_dtype("fp8_ds_mla"))
        self.assertFalse(_is_plain_bf16_cache_dtype("auto"))
        self.assertEqual(dsv4_kv_layout("auto"), "fp8_v4")
        self.assertEqual(dsv4_kv_layout("fp8"), "fp8_v4")
        self.assertEqual(dsv4_kv_layout("fp8_ds_mla"), "fp8_v4")
        self.assertEqual(dsv4_kv_layout("bfloat16"), "plain_bf16")
        with self.assertRaisesRegex(ValueError, "FP4 KV"):
            dsv4_kv_layout("nvfp4_ds_mla")


class TestKVShimInstall(unittest.TestCase):
    def test_install_idempotent(self) -> None:
        # On CPU the platform guard declines; forced install exercises the patch
        # code when the vLLM DeepSeek-V4.1 Ampere modules are importable.
        try:
            import vllm.models.deepseek_v41.nvidia.specialized_decode.ampere.attention as amp
        except Exception as exc:  # pragma: no cover - optional dependency
            self.skipTest(f"DeepSeek-V4.1 Ampere modules not importable: {exc}")
        self.assertTrue(install_ds_kv_shim(force=True))
        self.assertTrue(install_ds_kv_shim(force=True))
        self.assertIn("fp8_ds_mla", amp.AmpereSparseMLABackend.supported_kv_cache_dtypes)
        self.assertNotIn("nvfp4_ds_mla", amp.AmpereSparseMLABackend.supported_kv_cache_dtypes)
        self.assertIn("bfloat16", amp.AmpereSparseMLABackend.supported_kv_cache_dtypes)
        self.assertEqual(amp.DeepseekV41AmpereAttention.packed_kv_cache_dtype.fget(None), "fp8_ds_mla")
        import vllm.models.deepseek_v41.attention as base
        with self.assertRaisesRegex(ValueError, "FP4 KV"):
            base._resolve_dsv4_kv_cache_dtype(True, "nvfp4_ds_mla", None)
        self.assertEqual(
            base._resolve_dsv4_kv_cache_dtype(True, "auto", None),
            ("fp8_ds_mla", torch.uint8),
        )
        self.assertEqual(
            base._resolve_dsv4_kv_cache_dtype(False, "bfloat16", None),
            ("bfloat16", torch.bfloat16),
        )


if __name__ == "__main__":
    unittest.main()
