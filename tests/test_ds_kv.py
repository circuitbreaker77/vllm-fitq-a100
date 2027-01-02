# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 vllm-fitq-a100 contributors
"""CPU tests for the SM80 DeepSeek-V4.1 KV shim and the plain BF16 fallback."""
from __future__ import annotations

import builtins
import math
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vllm_fitq.ds_kv import (  # noqa: E402
    _copy_plain_bf16_pipeline_rows,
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

    def test_non_contiguous_paged_cache_matches_contiguous(self) -> None:
        backing = torch.randn(2, 6, 512, dtype=torch.bfloat16)
        cache = backing[:, :4, :]
        self.assertFalse(cache.is_contiguous())
        self.assertEqual(cache.shape, (2, 4, 512))
        q = torch.randn(2, 2, 512, dtype=torch.bfloat16)
        sink = torch.tensor([0.3, -0.2], dtype=torch.float32)
        idx = torch.tensor([[0, 3, 4, 7, -1, 99], [1, 2, 5, 6, 0, 0]], dtype=torch.int32)
        lens = torch.tensor([4, 4], dtype=torch.int32)
        out_strided = torch.empty_like(q)
        out_dense = torch.empty_like(q)
        sparse_mla_plain_bf16(
            q, cache, idx, lens, None, None, None, sink, 0.125, None, None, out_strided,
        )
        sparse_mla_plain_bf16(
            q, cache.contiguous(), idx, lens, None, None, None, sink, 0.125, None, None, out_dense,
        )
        torch.testing.assert_close(out_strided, out_dense, atol=2e-2, rtol=2e-2)

    def test_masked_nan_or_inf_cache_rows_do_not_poison_output(self) -> None:
        cache = torch.randn(2, 4, 512, dtype=torch.bfloat16)
        cache[0, 2] = float("nan")
        cache[0, 3] = float("inf")
        idx = torch.tensor([[0, 2, 3], [1, -1, 99]], dtype=torch.int32)
        lens = torch.tensor([1, 1], dtype=torch.int32)
        q = torch.randn(2, 2, 512, dtype=torch.bfloat16)
        sink = torch.tensor([0.3, -0.2], dtype=torch.float32)
        out = torch.empty_like(q)
        sparse_mla_plain_bf16(q, cache, idx, lens, None, None, None, sink, 0.125, None, None, out)
        self.assertTrue(torch.isfinite(out).all())
        ref = _reference_plain(
            q, cache, idx, lens, None, None, None, sink, 0.125, None, None,
        )
        torch.testing.assert_close(out, ref, atol=2e-2, rtol=2e-2)

    def test_bf16_pipeline_copy_validates_row_stride(self) -> None:
        rows = torch.empty((1, 1024), dtype=torch.uint8)
        positions = torch.zeros(1, dtype=torch.int64)
        slots = torch.zeros(1, dtype=torch.int64)
        bad = torch.randn(2, 4, 1024, dtype=torch.bfloat16)[:, :, :512]
        with self.assertRaisesRegex(ValueError, "512-element rows"):
            _copy_plain_bf16_pipeline_rows(bad, rows, positions, slots, 1, scatter=False)
        with self.assertRaisesRegex(ValueError, "bfloat16 cache"):
            _copy_plain_bf16_pipeline_rows(bad.float(), rows, positions, slots, 1, scatter=False)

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

    def test_install_patches_bf16_pipeline_cache_rows(self) -> None:
        try:
            from vllm.models.deepseek_v41.common.ops import fused_compress_quant_cache as cache_ops
        except Exception as exc:  # pragma: no cover - optional dependency
            self.skipTest(f"DeepSeek-V4.1 pipeline ops not importable: {exc}")
        self.assertTrue(install_ds_kv_shim(force=True))
        self.assertTrue(getattr(cache_ops.copy_pipeline_cache_rows, "_fitq_bf16_compat", False))


    def test_ampere_import_failure_raises_clear_error(self) -> None:
        import vllm_fitq.ds_kv as ds_kv

        real_import = builtins.__import__

        def broken_import(name, globals=None, locals=None, fromlist=(), level=0):
            if name.startswith("vllm.models.deepseek_v41"):
                raise ModuleNotFoundError("simulated upstream module move: " + name)
            return real_import(name, globals, locals, fromlist, level)

        with mock.patch.object(torch.cuda, "is_available", return_value=True), \
             mock.patch.object(torch.cuda, "get_device_capability", return_value=(8, 0)), \
             mock.patch("builtins.__import__", side_effect=broken_import):
            with self.assertRaises(RuntimeError) as ctx:
                ds_kv.install_ds_kv_shim()
        message = str(ctx.exception)
        self.assertIn("cannot install on Ampere", message)
        self.assertIn("NVFP4", message)
        self.assertIn("refusing", message)

    def test_non_ampere_import_failure_keeps_false_baseline(self) -> None:
        import vllm_fitq.ds_kv as ds_kv

        real_import = builtins.__import__

        def broken_import(name, globals=None, locals=None, fromlist=(), level=0):
            if name.startswith("vllm.models.deepseek_v41"):
                raise ModuleNotFoundError("simulated upstream module move: " + name)
            return real_import(name, globals, locals, fromlist, level)

        with mock.patch.object(torch.cuda, "is_available", return_value=False), \
             mock.patch("builtins.__import__", side_effect=broken_import):
            self.assertFalse(ds_kv.install_ds_kv_shim())

    def test_ampere_interface_drift_raises_without_partial_patch(self) -> None:
        try:
            import vllm.models.deepseek_v41.attention as base
            from vllm.models.deepseek_v41.nvidia.specialized_decode.ampere import (
                attention as amp,
            )
        except Exception as exc:  # pragma: no cover - optional dependency
            self.skipTest(f"DeepSeek-V4.1 Ampere modules not importable: {exc}")
        import vllm_fitq.ds_kv as ds_kv

        had_marker = hasattr(amp, ds_kv._SHIM_MARK)
        old_marker = getattr(amp, ds_kv._SHIM_MARK, None)
        old_packed = amp.DeepseekV41AmpereAttention.packed_kv_cache_dtype
        old_use = base._use_v41_mxfp8_kv_record
        if had_marker:
            delattr(amp, ds_kv._SHIM_MARK)
        delattr(base, "_use_v41_mxfp8_kv_record")
        try:
            with mock.patch.object(ds_kv, "_ampere_device_active", return_value=True):
                with self.assertRaises(RuntimeError) as ctx:
                    ds_kv.install_ds_kv_shim()
            message = str(ctx.exception)
            self.assertIn("upstream vLLM interface changed", message)
            self.assertIn("_use_v41_mxfp8_kv_record", message)
            self.assertIn("refusing", message)
            self.assertFalse(hasattr(amp, ds_kv._SHIM_MARK))
            self.assertIs(
                amp.DeepseekV41AmpereAttention.packed_kv_cache_dtype, old_packed
            )
        finally:
            base._use_v41_mxfp8_kv_record = old_use
            if had_marker:
                setattr(amp, ds_kv._SHIM_MARK, old_marker)

    def test_interface_helper_reports_missing_and_noncallable_parts(self) -> None:
        import vllm_fitq.ds_kv as ds_kv

        class Backend:
            supported_kv_cache_dtypes = ["auto"]

        class Attention:
            packed_kv_cache_dtype = property(lambda self: "nvfp4_ds_mla")

        class Compressor:
            def insert_cache(self):
                pass

        class Indexer:
            def __init__(self):
                pass

        class CompressorBase:
            def insert_cache(self):
                pass

        base = SimpleNamespace(
            _use_v41_mxfp8_kv_record=lambda: True,
            _resolve_dsv4_kv_cache_dtype=lambda *args: None,
        )
        amp = SimpleNamespace(
            AmpereSparseMLABackend=Backend,
            DeepseekV41AmpereAttention=Attention,
            sparse_mla=lambda *args: None,
            AmpereCompressor=Compressor,
        )
        indexer = SimpleNamespace(AmpereSparseAttnIndexer=Indexer)
        pipeline = SimpleNamespace(
            copy_pipeline_cache_rows=lambda *args: None,
            _copy_pipeline_cache_rows=object(),
        )
        stock = SimpleNamespace(has_deep_gemm=lambda: True)
        kwargs = dict(
            base_attention=base,
            ampere_attn=amp,
            ampere_indexer=indexer,
            pipeline_cache_ops=pipeline,
            stock_indexer=stock,
            compressor_cls=CompressorBase,
            get_forward_context=lambda: None,
            rope_table_f32=lambda value: value,
        )
        self.assertEqual(ds_kv._ds_kv_interface_problems(**kwargs), [])
        delattr(base, "_resolve_dsv4_kv_cache_dtype")
        amp.sparse_mla = None
        issues = ds_kv._ds_kv_interface_problems(**kwargs)
        self.assertTrue(any("_resolve_dsv4_kv_cache_dtype missing" in i for i in issues))
        self.assertTrue(any("sparse_mla is not callable" in i for i in issues))

    def test_state_helper_detects_ineffective_patches(self) -> None:
        import vllm_fitq.ds_kv as ds_kv

        class Backend:
            supported_kv_cache_dtypes = ["auto", "fp8", "fp8_ds_mla", "bfloat16"]

        def use():
            return False

        def resolve(*args):
            return None

        def use_layout(self):
            return True

        def sparse(*args):
            return None

        def insert(*args):
            return None

        def indexer_init(*args):
            return None

        def copy_rows(*args):
            return None

        copy_rows._fitq_bf16_compat = True

        class Attention:
            packed_kv_cache_dtype = property(lambda self: "fp8_ds_mla")
            _uses_fp8_ds_mla_layout = use_layout

        class Compressor:
            insert_cache = insert

        class Indexer:
            __init__ = indexer_init

        base = SimpleNamespace(
            _use_v41_mxfp8_kv_record=use,
            _resolve_dsv4_kv_cache_dtype=resolve,
        )
        amp = SimpleNamespace(
            AmpereSparseMLABackend=Backend,
            DeepseekV41AmpereAttention=Attention,
            sparse_mla=sparse,
            AmpereCompressor=Compressor,
        )
        indexer = SimpleNamespace(AmpereSparseAttnIndexer=Indexer)
        pipeline = SimpleNamespace(copy_pipeline_cache_rows=copy_rows)
        kwargs = dict(
            base_attention=base,
            ampere_attn=amp,
            ampere_indexer=indexer,
            pipeline_cache_ops=pipeline,
            v41_mxfp8_off=use,
            resolve_dsv4_kv_cache_dtype=resolve,
            uses_fp8_ds_mla_layout=use_layout,
            sparse_mla_compat=sparse,
            insert_cache=insert,
            ampere_indexer_init=indexer_init,
            copy_pipeline_cache_rows=copy_rows,
        )
        self.assertEqual(ds_kv._ds_kv_shim_state_problems(**kwargs), [])
        amp.DeepseekV41AmpereAttention.packed_kv_cache_dtype = property(
            lambda self: "nvfp4_ds_mla"
        )
        amp.AmpereCompressor.insert_cache = sparse
        issues = ds_kv._ds_kv_shim_state_problems(**kwargs)
        self.assertTrue(any("packed_kv_cache_dtype" in i for i in issues))
        self.assertTrue(any("insert_cache was not replaced" in i for i in issues))

    def test_ampere_indexer_init_bypasses_deep_gemm_guard(self) -> None:
        try:
            from vllm.model_executor.layers import sparse_attn_indexer as stock_indexer
            from vllm.models.deepseek_v41.nvidia.specialized_decode.ampere import indexer as amp_indexer
        except Exception as exc:  # pragma: no cover - optional dependency
            self.skipTest(f"DeepSeek-V4.1 Ampere modules not importable: {exc}")
        self.assertTrue(install_ds_kv_shim(force=True))
        original = lambda: False
        for should_raise in (False, True):
            with self.subTest(raises=should_raise):
                seen = []

                def fake_base_init(self, *args, **kwargs):
                    if isinstance(self, torch.nn.Module):
                        torch.nn.Module.__init__(self)
                    seen.append(stock_indexer.has_deep_gemm())
                    self.dcp_world_size = 1
                    self.use_pcp = False
                    self.skip_k_cache_insert = True
                    if should_raise:
                        raise RuntimeError("stock init failed")

                with mock.patch.object(stock_indexer, "has_deep_gemm", original), \
                     mock.patch.object(stock_indexer.SparseAttnIndexer, "__init__", fake_base_init):
                    if should_raise:
                        with self.assertRaisesRegex(RuntimeError, "stock init failed"):
                            amp_indexer.AmpereSparseAttnIndexer.__init__(
                                object.__new__(amp_indexer.AmpereSparseAttnIndexer)
                            )
                    else:
                        amp_indexer.AmpereSparseAttnIndexer.__init__(
                            object.__new__(amp_indexer.AmpereSparseAttnIndexer)
                        )
                    self.assertEqual(seen, [True])
                    self.assertIs(stock_indexer.has_deep_gemm, original)


if __name__ == "__main__":
    unittest.main()
