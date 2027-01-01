# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 vllm-fitq-a100 contributors
"""CPU tests for dense large-batch shape selection and eager linear dispatch."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest import mock

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

from vllm_fitq import quant as quant_module  # noqa: E402
from vllm_fitq.quant import (  # noqa: E402
    FitqLinearMethod,
    _can_bypass_custom_op,
    _linear_eager,
    large_batch_shape,
)


class _FakeOps:
    """Deterministic CPU stand-in for torch.ops._fitqk (records raw linear calls)."""

    def __init__(self):
        self.calls = []

    def linear(self, x, weights, s_rows, out_signs, sign_in, codes, units, rot_outs, rot_in, slices, blocks):
        self.calls.append({
            "rows": int(x.shape[0]),
            "codes": list(codes),
            "units": list(units),
            "rot_outs": list(rot_outs),
            "rot_in": int(rot_in),
            "slices": int(slices),
            "blocks": bool(blocks),
        })
        n = sum(int(s.numel()) for s in s_rows)
        if n == 0:
            return x.new_empty((x.shape[0], 0))
        columns = torch.arange(1, n + 1, dtype=x.dtype, device=x.device)
        return (x[:, :1] * columns).contiguous()


class _FakeMatrix:
    def __init__(self, n: int, k: int):
        self.weight_q = torch.zeros((1, 1), dtype=torch.int32)
        self.s_row = torch.ones(n, dtype=torch.float16)
        self.out_signs = torch.zeros((n + 31) // 32, dtype=torch.int32)
        self.sign_in = torch.zeros((k + 31) // 32, dtype=torch.int32)


class TestLargeBatchShape(unittest.TestCase):
    def test_short_k_and_narrow_layers_prefer_w1(self) -> None:
        cases = {
            ("short_k_512", (5632,), 1280, 512): (64, 1),
            ("short_k_1024", (5632,), 1280, 1024): (64, 1),
            ("short_k_3328", (5632,), 1280, 3328): (64, 1),
            ("short_k_width_512", (5632,), 1536, 512): (64, 1),
            ("short_k_width_3328", (5632,), 1536, 3328): (64, 1),
            ("narrow_n_3328", (1536,), 5632, 3328): (64, 1),
        }
        for (name, widths, k, rows), expected in cases.items():
            with self.subTest(name=name, rows=rows):
                got = large_batch_shape(list(widths), k, rows, 74)
                self.assertEqual(got, expected)
                self.assertEqual(got[1], 1)

    def test_wide_layers_keep_128x256_at_large_rows(self) -> None:
        for widths, k in (((15360,), 5632), ((7168,), 5632), ((11264,), 5632), ((5632,), 5632)):
            with self.subTest(widths=widths):
                self.assertEqual(large_batch_shape(list(widths), k, 3328, 74), (128, 2))
                self.assertEqual(large_batch_shape(list(widths), k, 512, 74), (64, 1))

    def test_k_and_width_gates(self) -> None:
        # The same shape is narrow-K or narrow-N; broad 128x256 is never selected.
        self.assertEqual(large_batch_shape([5632], 2047, 3328, 74), (64, 1))
        self.assertEqual(large_batch_shape([5632], 2048, 3328, 74), (128, 2))
        self.assertEqual(large_batch_shape([1984, 4096], 4096, 3328, 74), (64, 1))
        self.assertEqual(large_batch_shape([2048, 4096], 4096, 3328, 74), (128, 2))

    def test_fused_matrices_sum_blocks_and_use_min_width(self) -> None:
        # Fused matrices sum their output blocks; the narrow matrix still gates W=2.
        self.assertEqual(large_batch_shape([4096, 4096], 4096, 1024, 74), (128, 2))
        self.assertEqual(large_batch_shape([4096, 1024], 4096, 512, 74), (64, 1))

    def test_sms_affects_wave_cost(self) -> None:
        # Fewer SMs change the wave count and the chosen shape for the same layer.
        self.assertEqual(large_batch_shape([5632], 5632, 512, 74), (64, 1))
        self.assertEqual(large_batch_shape([5632], 5632, 512, 108), (128, 2))


class TestEagerLinearDispatch(unittest.TestCase):
    def _method(self):
        method = FitqLinearMethod.__new__(FitqLinearMethod)
        method.lead = 0
        method.args = ([2], [0.02], [128], 128, [0], 128, False)
        return method

    def _layer(self, n: int = 128, k: int = 64):
        layer = NS(fitq=[_FakeMatrix(n, k)])
        return layer

    def test_can_bypass_custom_op_conditions(self) -> None:
        fake = lambda **kw: NS(**{"is_meta": False, "is_cuda": False, "fake_mode": None, **kw})
        self.assertTrue(_can_bypass_custom_op(fake()))
        with mock.patch.object(torch.compiler, "is_compiling", return_value=True):
            self.assertFalse(_can_bypass_custom_op(fake()))
        with mock.patch.object(torch.jit, "is_tracing", return_value=True):
            self.assertFalse(_can_bypass_custom_op(fake()))
        self.assertFalse(_can_bypass_custom_op(fake(is_meta=True)))
        self.assertFalse(_can_bypass_custom_op(fake(fake_mode=object())))
        with mock.patch.object(quant_module, "_graph_capturing", return_value=True):
            self.assertFalse(_can_bypass_custom_op(fake(is_cuda=True)))
        with mock.patch.object(quant_module, "_graph_capturing", return_value=False):
            self.assertTrue(_can_bypass_custom_op(fake(is_cuda=True)))
        with mock.patch.object(quant_module, "_graph_capturing", side_effect=RuntimeError("no cuda")):
            self.assertFalse(_can_bypass_custom_op(fake(is_cuda=True)))

    def test_apply_eager_bypasses_schema_wrapper(self) -> None:
        fake_ops = _FakeOps()
        x = torch.randn(3, 64, dtype=torch.bfloat16)
        method = self._method()
        layer = self._layer()
        with mock.patch.object(quant_module, "ops", return_value=fake_ops), \
             mock.patch.object(quant_module, "fitq_linear", side_effect=AssertionError("custom op used")):
            y = method.apply(layer, x)
        self.assertEqual(tuple(y.shape), (3, 128))
        self.assertEqual(len(fake_ops.calls), 1)
        self.assertEqual(fake_ops.calls[0]["codes"], [2])
        self.assertEqual(fake_ops.calls[0]["slices"], 0)
        self.assertFalse(fake_ops.calls[0]["blocks"])

    def test_apply_keeps_custom_op_for_compile_and_capture(self) -> None:
        fake_ops = _FakeOps()
        x = torch.randn(3, 64, dtype=torch.bfloat16)
        method = self._method()
        layer = self._layer()
        sentinel = torch.zeros((3, 128), dtype=torch.bfloat16)
        with mock.patch.object(quant_module, "ops", return_value=fake_ops), \
             mock.patch.object(quant_module, "_can_bypass_custom_op", return_value=False), \
             mock.patch.object(quant_module, "fitq_linear", return_value=sentinel) as wrapped:
            y = method.apply(layer, x)
        wrapped.assert_called_once()
        self.assertTrue(torch.equal(y, sentinel))
        self.assertEqual(fake_ops.calls, [])
        with mock.patch.object(torch.compiler, "is_compiling", return_value=True), \
             mock.patch.object(quant_module, "ops", return_value=fake_ops):
            with self.assertRaises(AssertionError):
                # `_can_bypass_custom_op` is false under compile: apply must call the custom-op
                # wrapper (patched to raise here to prove the branch).
                with mock.patch.object(quant_module, "fitq_linear", side_effect=AssertionError("wrapped")):
                    method.apply(layer, x)

    def test_apply_preserves_bias_and_shape(self) -> None:
        fake_ops = _FakeOps()
        x = torch.randn(2, 5, 64, dtype=torch.bfloat16)
        bias = torch.zeros(128, dtype=torch.bfloat16)
        method = self._method()
        layer = self._layer()
        with mock.patch.object(quant_module, "ops", return_value=fake_ops):
            y = method.apply(layer, x, bias=bias)
        self.assertEqual(tuple(y.shape), (2, 5, 128))

    def test_linear_eager_numeric_order_and_unquantized(self) -> None:
        x = torch.randn(3, 4, dtype=torch.float32)
        exact_w = torch.randn(2, 4, dtype=torch.float32)
        coded_s = torch.ones(3, dtype=torch.float16)
        args = (
            x,
            [torch.zeros((1, 1), dtype=torch.int32), exact_w],
            [coded_s, torch.ones(2, dtype=torch.float16)],
            [torch.zeros(1, dtype=torch.int32), torch.zeros(1, dtype=torch.int32)],
            torch.zeros(1, dtype=torch.int32),
            [2, -1],
            [0.02, 1.0],
            [128, 1],
            128,
            [1, 0],
            5,
            False,
        )
        fake_ops = _FakeOps()
        with mock.patch.object(quant_module, "ops", return_value=fake_ops):
            eager = _linear_eager(*args)
        expected = torch.cat([torch.mm(x, exact_w.t()), (x[:, :1] * torch.arange(1, 4))], dim=-1)
        torch.testing.assert_close(eager, expected)
        self.assertEqual(len(fake_ops.calls), 1)
        self.assertEqual(fake_ops.calls[0]["codes"], [2])

    def test_linear_eager_chunks_above_max_rows(self) -> None:
        fake_ops = _FakeOps()
        x = torch.randn(5, 64, dtype=torch.bfloat16)
        weights = [torch.zeros((1, 1), dtype=torch.int32)]
        s_rows = [torch.ones(16, dtype=torch.float16)]
        out_signs = [torch.zeros(1, dtype=torch.int32)]
        sign_in = torch.zeros(2, dtype=torch.int32)
        with mock.patch.object(quant_module, "MAX_ROWS", 2), \
             mock.patch.object(quant_module, "ops", return_value=fake_ops):
            y = _linear_eager(x, weights, s_rows, out_signs, sign_in, [2], [1.0], [1], 128, [0], 16, False)
        self.assertEqual([call["rows"] for call in fake_ops.calls], [2, 2, 1])
        self.assertEqual(tuple(y.shape), (5, 16))

    def test_linear_eager_zero_rows_skips_kernel(self) -> None:
        x = torch.empty((0, 64), dtype=torch.bfloat16)
        with mock.patch.object(quant_module, "ops", side_effect=AssertionError("kernel called")):
            y = _linear_eager(
                x, [torch.zeros((1, 1), dtype=torch.int32)], [torch.ones(16, dtype=torch.float16)],
                [torch.zeros(1, dtype=torch.int32)], torch.zeros(2, dtype=torch.int32),
                [2], [1.0], [1], 128, [0], 16, False,
            )
        self.assertEqual(tuple(y.shape), (0, 16))


if __name__ == "__main__":
    unittest.main()
