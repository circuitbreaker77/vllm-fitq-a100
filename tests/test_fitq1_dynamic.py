# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 vllm-fitq-a100 contributors
"""CPU analysis of FITQ 1.0 dynamic activation scales.

The reference follows kernels/input.cu and the plain8 epilogue in layer.cuh.
It isolates activation quantization from weight quantization: exact outputs use
the decoded stored weights, not the unquantized matrices.  Each transformed
input has rounding error at most peak/254.  Hadamard rotation preserves L2
norm, so the worst row-L2 bound is sqrt(k)*peak/254; independent rounding has
typical RMS step/sqrt(12), where step=peak/127.  The numerator uses int64 before
fp32 and the final output adds bf16 rounding.  TP row shards choose local peaks,
so TP=1 and TP>1 are not expected to be bit-identical.

This is not CUDA evidence and does not measure model accuracy.
"""
from __future__ import annotations

import unittest

import torch


def hadamard_matrix(block: int) -> torch.Tensor:
    """Explicit orthonormal Sylvester matrix, independent of the plugin helper."""
    matrix = torch.ones((1, 1), dtype=torch.float32)
    while matrix.shape[0] < block:
        matrix = torch.cat((
            torch.cat((matrix, matrix), dim=1),
            torch.cat((matrix, -matrix), dim=1),
        ), dim=0)
    return matrix / block**0.5


def rotate(value: torch.Tensor, block: int) -> torch.Tensor:
    if block == 1:
        return value.clone()
    shape = value.shape
    blocks = value.reshape(*shape[:-1], -1, block)
    return (blocks @ hadamard_matrix(block).T).reshape(shape)


def relative(error: torch.Tensor, reference: torch.Tensor) -> float:
    return (error.norm() / reference.norm().clamp_min(1e-30)).item()


def dynamic_plain8(inputs: torch.Tensor, weight_bytes: torch.Tensor, row_scales: torch.Tensor):
    """Return kernel-like output and the intermediate values used to compute it.

    plain8 has centre 128 and c256=32768.  The numerator is evaluated as int64
    before conversion to fp32, as in the CUDA epilogue.
    """
    peak = inputs.abs().amax(dim=1, keepdim=True).clamp(min=1e-8)
    step = peak / 127.0
    quantized = torch.round(inputs / step).clamp(-127, 127).to(torch.int64)
    asum = quantized.sum(dim=1, keepdim=True)
    raw = quantized @ weight_bytes.to(torch.int64).T
    numerator = 256 * raw - 32768 * asum
    centred = quantized @ (weight_bytes.to(torch.int64) - 128).T
    if not torch.equal(numerator, 256 * centred):
        raise AssertionError("plain8 centre correction is not exact")
    restored = quantized.to(torch.float32) * step
    rounding = (restored - inputs).abs()
    if not bool((rounding <= step / 2 + step * 1e-6 + 1e-7).all()):
        raise AssertionError("int8 rounding exceeds half a dynamic-scale step")
    epilogue_scale = peak * (1.0 / 127.0) * (1.0 / 256.0)
    output = numerator.to(torch.float32) * epilogue_scale * row_scales.float().unsqueeze(0)
    return output, {
        "peak": peak,
        "step": step,
        "quantized": quantized,
        "asum": asum,
        "centred": centred,
        "restored": restored,
    }


class TestFitq1DynamicScale(unittest.TestCase):
    def setUp(self):
        self.rows, self.width, self.outputs, self.rotation = 4, 512, 64, 128
        generator = torch.Generator().manual_seed(123)
        self.inputs = torch.randn(self.rows, self.width, generator=generator)
        # Different outliers make full-row and local-row peaks deliberately
        # different.  Every TP boundary remains a whole rotation block.
        for row, column, value in ((0, 0, 20.0), (1, 128, -12.0), (2, 256, 8.0), (3, 384, -4.0)):
            self.inputs[row, column] = value
        self.signs = torch.randint(0, 2, (self.rows, self.width), generator=generator).to(torch.float32) * 2 - 1
        self.transformed = rotate(self.inputs * self.signs, self.rotation)
        self.row_scales = (0.005 + 0.015 * torch.rand(self.outputs, generator=generator)).to(torch.float16)
        weight = 0.05 * torch.randn(self.outputs, self.width, generator=generator)
        self.weight_bytes = torch.round(weight / self.row_scales.float().unsqueeze(1)).add(128).clamp(0, 255).to(torch.uint8)
        self.stored_weight = (self.weight_bytes.to(torch.float32) - 128) * self.row_scales.float().unsqueeze(1)
        self.exact = self.transformed @ self.stored_weight.T

    def test_rounding_centre_and_epilogue(self):
        output, state = dynamic_plain8(self.transformed, self.weight_bytes, self.row_scales)
        direct = ((state["quantized"].to(torch.float32) * state["step"]) @ self.stored_weight.T)
        torch.testing.assert_close(output, direct, rtol=1e-4, atol=1e-4)
        self.assertTrue(torch.equal(state["asum"], state["quantized"].sum(dim=1, keepdim=True)))
        error = relative(output - self.exact, self.exact)
        bf16_error = relative(output.to(torch.bfloat16).float() - self.exact, self.exact)
        print(f"FITQ1 full-row dynamic: relative fp32={error:.6f}, bf16={bf16_error:.6f}, "
              f"max_abs={(output - self.exact).abs().max().item():.6g}")
        self.assertLess(error, 0.1)
        self.assertTrue(output.isfinite().all())

    def test_tp_row_local_scales_and_column_shared_scale(self):
        full, full_state = dynamic_plain8(self.transformed, self.weight_bytes, self.row_scales)
        for tp in (2, 4):
            shard = self.width // tp
            row_partial = torch.zeros_like(full)
            column_parts = []
            for rank in range(tp):
                with self.subTest(tp=tp, rank=rank):
                    columns = slice(rank * shard, (rank + 1) * shard)
                    # Rotation blocks are independent, so local transformation
                    # equals the corresponding full-transformed columns.
                    local = rotate(
                        self.inputs[:, columns] * self.signs[:, columns], self.rotation
                    )
                    torch.testing.assert_close(local, self.transformed[:, columns], rtol=1e-5, atol=1e-5)
                    local_output, _ = dynamic_plain8(
                        local, self.weight_bytes[:, columns], self.row_scales
                    )
                    row_partial += local_output

                    output_shard = self.outputs // tp
                    outputs = slice(rank * output_shard, (rank + 1) * output_shard)
                    column_output, column_state = dynamic_plain8(
                        self.transformed, self.weight_bytes[outputs], self.row_scales[outputs]
                    )
                    self.assertTrue(torch.equal(column_state["peak"], full_state["peak"]))
                    self.assertTrue(torch.equal(column_state["quantized"], full_state["quantized"]))
                    column_parts.append(column_output)

            column = torch.cat(column_parts, dim=1)
            self.assertTrue(torch.equal(column, full))
            difference = relative(row_partial - full, full)
            exact_error = relative(row_partial - self.exact, self.exact)
            print(f"FITQ1 TP={tp} row-local scales: relative_vs_TP1={difference:.6f}, "
                  f"relative_vs_exact={exact_error:.6f}, max_abs_vs_TP1={(row_partial - full).abs().max().item():.6g}")
            self.assertFalse(torch.equal(row_partial, full))
            self.assertGreater(difference, 1e-6)
            self.assertLess(exact_error, 0.2)

    def test_rotation_norm_and_integer_bounds(self):
        transformed = rotate(self.inputs, self.rotation)
        torch.testing.assert_close(
            transformed.norm(dim=1), self.inputs.norm(dim=1), rtol=1e-5, atol=1e-5
        )
        output, state = dynamic_plain8(self.transformed, self.weight_bytes, self.row_scales)
        quantization_error = state["restored"] - self.transformed
        restored_error = rotate(quantization_error, self.rotation)
        torch.testing.assert_close(
            restored_error.norm(dim=1), quantization_error.norm(dim=1), rtol=2e-5, atol=2e-5
        )
        # input.cu limits k to 40960.  Even the largest plain8 products fit
        # int32; the centre-corrected numerator uses int64 before fp32.
        max_product = 40960 * 127 * 255
        self.assertLess(max_product, 2**31)
        max_numerator = 256 * max_product + 32768 * (40960 * 127)
        self.assertLess(max_numerator, 2**63)
        self.assertTrue(output.isfinite().all())


if __name__ == "__main__":
    unittest.main()
