# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 vllm-fitq-a100 contributors
"""CPU method tests for dense and MoE FITQ tensor parallelism."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest import mock

import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

from test_tp import FakeFile, add_matrix, expected_shard, original_plain  # noqa: E402
from vllm_fitq import quant as quant_module  # noqa: E402
from vllm_fitq.fitqfile import SCALES  # noqa: E402
from vllm_fitq.quant import FitqLinearMethod, FitqMoEMethod  # noqa: E402
from vllm_fitq.tp import MatrixShard  # noqa: E402
from vllm_fitq.unpack import unpack  # noqa: E402


def moe_config(tp: int, rank: int, activation: str, experts: int, full_width: int, **parallel) -> NS:
    parallel = {"tp_size": tp, "tp_rank": rank, "ep_size": 1, "dp_size": 1,
                "pcp_size": 1, "sp_size": 1, "use_ep": False, **parallel}
    return NS(
        moe_parallel_config=NS(**parallel), has_bias=False,
        activation=NS(value=activation), swiglu_limit=None,
        activation_clamped_relu2_limit=16.0, num_experts=experts,
        intermediate_size=full_width,
    )


def relu_file(widths: tuple[int, ...]) -> FakeFile:
    file = FakeFile({})
    for e, width in enumerate(widths):
        base = f"layers.0.experts.{e}"
        add_matrix(file, base + ".gate_up", width, 128, rot_in=128, rot_out=64,
                   sign_name="layers.0.shared_signs", seed=e + 1)
        add_matrix(file, base + ".down", 128, width, rot_in=64, rot_out=128, seed=e + 11)
    return file


def gated_file(width: int = 640, gate_rot: int = 64, up_rot: int = 128) -> FakeFile:
    file = FakeFile({})
    add_matrix(file, "layers.0.experts.0.gate_up", 2 * width, 128, rot_in=128, rot_out=gate_rot,
               up_rot_out=up_rot, sign_name="layers.0.shared_signs", seed=1)
    add_matrix(file, "layers.0.experts.0.down", 128, width, rot_in=64, rot_out=128, seed=11)
    return file


def layer() -> nn.Module:
    result = nn.Module()
    result.apply_router_weight_on_input = False
    return result


def activate(kind: str, gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    if kind == "clamped_relu2_no_mul":
        return (16 * torch.tanh(gate / 16)).clamp(min=0) ** 2
    if kind == "gelu_tanh":
        return nn.functional.gelu(gate, approximate="tanh") * up
    return gate * torch.sigmoid(gate) * up


class TestTPMethods(unittest.TestCase):
    def pool_values(self, method: FitqMoEMethod, target: nn.Module, name: str) -> dict[str, torch.Tensor]:
        """Read one matrix back through its ExpertMat pointers, not through MatrixShard.load."""
        shard = method._shards[name]
        expert, stage = divmod(method.names.index(name), 2)
        entry = target.fitq_table.data[expert, stage]
        pool, sizes = target.fitq_pool.data, shard.part_sizes()

        def read(pointer, nbytes, dtype, shape):
            if not nbytes:
                return torch.empty(0, dtype=dtype)
            offset = int(pointer) - pool.data_ptr()
            return pool[offset:offset + nbytes].view(dtype).reshape(shape).clone()

        values = {
            "weight_q": read(entry[0], sizes["weight_q"], shard.weight_dtype(), shard.weight_shape()),
            "s_row": read(entry[1], sizes["s_row"], SCALES[method.file.version], (shard.n,)),
            "out_signs": read(entry[2], sizes["out_signs"], torch.int32, (sizes["out_signs"] // 4,)),
        }
        if name.endswith("gate_up"):
            # Gate_up input signs are applied once from layer.fitq_sign_in and are not stored per expert.
            self.assertEqual(int(entry[3]), 0)
            values["sign_in"] = shard.load()["sign_in"] if sizes["sign_in"] else torch.empty(0, dtype=torch.int32)
        else:
            values["sign_in"] = read(entry[3], sizes["sign_in"], torch.int32, ((shard.k + 31) // 32,))
        return values

    def assert_pool_math(self, method: FitqMoEMethod, target: nn.Module) -> None:
        for name in method.names:
            shard = method._shards[name]
            values = self.pool_values(method, target, name)
            torch.testing.assert_close(original_plain(shard, values), expected_shard(method.file, shard),
                                       rtol=1e-5, atol=1e-5)

    def test_linear_method_tp1_tp2_and_tp4(self) -> None:
        file = FakeFile({})
        add_matrix(file, "qkv", 384, 128, rot_in=64, rot_out=32)
        single = layer()
        single.tp_size, single.tp_rank = 1, 0
        method = FitqLinearMethod(file, ["qkv"])
        method.create_weights(single, 128, [128, 128, 128], 128, 384, torch.bfloat16)
        method.load(single)
        self.assertEqual(method.mode, "single")
        matrix = single.fitq[0]
        full_shard = MatrixShard(file, "qkv", [(0, 384)], (0, 128))
        values = {name: getattr(matrix, name).data for name in ("weight_q", "s_row", "sign_in", "out_signs")}
        torch.testing.assert_close(original_plain(full_shard, values), unpack(file, "qkv", "cpu", torch.float32),
                                   rtol=1e-5, atol=1e-5)
        for tp, rank in ((2, 1), (4, 2)):
            with self.subTest(tp=tp):
                target = layer()
                target.tp_size, target.tp_rank = tp, rank
                method = FitqLinearMethod(file, ["qkv"])
                local = 128 // tp
                method.create_weights(target, 128, [local] * 3, 128, 384, torch.bfloat16)
                method.load(target)
                matrix = target.fitq[0]
                self.assertEqual(method.mode, "column")
                self.assertEqual((matrix.n, matrix.k), (3 * local, 128))
                values = {name: getattr(matrix, name).data for name in ("weight_q", "s_row", "sign_in", "out_signs")}
                torch.testing.assert_close(original_plain(matrix.shard, values), expected_shard(file, matrix.shard),
                                           rtol=1e-5, atol=1e-5)

        row_file = FakeFile({})
        add_matrix(row_file, "down", 128, 256, rot_in=64, rot_out=32)
        target = layer()
        target.tp_size, target.tp_rank = 2, 1
        method = FitqLinearMethod(row_file, ["down"])
        method.create_weights(target, 128, [128], 256, 128, torch.bfloat16)
        method.load(target)
        self.assertEqual(method.mode, "row")
        self.assertEqual(target.fitq[0].shard.cols, (128, 256))

    def test_repeated_matrix_keeps_one_local_copy(self) -> None:
        file = FakeFile({})
        add_matrix(file, "m", 128, 256, rot_in=64, rot_out=32)
        target = layer()
        target.tp_size, target.tp_rank = 2, 1
        method = FitqLinearMethod(file, ["m", "m"])
        method.create_weights(target, 256, [64, 64], 256, 256, torch.bfloat16)
        self.assertEqual(len(target.fitq), 1)
        self.assertEqual(method.order, [0, 0])
        self.assertEqual(method.args[5], 128)

    def test_relu2_variable_width_tp1_tp2_tp4_and_partial_sums(self) -> None:
        file = relu_file((512, 640, 768))
        single = layer()
        method = FitqMoEMethod(file, "layers.0.experts", moe_config(1, 0, "clamped_relu2_no_mul", 3, 768))
        method.create_weights(single, 3, 128, 768, torch.bfloat16)
        self.assertEqual(method.intermediate, 768)
        self.assertEqual(method._shards, {})
        expected = {
            2: [[256, 384, 384], [256, 256, 384]],
            4: [[128, 256, 256], [128, 128, 256], [128, 128, 128], [128, 128, 128]],
        }
        x = torch.randn(2, 128, generator=torch.Generator().manual_seed(23))
        full_gate = unpack(file, "layers.0.experts.1.gate_up", "cpu", torch.float32)
        full_down = unpack(file, "layers.0.experts.1.down", "cpu", torch.float32)
        full = activate("clamped_relu2_no_mul", x @ full_gate.T, None) @ full_down.T
        for tp in (2, 4):
            partial = torch.zeros_like(full)
            for rank in range(tp):
                with self.subTest(tp=tp, rank=rank):
                    target = layer()
                    method = FitqMoEMethod(file, "layers.0.experts",
                                           moe_config(tp, rank, "clamped_relu2_no_mul", 3, 768))
                    method.create_weights(target, 3, 128, 768 // tp, torch.bfloat16)
                    self.assertEqual(method.local_widths, expected[tp][rank])
                    self.assertTrue(all(width % 128 == 0 for width in method.local_widths))
                    self.assertEqual(method.intermediate, max(expected[tp][rank]))
                    method.load(target)
                    self.assert_pool_math(method, target)
                    gate_name = "layers.0.experts.1.gate_up"
                    down_name = "layers.0.experts.1.down"
                    gate_shard, down_shard = method._shards[gate_name], method._shards[down_name]
                    gate = original_plain(gate_shard, self.pool_values(method, target, gate_name))
                    down = original_plain(down_shard, self.pool_values(method, target, down_name))
                    partial += activate("clamped_relu2_no_mul", x @ gate.T, None) @ down.T
            torch.testing.assert_close(partial, full, rtol=3e-5, atol=3e-5)

    def test_ungated_plan_rejects_64_width_even_when_maximum_is_aligned(self) -> None:
        method = FitqMoEMethod(relu_file((256, 384, 512)), "layers.0.experts",
                               moe_config(4, 0, "clamped_relu2_no_mul", 3, 512))
        with self.assertRaisesRegex(NotImplementedError, "alignment 128"):
            method.create_weights(layer(), 3, 128, 128, torch.bfloat16)

        file = relu_file((512, 640))
        method = FitqMoEMethod(file, "layers.0.experts",
                               moe_config(4, 0, "clamped_relu2_no_mul", 2, 640))
        method.create_weights(layer(), 2, 128, 160, torch.bfloat16)
        self.assertEqual(method.local_widths, [128, 256])
        gate_name, down_name = method.names[:2]
        method._shards[gate_name] = MatrixShard(file, gate_name, [(128, 192)], (0, 128))
        method._shards[down_name] = MatrixShard(file, down_name, [(0, 128)], (128, 192))
        method.local_widths = [method._shards[n].k for n in method.names[1::2]]
        self.assertEqual(method.local_widths, [64, 256])
        self.assertEqual(max(method.local_widths) % 128, 0)
        with self.assertRaisesRegex(NotImplementedError, "every ungated local output"):
            method._validate_tp_plan()

    def test_gated_silu_and_gelu_uneven_tp4_partial_sums(self) -> None:
        file = gated_file(640)
        x = torch.randn(2, 128, generator=torch.Generator().manual_seed(29))
        full_gate_up = unpack(file, "layers.0.experts.0.gate_up", "cpu", torch.float32)
        full_gate, full_up = full_gate_up[:640], full_gate_up[640:]
        full_down = unpack(file, "layers.0.experts.0.down", "cpu", torch.float32)
        expected_rows = [
            ((0, 256), (640, 896)),
            ((256, 384), (896, 1024)),
            ((384, 512), (1024, 1152)),
            ((512, 640), (1152, 1280)),
        ]
        for kind in ("silu", "gelu_tanh"):
            full = activate(kind, x @ full_gate.T, x @ full_up.T) @ full_down.T
            partial = torch.zeros_like(full)
            for rank in range(4):
                with self.subTest(activation=kind, rank=rank):
                    target = layer()
                    method = FitqMoEMethod(file, "layers.0.experts", moe_config(4, rank, kind, 1, 640))
                    method.create_weights(target, 1, 128, 160, torch.bfloat16)
                    self.assertEqual(method.local_widths, [256 if rank == 0 else 128])
                    gate_shard = method._shards["layers.0.experts.0.gate_up"]
                    self.assertEqual(gate_shard.rows, expected_rows[rank])
                    method.load(target)
                    self.assert_pool_math(method, target)
                    gate_up = original_plain(gate_shard, self.pool_values(
                        method, target, "layers.0.experts.0.gate_up"))
                    down_shard = method._shards["layers.0.experts.0.down"]
                    down = original_plain(down_shard, self.pool_values(
                        method, target, "layers.0.experts.0.down"))
                    gate, up = gate_up.chunk(2, dim=0)
                    partial += activate(kind, x @ gate.T, x @ up.T) @ down.T
            torch.testing.assert_close(partial, full, rtol=3e-5, atol=3e-5)

    def test_mixed_gate_up_rotations_use_128_boundary(self) -> None:
        file = gated_file(640, gate_rot=32, up_rot=64)
        x = torch.randn(2, 128, generator=torch.Generator().manual_seed(31))
        full_gate_up = unpack(file, "layers.0.experts.0.gate_up", "cpu", torch.float32)
        full_gate, full_up = full_gate_up[:640], full_gate_up[640:]
        full_down = unpack(file, "layers.0.experts.0.down", "cpu", torch.float32)
        full = activate("silu", x @ full_gate.T, x @ full_up.T) @ full_down.T
        partial = torch.zeros_like(full)
        for rank, width in enumerate((384, 256)):
            with self.subTest(rank=rank):
                target = layer()
                method = FitqMoEMethod(file, "layers.0.experts", moe_config(2, rank, "silu", 1, 640))
                method.create_weights(target, 1, 128, 320, torch.bfloat16)
                self.assertEqual(method.local_widths, [width])
                self.assertEqual(width % 128, 0)
                gate_shard = method._shards["layers.0.experts.0.gate_up"]
                self.assertTrue(all(stop - start == width for start, stop in gate_shard.rows))
                self.assertTrue(all(start % 128 == 0 and stop % 128 == 0 for start, stop in gate_shard.rows))
                method.load(target)
                self.assert_pool_math(method, target)
                gate_up = original_plain(gate_shard, self.pool_values(
                    method, target, "layers.0.experts.0.gate_up"))
                down = original_plain(method._shards["layers.0.experts.0.down"], self.pool_values(
                    method, target, "layers.0.experts.0.down"))
                gate, up = gate_up.chunk(2, dim=0)
                partial += activate("silu", x @ gate.T, x @ up.T) @ down.T
        torch.testing.assert_close(partial, full, rtol=3e-5, atol=3e-5)

        method = FitqMoEMethod(file, "layers.0.experts", moe_config(2, 0, "silu", 1, 640))
        method.create_weights(layer(), 1, 128, 320, torch.bfloat16)
        gate_name, down_name = method.names
        method._shards[gate_name] = MatrixShard(
            file, gate_name, [(128, 192), (768, 832)], (0, 128), (32, 64))
        method._shards[down_name] = MatrixShard(file, down_name, [(0, 128)], (128, 192))
        method.local_widths = [64]
        with self.assertRaisesRegex(NotImplementedError, "mixed gate/up rotations"):
            method._validate_tp_plan()

        small = FitqMoEMethod(gated_file(192, gate_rot=32, up_rot=64), "layers.0.experts",
                              moe_config(2, 1, "silu", 1, 192))
        with self.assertRaisesRegex(NotImplementedError, "alignment 128"):
            small.create_weights(layer(), 1, 128, 96, torch.bfloat16)

    def test_context_parallelism_and_merged_padding_are_rejected(self) -> None:
        file = FakeFile({})
        add_matrix(file, "m", 128, 256, rot_in=64, rot_out=32)
        target = layer()
        target.tp_size, target.tp_rank = 2, 0
        config = NS(parallel_config=NS(decode_context_parallel_size=2, prefill_context_parallel_size=1))
        with mock.patch.object(quant_module, "get_current_vllm_config_or_none", return_value=config):
            with self.assertRaisesRegex(NotImplementedError, "context parallelism"):
                FitqLinearMethod(file, ["m"]).create_weights(target, 128, [128], 256, 128, torch.bfloat16)
            with self.assertRaisesRegex(NotImplementedError, "context parallelism"):
                FitqMoEMethod(file, "layers.0.experts", moe_config(2, 0, "silu", 1, 640))
        target.padding_size = 32
        with self.assertRaisesRegex(NotImplementedError, "padded merged outputs"):
            FitqLinearMethod(file, ["m"]).create_weights(target, 256, [64, 64], 256, 256, torch.bfloat16)

    def test_linear_method_tp1_tp2_masked_matrix(self) -> None:
        file = FakeFile({})
        add_matrix(file, "masked", 256, 128, rot_in=64, rot_out=32, masked=True)
        single = layer()
        single.tp_size, single.tp_rank = 1, 0
        method = FitqLinearMethod(file, ["masked"])
        method.create_weights(single, 128, [256], 128, 256, torch.bfloat16)
        method.load(single)
        self.assertEqual(single.fitq[0].out_signs.numel(), 2 * (256 // 32))
        torch.testing.assert_close(
            original_plain(MatrixShard(file, "masked", [(0, 256)], (0, 128)),
                           {name: getattr(single.fitq[0], name).data
                            for name in ("weight_q", "s_row", "sign_in", "out_signs")}),
            unpack(file, "masked", "cpu", torch.float32), rtol=1e-5, atol=1e-5,
        )
        for tp, rank in ((2, 1), (4, 3)):
            with self.subTest(tp=tp):
                target = layer()
                target.tp_size, target.tp_rank = tp, rank
                method = FitqLinearMethod(file, ["masked"])
                local = 256 // tp
                method.create_weights(target, 128, [local], 128, 256, torch.bfloat16)
                method.load(target)
                matrix = target.fitq[0]
                self.assertEqual(matrix.out_signs.numel(), 2 * ((local + 31) // 32))
                values = {name: getattr(matrix, name).data
                          for name in ("weight_q", "s_row", "sign_in", "out_signs")}
                torch.testing.assert_close(
                    original_plain(matrix.shard, values), expected_shard(file, matrix.shard),
                    rtol=1e-5, atol=1e-5,
                )

    def test_moe_tp_masked_down_sets_kernel_flag(self) -> None:
        file = FakeFile({})
        add_matrix(file, "layers.0.experts.0.gate_up", 1280, 128, rot_in=128, rot_out=64,
                   up_rot_out=128, sign_name="layers.0.shared_signs", seed=1)
        add_matrix(file, "layers.0.experts.0.down", 128, 640, rot_in=64, rot_out=128, seed=11, masked=True)
        for tp, rank in ((2, 1), (4, 0)):
            with self.subTest(tp=tp):
                target = layer()
                method = FitqMoEMethod(file, "layers.0.experts", moe_config(tp, rank, "silu", 1, 640))
                method.create_weights(target, 1, 128, 640 // tp, torch.bfloat16)
                method.load(target)
                self.assert_pool_math(method, target)
                entry = target.fitq_table.data[0, 1]
                self.assertTrue((int(entry[5]) >> 32) & 0x8000)
                down_name = method.names[1]
                sizes = method._shards[down_name].part_sizes()
                self.assertEqual(sizes["out_signs"], 2 * ((128 + 31) // 32) * 4)

    def test_unsupported_parallel_modes_and_alignments(self) -> None:
        file = FakeFile({})
        add_matrix(file, "m", 128, 256, rot_in=64, rot_out=32)
        target = layer()
        target.tp_size, target.tp_rank = 3, 0
        with self.assertRaisesRegex(NotImplementedError, "TP=1, 2 or 4"):
            FitqLinearMethod(file, ["m"]).create_weights(target, 128, [128], 256, 128, torch.bfloat16)
        with self.assertRaisesRegex(NotImplementedError, "TP=1, 2 or 4"):
            FitqMoEMethod(file, "layers.0.experts", moe_config(3, 0, "silu", 1, 640))
        with self.assertRaisesRegex(NotImplementedError, "TP with PP only"):
            FitqMoEMethod(file, "layers.0.experts", moe_config(2, 0, "silu", 1, 640, ep_size=2))
        for width, tp in ((192, 2), (256, 4)):
            with self.subTest(width=width, tp=tp):
                method = FitqMoEMethod(gated_file(width), "layers.0.experts", moe_config(tp, 0, "silu", 1, width))
                with self.assertRaises(NotImplementedError):
                    method.create_weights(layer(), 1, 128, width // tp, torch.bfloat16)


if __name__ == "__main__":
    unittest.main()
