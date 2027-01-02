# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 vllm-fitq-a100 contributors
"""CPU tests for the FITQ MoE pool layout: unused gate_up sign copies dropped,
identical down sign copies shared (no GPU)."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

from test_tp import FakeFile, add_matrix  # noqa: E402
from test_tp_methods import moe_config  # noqa: E402
from vllm_fitq.quant import FitqMoEMethod  # noqa: E402


WIDTH = 256
HIDDEN = 128


class SendFakeFile(FakeFile):
    def send(self, pieces, to):
        for name, part, at in pieces:
            for rec in self.halves(name):
                raw = rec["data"][part].contiguous().view(torch.uint8).reshape(-1)
                to[at:at + raw.numel()].copy_(raw)
                at += raw.numel()


def expert_file(share_down: bool) -> FakeFile:
    file = SendFakeFile({})
    for e in range(2):
        add_matrix(
            file, f"layers.0.experts.{e}.gate_up", 2 * WIDTH, HIDDEN,
            rot_in=128, rot_out=64, sign_name="layers.0.shared_gate_signs",
            seed=e + 1,
        )
        add_matrix(
            file, f"layers.0.experts.{e}.down", HIDDEN, WIDTH,
            rot_in=64, rot_out=128,
            sign_name="layers.0.shared_down_signs" if share_down else None,
            seed=e + 11,
        )
    return file


def layer() -> nn.Module:
    result = nn.Module()
    result.apply_router_weight_on_input = False
    return result


class TestMoePoolMemory(unittest.TestCase):
    def _check(self, tp: int, rank: int, share_down: bool) -> nn.Module:
        file = expert_file(share_down)
        target = layer()
        method = FitqMoEMethod(
            file, "layers.0.experts",
            moe_config(tp, rank, "silu", 2, WIDTH),
        )
        method.create_weights(target, 2, HIDDEN, WIDTH // tp, torch.bfloat16)
        method.load(target)
        # Gate_up table entries never point at stored sign bytes.
        for e in range(2):
            gate_name = f"layers.0.experts.{e}.gate_up"
            down_name = f"layers.0.experts.{e}.down"
            self.assertEqual(method._layout(gate_name)[2][2], 0)
            self.assertEqual(int(target.fitq_table.data[e, 0][3]), 0)
            # Down entry points at its local sign words in the pool.
            entry = target.fitq_table.data[e, 1]
            rec = file.tensors[down_name]
            size = (((method._shards[down_name].k if tp > 1 else rec["shape"][1]) + 31) // 32) * 4
            self.assertGreater(size, 0)
            self.assertGreaterEqual(int(entry[3]), target.fitq_pool.data.data_ptr())
        down_ptrs = [int(target.fitq_table.data[e, 1][3]) for e in range(2)]
        if share_down:
            self.assertEqual(down_ptrs[0], down_ptrs[1])
        else:
            self.assertNotEqual(down_ptrs[0], down_ptrs[1])
        return target

    def test_tp1_and_tp2_gate_up_signs_dropped_and_down_dedup(self) -> None:
        for tp in (1, 2):
            with self.subTest(tp=tp):
                unique = self._check(tp, 0, share_down=False)
                shared = self._check(tp, 0, share_down=True)
                # one shared down sign_in slot (512-byte aligned) saved
                self.assertEqual(unique.fitq_pool.numel() - shared.fitq_pool.numel(), 512)

    def test_tp2_rank1_keeps_local_gate_up_signs_dropped(self) -> None:
        target = self._check(2, 1, share_down=True)
        self.assertEqual(int(target.fitq_table.data[0, 0][3]), 0)
        self.assertEqual(int(target.fitq_table.data[1, 0][3]), 0)


if __name__ == "__main__":
    unittest.main()
