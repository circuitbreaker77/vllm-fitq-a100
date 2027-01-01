# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 vllm-fitq-a100 contributors
"""CPU tests for the default-off exact MoE small-tile gate and shape guard."""
from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path
from unittest import mock

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from vllm_fitq import quant as quant_module  # noqa: E402
from vllm_fitq.quant import (  # noqa: E402
    EXPERT_FLAG_SMALL_M,
    MOE_SMALL_M_ENV,
    fitq_experts,
    moe_small_m_eligible,
    moe_small_m_enabled,
)


class _FakeOps:
    def __init__(self):
        self.calls = []

    def experts(self, *args):
        self.calls.append(("experts", args))
        return args[0].clone()

    def experts_workspace_bytes(self, *args):
        self.calls.append(("workspace_bytes", args))
        return 777

    def experts_variant(self, *args):
        self.calls.append(("experts_variant", args))
        return args[-2]


class TestMoeSmallMGate(unittest.TestCase):
    def _args(self, m=6, blocks=False):
        x = torch.zeros(m, 128, dtype=torch.bfloat16)
        ids = torch.zeros(m, 6, dtype=torch.int32)
        weights = torch.ones(m, 6, dtype=torch.float32)
        pool = torch.zeros(16, dtype=torch.uint8)
        table = torch.zeros(384 * 12, dtype=torch.int64)
        sign = torch.zeros(4, dtype=torch.int32)
        return x, ids, weights, pool, table, sign, 1024, 1152, 1, 10.0, 10.0, blocks

    def test_env_flag_default_off(self) -> None:
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop(MOE_SMALL_M_ENV, None)
            self.assertFalse(moe_small_m_enabled())
        for value in ("0", "", "false", "False"):
            with mock.patch.dict(os.environ, {MOE_SMALL_M_ENV: value}):
                self.assertFalse(moe_small_m_enabled())
        for value in ("1", "true", "yes"):
            with mock.patch.dict(os.environ, {MOE_SMALL_M_ENV: value}):
                self.assertTrue(moe_small_m_enabled())

    def test_shape_guard_excludes_9_to_15(self) -> None:
        self.assertTrue(moe_small_m_eligible(1, False))
        self.assertTrue(moe_small_m_eligible(6, False))
        self.assertTrue(moe_small_m_eligible(8, False))
        for m in range(9, 16):
            self.assertFalse(moe_small_m_eligible(m, False), m)
        self.assertTrue(moe_small_m_eligible(16, False))
        self.assertTrue(moe_small_m_eligible(24, False))
        self.assertTrue(moe_small_m_eligible(48, False))
        self.assertFalse(moe_small_m_eligible(6, True))

    def test_default_off_calls_baseline(self) -> None:
        fake = _FakeOps()
        args = self._args(m=6)
        with mock.patch.dict(os.environ, {MOE_SMALL_M_ENV: "0"}), \
                mock.patch.object(quant_module, "ops", return_value=fake):
            out = fitq_experts(*args)
        self.assertEqual(out.shape, args[0].shape)
        self.assertIsNot(out, args[0])
        self.assertEqual([c[0] for c in fake.calls], ["experts"])

    def test_enabled_eligible_calls_variant_flags19(self) -> None:
        fake = _FakeOps()
        args = self._args(m=6)
        with mock.patch.dict(os.environ, {MOE_SMALL_M_ENV: "1"}), \
                mock.patch.object(quant_module, "ops", return_value=fake):
            out = fitq_experts(*args)
        self.assertEqual([c[0] for c in fake.calls], ["workspace_bytes", "experts_variant"])
        ws_args = fake.calls[0][1]
        self.assertEqual(ws_args, (6, 128, 1152, 6, 384, 1, False, EXPERT_FLAG_SMALL_M, 0, 0, 0))
        vargs = fake.calls[1][1]
        self.assertEqual(vargs[5:15], (1024, 1152, 1, 10.0, 10.0, False, EXPERT_FLAG_SMALL_M, 0, 0, 0))
        self.assertIsInstance(vargs[-1], torch.Tensor)
        self.assertEqual(vargs[-1].numel(), 777)
        self.assertIs(out, vargs[-2])

    def test_enabled_m12_and_blocks_fall_back_to_baseline(self) -> None:
        for m, blocks in ((12, False), (6, True)):
            fake = _FakeOps()
            args = self._args(m=m, blocks=blocks)
            with mock.patch.dict(os.environ, {MOE_SMALL_M_ENV: "1"}), \
                    mock.patch.object(quant_module, "ops", return_value=fake):
                fitq_experts(*args)
            self.assertEqual([c[0] for c in fake.calls], ["experts"], (m, blocks))

    def test_empty_rows_returns_empty(self) -> None:
        fake = _FakeOps()
        args = self._args(m=0)
        with mock.patch.dict(os.environ, {MOE_SMALL_M_ENV: "1"}), \
                mock.patch.object(quant_module, "ops", return_value=fake):
            out = fitq_experts(*args)
        self.assertEqual(out.shape, (0, 128))
        self.assertEqual(fake.calls, [])


if __name__ == "__main__":
    unittest.main()
