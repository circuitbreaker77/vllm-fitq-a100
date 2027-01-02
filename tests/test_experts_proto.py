# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 vllm-fitq-a100 contributors
"""CPU tests for the MoE small-M workspace helpers in vllm_fitq.quant."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path
from unittest import mock

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from vllm_fitq import quant as quant_module  # noqa: E402
from vllm_fitq.quant import (  # noqa: E402
    EXPERT_FLAG_ROUTE_FUSION,
    EXPERT_FLAG_SMALL_LB4,
    EXPERT_FLAG_SMALL_M,
    EXPERT_FLAG_SMALL_TILE,
    experts_variant,
    experts_workspace_bytes,
)


class _FakeOps:
    def __init__(self):
        self.calls = []

    def experts_workspace_bytes(self, *args):
        self.calls.append(("workspace_bytes", args))
        return 123456

    def experts_variant(self, *args):
        self.calls.append(("experts_variant", args))
        return args[-2]


class TestExpertsWorkspaceHelpers(unittest.TestCase):
    def test_flags_are_distinct_bits(self) -> None:
        flags = [EXPERT_FLAG_ROUTE_FUSION, EXPERT_FLAG_SMALL_TILE, EXPERT_FLAG_SMALL_LB4]
        self.assertEqual(len(set(flags)), len(flags))
        self.assertTrue(all(f > 0 and (f & (f - 1)) == 0 for f in flags))
        self.assertEqual(EXPERT_FLAG_SMALL_M, EXPERT_FLAG_ROUTE_FUSION | EXPERT_FLAG_SMALL_TILE | EXPERT_FLAG_SMALL_LB4)

    def test_workspace_bytes_forwards_all_parameters(self) -> None:
        fake = _FakeOps()
        with mock.patch.object(quant_module, "ops", return_value=fake):
            got = experts_workspace_bytes(8, 5120, 2304, 6, 384, act=1, blocks=False, flags=EXPERT_FLAG_SMALL_M)
        self.assertEqual(got, 123456)
        self.assertEqual(fake.calls, [("workspace_bytes", (8, 5120, 2304, 6, 384, 1, False, EXPERT_FLAG_SMALL_M))])

    def test_variant_requires_caller_buffers_and_forwards_flags(self) -> None:
        fake = _FakeOps()
        x = torch.randn(4, 128, dtype=torch.bfloat16)
        ids = torch.zeros(4, 6, dtype=torch.int32)
        weights = torch.ones(4, 6, dtype=torch.float32)
        table = torch.zeros(384 * 12, dtype=torch.int64)
        sign_in = torch.zeros(4, dtype=torch.int32)
        out = torch.zeros_like(x)
        ws = torch.zeros(1024, dtype=torch.uint8)
        with mock.patch.object(quant_module, "ops", return_value=fake):
            with self.assertRaises(ValueError):
                experts_variant(x, ids, weights, table, sign_in, 128, 2304, 1, 10.0, 10.0, False, EXPERT_FLAG_SMALL_M,
                                workspace=ws)
            with self.assertRaises(ValueError):
                experts_variant(x, ids, weights, table, sign_in, 128, 2304, 1, 10.0, 10.0, False, EXPERT_FLAG_SMALL_M,
                                out=out)
            got = experts_variant(x, ids, weights, table, sign_in, 128, 2304, 1, 10.0, 10.0, False, EXPERT_FLAG_SMALL_M,
                                  out=out, workspace=ws)
        self.assertIs(got, out)
        self.assertEqual(len(fake.calls), 1)
        name, args = fake.calls[0]
        self.assertEqual(name, "experts_variant")
        self.assertEqual(args[5:], (128, 2304, 1, 10.0, 10.0, False, EXPERT_FLAG_SMALL_M, out, ws))


if __name__ == "__main__":
    unittest.main()
