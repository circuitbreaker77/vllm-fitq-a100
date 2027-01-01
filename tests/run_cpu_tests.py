# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 vllm-fitq-a100 contributors
"""Run the fast CPU-only FITQ plugin unit tests (no GPU, no network, no weights).

Usage: python tests/run_cpu_tests.py [-v]
Optional environment variable FITQ_TEST_MODEL_DIR adds read-only metadata
checks against a local FITQ file.
"""
from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
ROOT = Path(__file__).resolve().parents[1]
for entry in (str(ROOT), str(ROOT / "tests")):
    if entry not in sys.path:
        sys.path.insert(0, entry)

CPU_TEST_MODULES = (
    "test_tp",
    "test_tp_methods",
    "test_engram",
    "test_engram_kernel_host",
    "test_engram_lookahead",
    "test_embedding",
    "test_deepseek",
    "test_vision",
    "test_fitq1_dynamic",
    "test_dspark",
    "test_fitq_draft",
    "test_ds_kv",
    "test_tp_guards",
    "test_perf_fixes",
    "test_ds_indexer_fp8_prod",
    "test_experts_proto",
    "test_moe_small_m",
    "test_moe_pool_memory",
    "test_ptxas_gate",
)


def main() -> int:
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()
    for module in CPU_TEST_MODULES:
        suite.addTests(loader.loadTestsFromName(module))
    verbosity = 2 if "-v" in sys.argv else 1
    result = unittest.TextTestRunner(verbosity=verbosity).run(suite)
    return 0 if result.wasSuccessful() else 1


if __name__ == "__main__":
    raise SystemExit(main())
