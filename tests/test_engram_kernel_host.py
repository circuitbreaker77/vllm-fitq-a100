# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 vllm-fitq-a100 contributors
"""Compile and run the host-only C++ Engram store contract test.

``kernels/engram_store.h`` contains the row-cache/LRU/resident-scale/dedupe/
parallel-pread logic without ATen or CUDA includes, so a normal CPU C++
compiler can exercise the exact implementation used by ``engram_rows.cpp``.
The extension-dependent GPU checks remain separate L3 tests.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class TestEngramStoreHost(unittest.TestCase):
    def test_host_cpp_store_contract(self) -> None:
        cxx = os.environ.get("CXX") or shutil.which("clang++") or shutil.which("g++") or shutil.which("c++")
        if not cxx:
            self.skipTest("no C++ compiler available")
        source = ROOT / "tests" / "engram_store_test.cpp"
        include = ROOT / "kernels"
        with tempfile.TemporaryDirectory(prefix="fitq_engram_host_") as td:
            exe = Path(td) / "engram_store_test"
            build = subprocess.run(
                [cxx, "-std=c++20", "-O2", "-pthread", "-I", str(include), str(source), "-o", str(exe)],
                capture_output=True,
                text=True,
                timeout=120,
            )
            self.assertEqual(build.returncode, 0, build.stderr)
            run = subprocess.run([str(exe)], capture_output=True, text=True, timeout=60)
            self.assertEqual(run.returncode, 0, run.stderr)
            self.assertIn("engram_store_test: PASS", run.stdout)


if __name__ == "__main__":
    unittest.main()
