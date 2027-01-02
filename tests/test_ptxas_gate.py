# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 vllm-fitq-a100 contributors
"""CPU tests for kernels/verify_ptxas.py (no CUDA compiler needed)."""
from __future__ import annotations

import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "kernels"))

from verify_ptxas import (  # noqa: E402
    MAX_REGISTERS,
    MAX_SPILL_BYTES,
    REGISTER_CEILINGS,
    check_log,
    family_of,
    main,
    parse_log,
    report_path,
    run_and_tee,
    write_report,
)


def log(*blocks: tuple[str, int, int, int]) -> str:
    """Build a ptxas-like log: (mangled name, registers, spill stores, spill loads)."""
    lines = []
    for name, regs, stores, loads in blocks:
        lines.append(f"ptxas info    : Compiling entry function '{name}' for 'sm_80'")
        lines.append(f"ptxas info    : Function properties for '{name}'")
        lines.append(f"    0 bytes stack frame, {stores} bytes spill stores, {loads} bytes spill loads")
        lines.append(f"ptxas info    : Used {regs} registers, used 0 barriers, 49152 bytes smem, 328 bytes cmem[0]")
    return "\n".join(lines) + "\n"


class TestPtxasReport(unittest.TestCase):
    def test_parse_clean_log(self) -> None:
        text = log(
            ("_Z16multiply_expertsILi8ELb0EEvN3foo5PairsENS0_7ProductE", 128, 0, 0),
            ("_Z8activateILi32ELb0EEvN3foo5PairsENS0_7ProductENS0_10ActivationEPKNS0_9ExpertMatEPKfPKiPKhPfPi", 96, 0, 0),
            ("_Z5routeN3foo5PairsE", 64, 0, 0),
        )
        result = check_log(text)
        self.assertTrue(result["pass"], result["findings"])
        self.assertEqual(result["kernels"], 3)
        self.assertEqual(result["findings"], [])
        records = {r["family"]: r for r in result["records"]}
        self.assertEqual(records["multiply_experts"]["registers"], 128)
        self.assertEqual(records["activate"]["registers"], 96)
        self.assertEqual(records["route"]["registers"], 64)
        self.assertEqual(result["families"]["multiply_experts"]["kernels"], 1)

    def test_spill_and_register_findings(self) -> None:
        text = log(
            ("_Z16multiply_expertsILi8ELb0EEv", 129, 16, 0),
            ("_Z8activateILi32ELb0EEv", 96, 4, 0),
            ("_Z5route", 300, 0, 0),
        )
        result = check_log(text)
        self.assertFalse(result["pass"])
        reasons = [f["reason"] for f in result["findings"]]
        self.assertTrue(any("spills 16 bytes" in r for r in reasons), reasons)
        self.assertTrue(any("spills 4 bytes" in r for r in reasons), reasons)
        self.assertTrue(any("ceiling 128" in r for r in reasons), reasons)
        self.assertTrue(any("registers 300 > 255" in r for r in reasons), reasons)
        self.assertEqual(MAX_SPILL_BYTES, 0)
        self.assertEqual(MAX_REGISTERS, 255)
        self.assertEqual(REGISTER_CEILINGS["multiply_experts"], 128)

    def test_empty_log_is_a_finding_not_a_crash(self) -> None:
        result = check_log("")
        self.assertFalse(result["pass"])
        self.assertEqual(result["kernels"], 0)
        self.assertTrue(result["findings"])

    def test_duplicate_function_keeps_worst_metrics(self) -> None:
        text = log(
            ("_Z16multiply_expertsILi8ELb0EEv", 128, 0, 0),
            ("_Z8activateILi32ELb0EEv", 96, 0, 0),
            ("_Z5route", 64, 0, 0),
            ("_Z16multiply_expertsILi8ELb0EEv", 120, 0, 0),
        )
        records = parse_log(text)
        mult = [r for r in records if r["family"] == "multiply_experts"]
        self.assertEqual(len(mult), 1)
        self.assertEqual(mult[0]["registers"], 128)

    def test_family_classification(self) -> None:
        self.assertEqual(family_of("_Z16multiply_expertsILi8E"), "multiply_experts")
        self.assertEqual(family_of("_Z16multiply_experts_smallILi8E"), "multiply_experts")
        self.assertEqual(family_of("_Z8activateILi32E"), "activate")
        self.assertEqual(family_of("_Z9something"), "other")

    def test_report_path_defaults_to_root_and_honours_env(self) -> None:
        self.assertEqual(report_path({}, "/tmp/plugin"), Path("/tmp/plugin/ptxas_report.json"))
        self.assertEqual(report_path({"FITQK_PTXAS_OUT": "/tmp/out.json"}, "/tmp/plugin"),
                         Path("/tmp/out.json"))

    def test_report_json_keeps_findings(self) -> None:
        text = log(
            ("_Z16multiply_expertsILi8ELb0EEv", 128, 0, 0),
            ("_Z8activateILi32ELb0EEv", 96, 4, 0),
            ("_Z5route", 64, 0, 0),
            ("_Z5attend_block", 80, 16, 16),
        )
        result = check_log(text)
        self.assertFalse(result["pass"])
        self.assertEqual(len(result["findings"]), 2)
        with tempfile.TemporaryDirectory() as tmp:
            out = write_report(result, Path(tmp) / "sub" / "ptxas.json")
            data = json.loads(out.read_text())
        self.assertFalse(data["pass"])
        self.assertEqual(data["kernels"], 4)
        self.assertEqual(len(data["findings"]), 2)
        by_family = {r["family"]: r for r in data["records"]}
        self.assertEqual(by_family["activate"]["spill_stores"], 4)
        self.assertEqual(by_family["other"]["spill_loads"], 16)

    def test_run_and_tee_echoes_merged_output_and_keeps_it(self) -> None:
        cmd = [sys.executable, "-c",
               "import sys; print('out-1', flush=True); sys.stderr.write('err-1\\n'); print('last, no newline', end=''); sys.exit(3)"]
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc, log_text = run_and_tee(cmd)
        self.assertEqual(rc, 3)
        self.assertEqual(log_text, "out-1\nerr-1\nlast, no newline")
        self.assertEqual(buf.getvalue(), log_text)

    def test_cli_reports_and_always_exits_zero(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            log_path = Path(tmp) / "build.log"
            log_path.write_text(log(
                ("_Z16multiply_expertsILi8ELb0EEv", 128, 0, 0),
                ("_Z8activateILi32ELb0EEv", 96, 4, 0),
                ("_Z5route", 64, 0, 0),
            ))
            out_path = Path(tmp) / "ptxas.json"
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = main([str(log_path), "--json-out", str(out_path)])
            self.assertEqual(rc, 0)
            self.assertIn("ptxas report: 3 kernels, 1 finding(s)", buf.getvalue())
            self.assertIn("informational", buf.getvalue())
            data = json.loads(out_path.read_text())
            self.assertFalse(data["pass"])
            self.assertEqual(len(data["findings"]), 1)
            empty = Path(tmp) / "empty.log"
            empty.write_text("")
            with redirect_stdout(io.StringIO()):
                self.assertEqual(main([str(empty)]), 0)


if __name__ == "__main__":
    unittest.main()
