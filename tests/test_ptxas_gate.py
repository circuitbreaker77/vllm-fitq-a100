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
    DEFAULT_LIMITS,
    annotate_result,
    check_log,
    family_of,
    main,
    parse_log,
    report_path,
    run_and_tee,
    strict_gate_enabled,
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


LIMITS = {
    "max_spill_bytes": 0,
    "global_max_registers": 255,
    "required_families": ["multiply_experts", "activate", "route"],
    "family_register_ceilings": {"multiply_experts": 128},
}


class TestPtxasGate(unittest.TestCase):
    def test_parse_and_pass_clean_log(self) -> None:
        text = log(
            ("_Z16multiply_expertsILi8ELb0EEvN3foo5PairsENS0_7ProductE", 128, 0, 0),
            ("_Z8activateILi32ELb0EEvN3foo5PairsENS0_7ProductENS0_10ActivationEPKNS0_9ExpertMatEPKfPKiPKhPfPi", 96, 0, 0),
            ("_Z5routeN3foo5PairsE", 64, 0, 0),
        )
        result = check_log(text, LIMITS)
        self.assertTrue(result["pass"], result["failures"])
        self.assertEqual(result["kernels"], 3)
        records = {r["family"]: r for r in result["records"]}
        self.assertEqual(records["multiply_experts"]["registers"], 128)
        self.assertEqual(records["activate"]["registers"], 96)
        self.assertEqual(records["route"]["registers"], 64)
        self.assertEqual(result["families"]["multiply_experts"]["kernels"], 1)

    def test_spill_is_a_strict_criteria_finding(self) -> None:
        text = log(
            ("_Z16multiply_expertsILi8ELb0EEv", 128, 0, 0),
            ("_Z8activateILi32ELb0EEv", 96, 4, 0),
            ("_Z5route", 64, 0, 0),
        )
        result = check_log(text, LIMITS)
        self.assertFalse(result["pass"])
        self.assertTrue(any("spills" in f["reason"] for f in result["failures"]))

    def test_register_ceiling_is_a_strict_criteria_finding(self) -> None:
        text = log(
            ("_Z16multiply_expertsILi8ELb0EEv", 129, 0, 0),
            ("_Z8activateILi32ELb0EEv", 96, 0, 0),
            ("_Z5route", 64, 0, 0),
        )
        result = check_log(text, LIMITS)
        self.assertFalse(result["pass"])
        self.assertTrue(any("ceiling 128" in f["reason"] for f in result["failures"]))

    def test_required_family_missing_and_empty_log_fail(self) -> None:
        result = check_log(log(("_Z5route", 64, 0, 0)), LIMITS)
        self.assertFalse(result["pass"])
        self.assertEqual(
            {f["family"] for f in result["failures"]},
            {"multiply_experts", "activate"},
        )
        empty = check_log("", LIMITS)
        self.assertFalse(empty["pass"])
        self.assertEqual(empty["kernels"], 0)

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

    def test_family_classification_and_default_limits(self) -> None:
        self.assertEqual(family_of("_Z16multiply_expertsILi8E"), "multiply_experts")
        self.assertEqual(family_of("_Z8activateILi32E"), "activate")
        self.assertEqual(family_of("_Z9something"), "other")
        self.assertEqual(DEFAULT_LIMITS["family_register_ceilings"]["multiply_experts"], 128)
        self.assertEqual(DEFAULT_LIMITS["max_spill_bytes"], 0)

    def test_strict_gate_is_opt_in_by_default(self) -> None:
        for value in (None, "", "0", "false", "off", "report-only"):
            self.assertFalse(strict_gate_enabled(value), value)
        for value in ("1", "true", "yes", "on", "strict", " STRICT "):
            self.assertTrue(strict_gate_enabled(value), value)

    def test_report_path_defaults_to_root_and_honours_env(self) -> None:
        self.assertEqual(report_path({}, "/tmp/plugin"), Path("/tmp/plugin/ptxas_report.json"))
        self.assertEqual(report_path({"FITQK_PTXAS_OUT": "/tmp/out.json"}, "/tmp/plugin"),
                         Path("/tmp/out.json"))

    def test_report_json_preserves_findings_in_report_only_mode(self) -> None:
        text = log(
            ("_Z16multiply_expertsILi8ELb0EEv", 128, 0, 0),
            ("_Z8activateILi32ELb0EEv", 96, 4, 0),
            ("_Z5route", 64, 0, 0),
            ("_Z5attend_block", 80, 16, 16),
        )
        result = annotate_result(check_log(text, LIMITS), strict=False,
                                 limits_source="DEFAULT_LIMITS")
        self.assertEqual(result["mode"], "report-only")
        self.assertFalse(result["enforced"])
        self.assertFalse(result["pass"])
        self.assertEqual(len(result["failures"]), 2)
        with tempfile.TemporaryDirectory() as tmp:
            out = write_report(result, Path(tmp) / "sub" / "ptxas.json")
            data = json.loads(out.read_text())
        self.assertEqual(data["mode"], "report-only")
        self.assertFalse(data["enforced"])
        self.assertFalse(data["pass"])
        self.assertEqual(data["kernels"], 4)
        self.assertEqual(len(data["failures"]), 2)
        by_family = {r["family"]: r for r in data["records"]}
        self.assertEqual(by_family["activate"]["spill_stores"], 4)
        self.assertEqual(by_family["other"]["spill_loads"], 16)

    def test_cli_is_report_only_by_default_and_strict_opt_in(self) -> None:
        text = log(
            ("_Z16multiply_expertsILi8ELb0EEv", 128, 0, 0),
            ("_Z8activateILi32ELb0EEv", 96, 4, 0),
            ("_Z5route", 64, 0, 0),
        )
        with tempfile.TemporaryDirectory() as tmp:
            log_path = Path(tmp) / "build.log"
            log_path.write_text(text)
            out_path = Path(tmp) / "ptxas.json"
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = main([str(log_path), "--json-out", str(out_path)])
            self.assertEqual(rc, 0)
            self.assertIn("ptxas report-only", buf.getvalue())
            self.assertIn("not enforced", buf.getvalue())
            data = json.loads(out_path.read_text())
            self.assertEqual(data["mode"], "report-only")
            self.assertFalse(data["enforced"])
            self.assertFalse(data["pass"])
            self.assertEqual(len(data["failures"]), 1)

            strict_out = Path(tmp) / "ptxas-strict.json"
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = main([str(log_path), "--strict", "--json-out", str(strict_out)])
            self.assertEqual(rc, 1)
            self.assertIn("ptxas strict gate: FAIL", buf.getvalue())
            strict_data = json.loads(strict_out.read_text())
            self.assertEqual(strict_data["mode"], "strict")
            self.assertTrue(strict_data["enforced"])

    def test_run_and_tee_echoes_merged_output_and_keeps_it(self) -> None:
        cmd = [sys.executable, "-c",
               "import sys; print('out-1', flush=True); sys.stderr.write('err-1\\n'); print('last, no newline', end=''); sys.exit(3)"]
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc, log = run_and_tee(cmd)
        self.assertEqual(rc, 3)
        self.assertEqual(log, "out-1\nerr-1\nlast, no newline")
        self.assertEqual(buf.getvalue(), log)

    def test_cli_report_only_does_not_fail_empty_log_but_strict_does(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            log_path = Path(tmp) / "empty.log"
            log_path.write_text("")
            with redirect_stdout(io.StringIO()):
                rc = main([str(log_path)])
            self.assertEqual(rc, 0)
            with redirect_stdout(io.StringIO()):
                rc = main([str(log_path), "--strict"])
            self.assertEqual(rc, 1)


if __name__ == "__main__":
    unittest.main()
