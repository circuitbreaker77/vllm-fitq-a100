# SPDX-License-Identifier: Apache-2.0
"""Parse nvcc/ptxas -Xptxas=-v output and report register use and spills.

No nvcc or torch import: build.py calls run_and_tee() to run the compiler with
live output, then check_log() on the captured log; CPU tests can exercise the
parser with saved or synthetic ptxas logs.

The build records the parsed report (`ptxas_report.json` by default) and is
report-only by default: strict-criteria findings do not fail the build. Opt in
to the strict gate with FITQK_PTXAS_GATE=1; the CLI mirrors this default and
takes --strict. `pass` in the JSON is always the strict-criteria verdict, so a
report-only build still preserves the FAIL finding.

Usage:
  python kernels/verify_ptxas.py LOG [--limits LIMITS.json]
                                [--json-out FILE] [--strict]
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEFAULT_LIMITS = {
    "max_spill_bytes": 0,
    "global_max_registers": 255,
    "required_families": ["multiply_experts", "activate", "route"],
    "family_register_ceilings": {"multiply_experts": 128},
}
STRICT_VALUES = {"1", "true", "yes", "on", "strict"}
DEFAULT_REPORT_NAME = "ptxas_report.json"

FAMILY_PATTERNS = (
    ("multiply_experts", "multiply_experts"),
    ("activate", "activate"),
    ("route", "route"),
    ("combine", "combine"),
    ("add_up", "add_up"),
    ("convert", "convert"),
    ("wide", "wide"),
    ("multiply", "multiply"),
    ("low_rank", "low_rank"),
    ("store_v4", "store_v4"),
)

COMPILING = re.compile(r"Compiling entry function ['\"]?([^'\"]+)['\"]? for")
PROPERTIES = re.compile(r"Function properties for ['\"]?([^'\"]+)['\"]?")
SPILLS = re.compile(
    r"(\d+)\s+bytes stack frame,\s*(\d+)\s+bytes spill stores,\s*(\d+)\s+bytes spill loads"
)
REGISTERS = re.compile(r"Used\s+(\d+)\s+registers")


def strict_gate_enabled(value: str | None) -> bool:
    """FITQK_PTXAS_GATE is opt-in; unset/0/report-only stays report-only."""
    return (value or "").strip().lower() in STRICT_VALUES


def report_path(env: dict[str, str], root: str | os.PathLike[str]) -> Path:
    """Report path from FITQK_PTXAS_OUT, or <plugin-root>/ptxas_report.json."""
    return Path(env.get("FITQK_PTXAS_OUT") or Path(root) / DEFAULT_REPORT_NAME)


def run_and_tee(cmd: list[str], cwd=None, env=None) -> tuple[int, str]:
    """Run `cmd` with stdout and stderr merged, echo each line as it arrives, and
    return ``(returncode, full_log)``. A multi-minute CUDA build stays visible
    while the ptxas parser still gets the whole log."""
    proc = subprocess.Popen(cmd, cwd=cwd, env=env, text=True, bufsize=1,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    lines: list[str] = []
    assert proc.stdout is not None
    for line in proc.stdout:
        lines.append(line)
        print(line, end="", flush=True)
    proc.stdout.close()
    return proc.wait(), "".join(lines)


def family_of(name: str) -> str:
    for family, needle in FAMILY_PATTERNS:
        if needle in name:
            return family
    return "other"


def parse_log(text: str) -> list[dict]:
    """Return one merged record per ptxas entry function.

    Duplicate appearances of a function name keep the worst register and spill
    counts so a later clean line cannot hide an earlier violation.
    """
    records: dict[str, dict] = {}
    current: str | None = None

    def entry(name: str) -> dict:
        row = records.get(name)
        if row is None:
            row = {
                "function": name,
                "family": family_of(name),
                "registers": None,
                "stack_bytes": 0,
                "spill_stores": 0,
                "spill_loads": 0,
            }
            records[name] = row
        return row

    for line in text.splitlines():
        m = COMPILING.search(line)
        if m:
            current = m.group(1)
            entry(current)
            continue
        m = PROPERTIES.search(line)
        if m:
            current = m.group(1)
            entry(current)
            continue
        m = SPILLS.search(line)
        if m:
            if current is None:
                continue
            row = entry(current)
            row["stack_bytes"] = max(row["stack_bytes"], int(m.group(1)))
            row["spill_stores"] = max(row["spill_stores"], int(m.group(2)))
            row["spill_loads"] = max(row["spill_loads"], int(m.group(3)))
            continue
        m = REGISTERS.search(line)
        if m:
            if current is None:
                continue
            row = entry(current)
            regs = int(m.group(1))
            row["registers"] = max(row["registers"] or 0, regs)
    return [records[k] for k in sorted(records)]


def check_records(records: list[dict], limits: dict) -> dict:
    """Evaluate strict-criteria findings against limits (does not decide gating)."""
    failures: list[dict] = []
    max_spill = int(limits.get("max_spill_bytes", 0))
    global_max = limits.get("global_max_registers")
    ceilings = limits.get("family_register_ceilings", {})
    for row in records:
        spill = row["spill_stores"] + row["spill_loads"]
        if spill > max_spill:
            failures.append({
                "function": row["function"], "family": row["family"],
                "reason": f"spills {spill} bytes > {max_spill}",
            })
        regs = row["registers"]
        if regs is None:
            failures.append({
                "function": row["function"], "family": row["family"],
                "reason": "no register count parsed",
            })
        elif global_max is not None and regs > int(global_max):
            failures.append({
                "function": row["function"], "family": row["family"],
                "reason": f"registers {regs} > global {global_max}",
            })
        elif row["family"] in ceilings and regs > int(ceilings[row["family"]]):
            failures.append({
                "function": row["function"], "family": row["family"],
                "reason": f"registers {regs} > {row['family']} ceiling {ceilings[row['family']]}",
            })
    present = {row["family"] for row in records}
    for family in limits.get("required_families", []):
        if family not in present:
            failures.append({
                "function": None, "family": family,
                "reason": "required kernel family missing from ptxas log",
            })
    summary: dict[str, dict] = {}
    for row in records:
        fam = summary.setdefault(row["family"], {
            "kernels": 0, "max_registers": 0, "max_spill_bytes": 0,
        })
        fam["kernels"] += 1
        fam["max_registers"] = max(fam["max_registers"], row["registers"] or 0)
        fam["max_spill_bytes"] = max(
            fam["max_spill_bytes"], row["spill_stores"] + row["spill_loads"]
        )
    return {
        "pass": not failures,
        "kernels": len(records),
        "families": summary,
        "failures": failures,
        "records": records,
    }


def check_log(text: str, limits: dict | None = None) -> dict:
    if limits is None:
        limits = DEFAULT_LIMITS
    records = parse_log(text)
    if not records:
        return {
            "pass": False, "kernels": 0, "families": {},
            "failures": [{"function": None, "family": None,
                          "reason": "no ptxas kernel records found (is -Xptxas=-v enabled?)"}],
            "records": [],
        }
    return check_records(records, limits)


def annotate_result(result: dict, *, strict: bool, limits_source: str) -> dict:
    """Add mode/enforcement metadata without changing the strict-criteria fields."""
    result["mode"] = "strict" if strict else "report-only"
    result["enforced"] = strict
    result["limits_source"] = limits_source
    return result


def write_report(result: dict, path: str | os.PathLike[str]) -> Path:
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2) + "\n")
    return out_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("log", nargs="?", help="ptxas log file (default: stdin)")
    parser.add_argument("--limits", help="optional JSON limits override")
    parser.add_argument("--json-out")
    parser.add_argument("--strict", action="store_true",
                        help="fail (exit 1) on strict-criteria findings; default is report-only")
    args = parser.parse_args(argv)
    text = Path(args.log).read_text() if args.log else sys.stdin.read()
    limits = json.loads(Path(args.limits).read_text()) if args.limits else DEFAULT_LIMITS
    result = check_log(text, limits)
    annotate_result(result, strict=args.strict,
                    limits_source=str(args.limits) if args.limits else "DEFAULT_LIMITS")
    if args.json_out:
        write_report(result, args.json_out)
        result["json_out"] = str(args.json_out)
    for fam, row in result["families"].items():
        print(
            f"{fam}: kernels={row['kernels']} max_registers={row['max_registers']} "
            f"max_spill_bytes={row['max_spill_bytes']}"
        )
    findings = len(result["failures"])
    if args.strict:
        print(f"ptxas strict gate: {'PASS' if result['pass'] else 'FAIL'} "
              f"({result['kernels']} kernels, {findings} findings)")
        for failure in result["failures"]:
            print(f"  FAIL {failure['family']}: {failure['function']}: {failure['reason']}")
        return 0 if result["pass"] else 1
    print(f"ptxas report-only: {result['kernels']} kernels, {findings} strict-criteria "
          f"findings (not enforced; use --strict or FITQK_PTXAS_GATE=1 to gate)")
    for failure in result["failures"]:
        print(f"  REPORT {failure['family']}: {failure['function']}: {failure['reason']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
