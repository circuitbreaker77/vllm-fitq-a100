# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 vllm-fitq-a100 contributors
"""Parse nvcc/ptxas -Xptxas=-v output and report register use and spills.

No nvcc or torch import: build.py calls run_and_tee() to run the compiler with
live output, then check_log() on the captured log; CPU tests can exercise the
parser with saved or synthetic ptxas logs. The report is informational: it lists
kernels that spill or exceed the register ceilings and never fails the build.
The build-time ptxas check follows the idea of verify_ext.py in
mattbelli/ds41-flash-3x80gb (Apache-2.0 kernel subtree); this report-only
parser and summary are an independent implementation.

Usage:
  python kernels/verify_ptxas.py LOG [--json-out FILE]
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path

DEFAULT_REPORT_NAME = "ptxas_report.json"

# Findings are reported against these criteria; they do not fail the build.
MAX_SPILL_BYTES = 0
MAX_REGISTERS = 255
REGISTER_CEILINGS = {"multiply_experts": 128}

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


def check_records(records: list[dict]) -> dict:
    """Per-kernel findings against the criteria above, plus a per-family summary."""
    findings: list[dict] = []
    for row in records:
        spill = row["spill_stores"] + row["spill_loads"]
        if spill > MAX_SPILL_BYTES:
            findings.append({
                "function": row["function"], "family": row["family"],
                "reason": f"spills {spill} bytes > {MAX_SPILL_BYTES}",
            })
        regs = row["registers"]
        if regs is None:
            findings.append({
                "function": row["function"], "family": row["family"],
                "reason": "no register count parsed",
            })
        elif regs > MAX_REGISTERS:
            findings.append({
                "function": row["function"], "family": row["family"],
                "reason": f"registers {regs} > {MAX_REGISTERS}",
            })
        elif regs > REGISTER_CEILINGS.get(row["family"], MAX_REGISTERS):
            findings.append({
                "function": row["function"], "family": row["family"],
                "reason": f"registers {regs} > {row['family']} ceiling {REGISTER_CEILINGS[row['family']]}",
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
        "ok": not findings,
        "kernels": len(records),
        "families": summary,
        "findings": findings,
        "records": records,
    }


def check_log(text: str) -> dict:
    records = parse_log(text)
    if not records:
        return {
            "ok": False, "kernels": 0, "families": {},
            "findings": [{"function": None, "family": None,
                          "reason": "no ptxas kernel records found (is -Xptxas=-v enabled?)"}],
            "records": [],
        }
    return check_records(records)


def write_report(result: dict, path: str | os.PathLike[str]) -> Path:
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2) + "\n")
    return out_path


def print_summary(result: dict) -> None:
    for family, row in result["families"].items():
        print(f"ptxas {family}: kernels={row['kernels']} max_registers={row['max_registers']} max_spill_bytes={row['max_spill_bytes']}")
    findings = result["findings"]
    print(f"ptxas report: {result['kernels']} kernels, {len(findings)} finding(s) against the criteria "
          f"(informational; the build is not gated)")
    for finding in findings:
        print(f"ptxas finding {finding['family']}: {finding['function']}: {finding['reason']}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("log", nargs="?", help="ptxas log file (default: stdin)")
    parser.add_argument("--json-out")
    args = parser.parse_args(argv)
    text = Path(args.log).read_text() if args.log else sys.stdin.read()
    result = check_log(text)
    if args.json_out:
        write_report(result, args.json_out)
        result["json_out"] = str(args.json_out)
    print_summary(result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
