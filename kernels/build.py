# SPDX-License-Identifier: Apache-2.0
"""Compile the kernels into vllm_fitq/_fitqk.so. Run it with the Python environment that has vLLM.

Needs nvcc of the CUDA version PyTorch was built with, and a C++ compiler that nvcc accepts.
Environment: CUDA_HOME (ignored if ./toolchain holds a CUDA toolkit; without either, what PyTorch finds), CC and CXX, FITQK_FLAGS (extra nvcc flags).
ptxas reporting is always on (`-Xptxas=-v`) and written to FITQK_PTXAS_OUT or
<plugin-root>/ptxas_report.json. The build is report-only by default; set
FITQK_PTXAS_GATE=1 for the strict gate, and FITQK_PTXAS_LIMITS=<path to a JSON
file> to use custom strict limits.
"""
import os, pathlib, shlex, shutil, subprocess, sys, sysconfig, tempfile

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
from verify_ptxas import annotate_result, check_log, report_path, strict_gate_enabled, write_report

env = dict(os.environ, TORCH_CUDA_ARCH_LIST="8.0", CUDA_VISIBLE_DEVICES="")
if (ROOT / "toolchain/bin/nvcc").exists():
    env["CUDA_HOME"] = str(ROOT / "toolchain")
if "CUDA_HOME" in env:
    env["PATH"] = f"{env['CUDA_HOME']}/bin:{env['PATH']}"
env["PATH"] = f"{pathlib.Path(sys.executable).parent}:{env['PATH']}"  # ninja, if installed there

wheels = pathlib.Path(sysconfig.get_paths()["purelib"]) / "nvidia/cu13/include"  # headers from NVIDIA's pip packages
include = [str(wheels)] if wheels.is_dir() else []
strict_ptxas = strict_gate_enabled(env.get("FITQK_PTXAS_GATE"))
verbose = ["-Xptxas=-v"]
flags = {"cxx": ["-O3", "-std=c++20"], "nvcc": ["-O3", "-std=c++20", *verbose, *shlex.split(env.get("FITQK_FLAGS", ""))]}

with tempfile.TemporaryDirectory(prefix="fitqk_") as tmp:
    tmp = pathlib.Path(tmp)
    for pattern in ("*.cu", "*.cuh", "*.cpp", "*.h"):
        for f in HERE.glob(pattern):
            shutil.copy2(f, tmp)
    sources = sorted(f.name for f in tmp.iterdir() if f.suffix in (".cu", ".cpp"))
    (tmp / "setup.py").write_text(
        "from setuptools import setup\n"
        "from torch.utils.cpp_extension import BuildExtension, CUDAExtension\n"
        f"setup(name='_fitqk', cmdclass={{'build_ext': BuildExtension}}, ext_modules=[CUDAExtension('_fitqk', {sources!r}, "
        f"include_dirs={include!r}, extra_compile_args={flags!r})])\n")
    proc = subprocess.run(
        [sys.executable, "setup.py", "build_ext", "--inplace"],
        cwd=tmp, env=env, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
    )
    print(proc.stdout, end="")
    if proc.returncode:
        raise subprocess.CalledProcessError(proc.returncode, proc.args)
    limits = None
    limits_path = env.get("FITQK_PTXAS_LIMITS")
    if limits_path:
        import json
        limits = json.loads(pathlib.Path(limits_path).read_text())
    result = check_log(proc.stdout, limits)
    annotate_result(result, strict=strict_ptxas,
                    limits_source=limits_path or "DEFAULT_LIMITS")
    out_path = report_path(env, ROOT)
    result["json_out"] = str(out_path)
    write_report(result, out_path)
    for family, row in result["families"].items():
        print(f"ptxas {family}: kernels={row['kernels']} max_registers={row['max_registers']} max_spill_bytes={row['max_spill_bytes']}")
    findings = len(result["failures"])
    if strict_ptxas:
        if result["pass"]:
            print(f"ptxas strict gate PASS ({result['kernels']} kernels)")
        else:
            print(f"ptxas strict gate FAIL ({result['kernels']} kernels, {findings} findings)")
            for failure in result["failures"]:
                print(f"ptxas gate FAIL {failure['family']}: {failure['function']}: {failure['reason']}")
        print(f"ptxas report JSON: {out_path}")
        if not result["pass"]:
            raise RuntimeError("ptxas strict gate failed (FITQK_PTXAS_GATE=1); fix/accept the findings or leave the gate report-only")
    else:
        print(f"ptxas report-only: {result['kernels']} kernels, {findings} strict-criteria findings "
              f"(not enforced; FITQK_PTXAS_GATE=1 to enforce)")
        for failure in result["failures"]:
            print(f"ptxas report {failure['family']}: {failure['function']}: {failure['reason']}")
        print(f"ptxas report JSON: {out_path}")
    target = ROOT / "vllm_fitq/_fitqk.so"
    shutil.copy2(next(tmp.glob("_fitqk*.so")), target.with_suffix(".so.new"))
    os.replace(target.with_suffix(".so.new"), target)  # a running server keeps the old file
print("built", target)
