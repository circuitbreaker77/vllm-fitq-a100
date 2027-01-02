# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 vllm-fitq-a100 contributors
"""Compile the kernels into vllm_fitq/_fitqk.so. Run it with the Python environment that has vLLM.

Needs nvcc of the CUDA version PyTorch was built with, and a C++ compiler that nvcc accepts.
Environment: CUDA_HOME (ignored if ./toolchain holds a CUDA toolkit; without either, what PyTorch finds), CC and CXX, FITQK_FLAGS (extra nvcc flags).
ptxas reporting is always on (`-Xptxas=-v`) and written to FITQK_PTXAS_OUT or
<plugin-root>/ptxas_report.json. The report is informational and never fails
the build.
"""
import os, pathlib, shlex, shutil, subprocess, sys, sysconfig, tempfile

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
from verify_ptxas import check_log, print_summary, report_path, run_and_tee, write_report

env = dict(os.environ, TORCH_CUDA_ARCH_LIST="8.0", CUDA_VISIBLE_DEVICES="")
if (ROOT / "toolchain/bin/nvcc").exists():
    env["CUDA_HOME"] = str(ROOT / "toolchain")
if "CUDA_HOME" in env:
    env["PATH"] = f"{env['CUDA_HOME']}/bin:{env['PATH']}"
env["PATH"] = f"{pathlib.Path(sys.executable).parent}:{env['PATH']}"  # ninja, if installed there

wheels = pathlib.Path(sysconfig.get_paths()["purelib"]) / "nvidia/cu13/include"  # headers from NVIDIA's pip packages
include = [str(wheels)] if wheels.is_dir() else []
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
    cmd = [sys.executable, "setup.py", "build_ext", "--inplace"]
    returncode, log = run_and_tee(cmd, cwd=tmp, env=env)  # compiler output appears as it is produced
    if returncode:
        raise subprocess.CalledProcessError(returncode, cmd)
    result = check_log(log)
    out_path = report_path(env, ROOT)
    result["json_out"] = str(out_path)
    write_report(result, out_path)
    print_summary(result)
    print(f"ptxas report JSON: {out_path}")
    target = ROOT / "vllm_fitq/_fitqk.so"
    shutil.copy2(next(tmp.glob("_fitqk*.so")), target.with_suffix(".so.new"))
    os.replace(target.with_suffix(".so.new"), target)  # a running server keeps the old file
print("built", target)
