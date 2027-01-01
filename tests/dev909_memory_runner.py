# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 vllm-fitq-a100 contributors
"""Run the real-dev909 tests from a zip archive read on standard input.

This is used over SSH when the target host already has a suitable vLLM
environment but the source tree is not checked out there.  No archive member
is extracted and no bytecode is written.  The archive must contain
``vllm_fitq`` and the test modules below at its root or under ``tests/``.
"""
from __future__ import annotations

import hashlib
import importlib.abc
import importlib.util
import io
import sys
import unittest
import zipfile

TEST_MODULES = ("test_dev909_integration", "test_fitq1_dynamic", "test_ds_kv")


def install_archive(data: bytes) -> str:
    """Install an in-memory importer for the plugin and its integration tests."""
    archive = zipfile.ZipFile(io.BytesIO(data))
    names = set(archive.namelist())

    class Loader(importlib.abc.Loader):
        def __init__(self, fullname: str, member: str):
            self.fullname, self.member = fullname, member

        def create_module(self, spec):
            return None

        def get_filename(self, fullname=None):
            return self.member

        def get_source(self, fullname=None):
            return archive.read(self.member).decode("utf-8")

        def exec_module(self, module):
            source = archive.read(self.member)
            filename = f"<fitq-archive>/{self.member}"
            module.__file__ = filename
            exec(compile(source, filename, "exec"), module.__dict__)

    class Finder(importlib.abc.MetaPathFinder):
        def find_spec(self, fullname, path=None, target=None):
            if fullname not in TEST_MODULES and fullname != "vllm_fitq" and not fullname.startswith("vllm_fitq."):
                return None
            stem = fullname.replace(".", "/")
            package = f"{stem}/__init__.py"
            module = next((candidate for candidate in (f"{stem}.py", f"tests/{stem}.py") if candidate in names), None)
            if package in names:
                loader = Loader(fullname, package)
                return importlib.util.spec_from_loader(
                    fullname, loader, origin=f"<fitq-archive>/{package}", is_package=True
                )
            if module is not None:
                loader = Loader(fullname, module)
                return importlib.util.spec_from_loader(
                    fullname, loader, origin=f"<fitq-archive>/{module}", is_package=False
                )
            return None

    sys.meta_path.insert(0, Finder())
    return hashlib.sha256(data).hexdigest()


def main() -> None:
    data = sys.stdin.buffer.read()
    digest = install_archive(data)
    print(f"FITQ_ARCHIVE_SHA256 {digest}", flush=True)
    suite = unittest.TestSuite()
    for module in TEST_MODULES:
        suite.addTests(unittest.defaultTestLoader.loadTestsFromName(module))
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    print(
        f"REAL_DEV909 run={result.testsRun} failures={len(result.failures)} "
        f"errors={len(result.errors)} skipped={len(result.skipped)}",
        flush=True,
    )
    raise SystemExit(0 if result.wasSuccessful() else 1)


if __name__ == "__main__":
    main()
