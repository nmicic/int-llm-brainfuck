#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Nenad Mićić
"""Exercise concurrent publication of one native BF8 cache entry."""

from __future__ import annotations

import argparse
import os
import re
import stat
import subprocess
import tempfile
from pathlib import Path


STATS = re.compile(
    rb"BF_STATS elapsed_seconds=[0-9]+(?:\.[0-9]+)? "
    rb"executed_opcodes=50001 max_cell=0\n"
)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runner", required=True, type=Path)
    parser.add_argument("--codegen", required=True, type=Path)
    parser.add_argument("--runtime", required=True, type=Path)
    parser.add_argument("--jobs", type=int, default=8)
    arguments = parser.parse_args()
    if arguments.jobs < 2:
        raise ValueError("jobs must be at least two")

    with tempfile.TemporaryDirectory(prefix="bfi-x86-concurrency-") as raw:
        root = Path(raw)
        program = root / "program.bf"
        program.write_bytes(b"[]\n" * 50_000 + b"+\n")
        invocations = root / "codegen-invocations"
        shim = root / "codegen-shim.py"
        shim.write_text(
            "#!/usr/bin/env python3\n"
            "import os, sys\n"
            "from pathlib import Path\n"
            f"with Path({str(invocations)!r}).open('ab') as stream:\n"
            "    stream.write(b'1\\n')\n"
            f"os.execv({str(arguments.codegen)!r}, "
            f"({str(arguments.codegen)!r}, *sys.argv[1:]))\n",
            encoding="ascii",
        )
        shim.chmod(0o700)
        cache = root / "cache"
        environment = os.environ.copy()
        environment.update(
            {
                "BF_X86_CODEGEN": str(shim),
                "BF_X86_RUNTIME_OBJECT": str(arguments.runtime),
                "BF_X86_CACHE": str(cache),
                "PYTHONDONTWRITEBYTECODE": "1",
            }
        )
        processes = [
            subprocess.Popen(
                (str(arguments.runner), "--stats", str(program)),
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                env=environment,
            )
            for _ in range(arguments.jobs)
        ]
        for index, process in enumerate(processes):
            stdout, stderr = process.communicate(timeout=180)
            if process.returncode != 0 or stdout != b"" or not STATS.fullmatch(
                stderr
            ):
                raise AssertionError(
                    f"worker {index} differs: status={process.returncode} "
                    f"stdout={stdout!r} stderr={stderr!r}"
                )

        if invocations.read_bytes() != b"1\n":
            raise AssertionError("concurrent cache miss compiled more than once")
        entries = list(cache.iterdir())
        executables = [
            entry for entry in entries if not entry.name.endswith(".lock")
        ]
        locks = [entry for entry in entries if entry.name.endswith(".lock")]
        if len(executables) != 1 or len(locks) != 1:
            raise AssertionError(f"unexpected cache contents: {entries!r}")
        cache_mode = stat.S_IMODE(cache.stat().st_mode)
        executable_mode = stat.S_IMODE(executables[0].stat().st_mode)
        if cache_mode != 0o700 or executable_mode != 0o700:
            raise AssertionError(
                f"unsafe modes: cache={cache_mode:o} executable={executable_mode:o}"
            )

        executables[0].chmod(0o755)
        unsafe_entry = subprocess.run(
            (str(arguments.runner), str(program)),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=environment,
            check=False,
            timeout=30,
        )
        if (
            unsafe_entry.returncode != 4
            or unsafe_entry.stdout != b""
            or not unsafe_entry.stderr.startswith(
                b"BF_ERROR io: native runner setup failed: "
                b"unsafe native cache entry:"
            )
        ):
            raise AssertionError(
                f"unsafe cache entry was accepted: {unsafe_entry!r}"
            )
        executables[0].chmod(0o700)

        quiet = subprocess.run(
            (str(arguments.runner), str(program)),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=environment,
            check=False,
            timeout=30,
        )
        if quiet.returncode != 0 or quiet.stdout != b"" or quiet.stderr != b"":
            raise AssertionError(f"non-stats invocation differs: {quiet!r}")

        unsafe_cache = root / "unsafe-cache"
        unsafe_cache.mkdir(mode=0o755)
        unsafe_cache.chmod(0o755)
        unsafe_environment = environment.copy()
        unsafe_environment["BF_X86_CACHE"] = str(unsafe_cache)
        unsafe_directory = subprocess.run(
            (str(arguments.runner), str(program)),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=unsafe_environment,
            check=False,
            timeout=30,
        )
        if (
            unsafe_directory.returncode != 4
            or unsafe_directory.stdout != b""
            or not unsafe_directory.stderr.startswith(
                b"BF_ERROR io: native runner setup failed: "
                b"native cache is not a private owned directory"
            )
        ):
            raise AssertionError(
                f"unsafe cache directory was accepted: {unsafe_directory!r}"
            )

    print(
        "BF_X86_CACHE_CONCURRENCY=PASS "
        f"jobs={arguments.jobs} codegen_invocations=1 "
        "cache_mode=0700 executable_mode=0700 unsafe_modes=rejected"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
