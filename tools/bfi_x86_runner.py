#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Nenad Mićić
"""Cached wrapper for the generic strict-BF8 Linux/x86-64 AOT runner."""

from __future__ import annotations

import hashlib
import fcntl
import os
import platform
import shlex
import stat
import subprocess
import sys
import tempfile
from pathlib import Path


BUILD_ROOT = Path(__file__).resolve().parent
CODEGEN = Path(
    os.environ.get("BF_X86_CODEGEN", BUILD_ROOT / "bfi_x86_codegen")
)
RUNTIME_OBJECT = Path(
    os.environ.get(
        "BF_X86_RUNTIME_OBJECT", BUILD_ROOT / "bfi_x86_runtime.o"
    )
)
BASELINE = Path(
    os.environ.get("BF_X86_BASELINE", BUILD_ROOT / "bfi")
)
CACHE_SCHEMA = b"strict-bf8-x86-cache-v3\0"


def usage() -> int:
    sys.stderr.write(
        "BF_ERROR usage: usage: bfi_x86 "
        "[--stats] [--no-opt] PROGRAM\n"
    )
    return 2


def digest_file(digest: "hashlib._Hash", path: Path) -> None:
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)


def file_identity(path: Path) -> tuple[int, int, int, int, int]:
    information = path.stat()
    if not stat.S_ISREG(information.st_mode):
        raise OSError(f"native dependency is not a regular file: {path}")
    return (
        information.st_dev,
        information.st_ino,
        information.st_size,
        information.st_mtime_ns,
        information.st_ctime_ns,
    )


def compiler_command() -> tuple[str, ...]:
    try:
        command = tuple(shlex.split(os.environ.get("CC", "cc")))
    except ValueError as error:
        raise OSError(f"invalid CC command: {error}") from error
    if not command:
        raise OSError("CC command is empty")
    return command


def cache_root() -> Path:
    configured = os.environ.get("BF_X86_CACHE")
    cache = (
        Path(configured)
        if configured
        else Path(tempfile.gettempdir()) / f"bfi-x86-v3-{os.getuid()}"
    )
    cache.mkdir(mode=0o700, parents=True, exist_ok=True)
    information = cache.lstat()
    if (
        not stat.S_ISDIR(information.st_mode)
        or information.st_uid != os.getuid()
        or stat.S_IMODE(information.st_mode) & 0o077
    ):
        raise OSError("native cache is not a private owned directory")
    return cache


def cached_executable(path: Path) -> bool:
    try:
        information = path.lstat()
    except FileNotFoundError:
        return False
    if (
        not stat.S_ISREG(information.st_mode)
        or information.st_uid != os.getuid()
        or stat.S_IMODE(information.st_mode) != 0o700
    ):
        raise OSError(f"unsafe native cache entry: {path}")
    return True


def compile_program(program: Path) -> tuple[Path | None, bytes, int]:
    dependencies = (CODEGEN, RUNTIME_OBJECT, program)
    identities = tuple(file_identity(path) for path in dependencies)
    compiler = compiler_command()
    digest = hashlib.sha256()
    digest.update(CACHE_SCHEMA)
    for argument in compiler:
        digest.update(os.fsencode(argument))
        digest.update(b"\0")
    for dependency in dependencies:
        digest_file(digest, dependency)
    if tuple(file_identity(path) for path in dependencies) != identities:
        raise OSError("native dependency changed while hashing")
    cache = cache_root()
    key = digest.hexdigest()
    executable = cache / key
    if cached_executable(executable):
        return executable, b"", 0

    flags = os.O_CREAT | os.O_RDWR | getattr(os, "O_CLOEXEC", 0)
    flags |= getattr(os, "O_NOFOLLOW", 0)
    descriptor = os.open(cache / f"{key}.lock", flags, 0o600)
    with os.fdopen(descriptor, "rb+", closefd=True) as lock:
        lock_information = os.fstat(lock.fileno())
        if (
            not stat.S_ISREG(lock_information.st_mode)
            or lock_information.st_uid != os.getuid()
            or stat.S_IMODE(lock_information.st_mode) & 0o077
        ):
            raise OSError("unsafe native cache lock")
        fcntl.flock(lock, fcntl.LOCK_EX)
        current = tuple(file_identity(path) for path in dependencies)
        if current != identities:
            raise OSError("native dependency changed while waiting for cache lock")
        if cached_executable(executable):
            return executable, b"", 0
        with tempfile.TemporaryDirectory(
            prefix="bfi-x86-build-", dir=cache
        ) as raw:
            build = Path(raw)
            assembly = build / "program.s"
            generated = subprocess.run(
                (str(CODEGEN), str(program), str(assembly)),
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                check=False,
            )
            if generated.returncode != 0:
                if generated.returncode > 0 and generated.stderr:
                    return None, generated.stderr, generated.returncode
                detail = b"BF_ERROR internal: native code generation failed\n"
                return None, detail + generated.stderr, 5
            current = tuple(file_identity(path) for path in dependencies)
            if current != identities:
                raise OSError("native dependency changed during code generation")
            candidate = build / "program"
            compiled = subprocess.run(
                (
                    *compiler,
                    str(assembly),
                    str(RUNTIME_OBJECT),
                    "-o",
                    str(candidate),
                ),
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                check=False,
            )
            if compiled.returncode != 0:
                detail = b"BF_ERROR internal: native assembly failed\n"
                return None, detail + compiled.stderr, 5
            current = tuple(file_identity(path) for path in dependencies)
            if current != identities:
                raise OSError("native dependency changed during assembly")
            candidate.chmod(0o700)
            os.replace(candidate, executable)
    return executable, b"", 0


def main() -> int:
    stats = False
    no_opt = False
    program: Path | None = None
    for argument in sys.argv[1:]:
        if argument == "--stats":
            stats = True
        elif argument == "--no-opt":
            no_opt = True
        elif argument.startswith("-") or program is not None:
            return usage()
        else:
            program = Path(argument)
    if program is None:
        return usage()
    if no_opt:
        command = [str(BASELINE), "--no-opt"]
        if stats:
            command.append("--stats")
        command.append(str(program))
        try:
            os.execv(command[0], command)
        except OSError as error:
            sys.stderr.write(
                f"BF_ERROR io: baseline runner execution failed: {error}\n"
            )
            return 4
        raise AssertionError("execv returned")

    machine = platform.machine().lower()
    if sys.platform != "linux" or machine not in {"x86_64", "amd64"}:
        sys.stderr.write(
            "BF_ERROR internal: native runner requires Linux x86-64\n"
        )
        return 5

    try:
        executable, diagnostic, status = compile_program(program)
    except OSError as error:
        sys.stderr.write(f"BF_ERROR io: native runner setup failed: {error}\n")
        return 4
    if executable is None:
        sys.stderr.buffer.write(diagnostic)
        return status
    if stats:
        os.environ["BF_X86_STATS"] = "1"
    else:
        os.environ.pop("BF_X86_STATS", None)
    try:
        os.execv(str(executable), (str(executable),))
    except OSError as error:
        sys.stderr.write(f"BF_ERROR io: native runner execution failed: {error}\n")
        return 4
    raise AssertionError("execv returned")


if __name__ == "__main__":
    raise SystemExit(main())
