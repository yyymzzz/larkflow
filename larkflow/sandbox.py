"""Sandboxed execution — 沙盒环境.

Tools that touch the filesystem or shell go through here. Two guarantees:
  - path jail: every path resolves under `workdir`; '../' escapes raise SandboxError.
  - shell allowlist + timeout: only allowlisted executables run, with a wall-clock cap.
"""
from __future__ import annotations
import os
import shlex
import subprocess


class SandboxError(Exception):
    ...


class Sandbox:
    def __init__(self, workdir: str, allow_shell: list[str] | None = None, timeout: int = 20) -> None:
        self.workdir = os.path.abspath(workdir)
        os.makedirs(self.workdir, exist_ok=True)
        self.allow_shell = set(allow_shell or [])
        self.timeout = timeout

    def resolve(self, path: str) -> str:
        """Resolve `path` under workdir, refusing anything that escapes the jail."""
        p = os.path.abspath(os.path.join(self.workdir, path))
        try:
            common = os.path.commonpath([p, self.workdir])
        except ValueError:  # different drive on Windows
            raise SandboxError(f"path escapes sandbox: {path}")
        if common != self.workdir:
            raise SandboxError(f"path escapes sandbox: {path}")
        return p

    def read(self, path: str) -> str:
        with open(self.resolve(path), encoding="utf-8") as f:
            return f.read()

    def write(self, path: str, content: str) -> str:
        p = self.resolve(path)
        os.makedirs(os.path.dirname(p) or self.workdir, exist_ok=True)
        with open(p, "w", encoding="utf-8") as f:
            f.write(content)
        return p

    def run_shell(self, cmd: str) -> dict:
        argv = shlex.split(cmd, posix=(os.name != "nt"))
        if not argv or argv[0] not in self.allow_shell:
            raise SandboxError(f"executable not allowlisted: {argv[:1]} (allowed: {sorted(self.allow_shell)})")
        proc = subprocess.run(
            argv, cwd=self.workdir, capture_output=True, text=True, timeout=self.timeout
        )
        return {"code": proc.returncode, "stdout": proc.stdout, "stderr": proc.stderr}
