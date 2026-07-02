"""Runner interface + subprocess implementation streaming stdout line-by-line."""

from __future__ import annotations

import os
import signal
import subprocess
from pathlib import Path
from typing import Iterator, Protocol

_REPO_ROOT = Path(__file__).resolve().parents[3]


class Runner(Protocol):
    def stream(self, argv: list[str]) -> Iterator[str]:
        ...

    @property
    def returncode(self) -> int | None:
        ...

    def cancel(self) -> None:
        ...


class SubprocessRunner:
    def __init__(self, cwd: str | Path | None = None) -> None:
        self._cwd = str(cwd or _REPO_ROOT)
        self._returncode: int | None = None
        self._process: subprocess.Popen | None = None

    @property
    def returncode(self) -> int | None:
        return self._returncode

    def stream(self, argv: list[str]) -> Iterator[str]:
        self._returncode = None
        self._process = subprocess.Popen(
            argv,
            cwd=self._cwd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        assert self._process.stdout is not None
        for line in self._process.stdout:
            yield line.rstrip("\n")
        self._process.stdout.close()
        self._returncode = self._process.wait()
        self._process = None

    def cancel(self) -> None:
        if self._process is None:
            return
        try:
            self._process.terminate()
            try:
                self._process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self._process.kill()
                self._process.wait(timeout=2)
        except OSError:
            pass
        self._returncode = self._process.returncode
        self._process = None


class MockRunner:
    def __init__(self, lines: list[str], returncode: int = 0) -> None:
        self._lines = lines
        self._returncode_value = returncode
        self._returncode: int | None = None

    @property
    def returncode(self) -> int | None:
        return self._returncode

    def stream(self, argv: list[str]) -> Iterator[str]:
        self._returncode = None
        for line in self._lines:
            yield line
        self._returncode = self._returncode_value

    def cancel(self) -> None:
        pass
