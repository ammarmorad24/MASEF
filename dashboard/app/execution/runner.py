"""Runner interface + subprocess implementation streaming stdout line-by-line."""

from __future__ import annotations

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


class SubprocessRunner:
    def __init__(self, cwd: str | Path | None = None) -> None:
        self._cwd = str(cwd or _REPO_ROOT)
        self._returncode: int | None = None

    @property
    def returncode(self) -> int | None:
        return self._returncode

    def stream(self, argv: list[str]) -> Iterator[str]:
        self._returncode = None
        process = subprocess.Popen(
            argv,
            cwd=self._cwd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        assert process.stdout is not None
        for line in process.stdout:
            yield line.rstrip("\n")
        process.stdout.close()
        self._returncode = process.wait()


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
