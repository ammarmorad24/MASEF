"""Defensive loader over evaluation_output/<run_id>/ result files."""

from __future__ import annotations

import json
from pathlib import Path

from app.results.schemas import KNOWN_RESULTS


class ResultStore:
    def __init__(self, run_dir: str | Path):
        self.run_dir = Path(run_dir)

    def exists(self) -> bool:
        return self.run_dir.is_dir()

    def _read_json(self, path: Path) -> dict | list | None:
        try:
            with path.open("r", encoding="utf-8") as handle:
                data = json.load(handle)
        except (FileNotFoundError, json.JSONDecodeError, UnicodeDecodeError, OSError):
            return None
        if isinstance(data, (dict, list)):
            return data
        return None

    def manifest(self) -> dict | None:
        data = self._read_json(self.run_dir / "manifest.json")
        if isinstance(data, dict):
            return data
        return None

    def load(self, name: str) -> dict | list | None:
        filename = name if name.endswith(".json") else name + ".json"
        return self._read_json(self.run_dir / filename)

    def available(self) -> list[str]:
        if not self.run_dir.is_dir():
            return []
        known = []
        known_set = set(KNOWN_RESULTS)
        for filename in KNOWN_RESULTS:
            if (self.run_dir / filename).is_file():
                known.append(filename)
        extras = []
        try:
            for entry in self.run_dir.iterdir():
                if (
                    entry.is_file()
                    and entry.suffix == ".json"
                    and entry.name not in known_set
                ):
                    extras.append(entry.name)
        except OSError:
            return known
        return known + sorted(extras)

    def top_level_keys(self, name: str) -> list[str]:
        data = self.load(name)
        if isinstance(data, dict):
            return sorted(data.keys())
        if isinstance(data, list):
            return [f"array[{len(data)}]"]
        return []
