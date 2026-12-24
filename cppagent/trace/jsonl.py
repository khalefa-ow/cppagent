"""Low-level JSONL append writer used by JsonlTracer."""

from __future__ import annotations

import re
from pathlib import Path

_RUN_FILE_RE = re.compile(r"^run_(\d+)\.jsonl$")


def traces_dir(project_root: str) -> Path:
    return Path(project_root) / ".cppagent" / "traces"


def next_run_id(project_root: str) -> str:
    """Zero-padded incrementing run id, computed by scanning existing run_*.jsonl files.

    Single-process assumption for v1 — concurrent runs against the same project root can
    race on this scan; acceptable for the initial implementation.
    """
    d = traces_dir(project_root)
    highest = 0
    if d.exists():
        for entry in d.iterdir():
            m = _RUN_FILE_RE.match(entry.name)
            if m:
                highest = max(highest, int(m.group(1)))
    return f"{highest + 1:06d}"


class JsonlWriter:
    """Line-buffered append-only writer for one run's trace file."""

    def __init__(self, project_root: str, run_id: str):
        self.run_id = run_id
        d = traces_dir(project_root)
        d.mkdir(parents=True, exist_ok=True)
        self.path = d / f"run_{run_id}.jsonl"
        self._fh = open(self.path, "a", buffering=1, encoding="utf-8")

    def write_line(self, json_line: str) -> None:
        self._fh.write(json_line)
        self._fh.write("\n")

    def close(self) -> None:
        if not self._fh.closed:
            self._fh.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass
