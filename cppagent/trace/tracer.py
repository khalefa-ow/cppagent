"""Tracer protocol and implementations.

Traces live under CPPProject.root_dir (not the caller's cwd) — the trace documents that
project's codebase evolution and should accumulate there across runs/CLI invocations,
under .cppagent/traces/run_NNNNNN.jsonl.
"""

from __future__ import annotations

import time
import warnings
from typing import Protocol, runtime_checkable

from cppagent.trace.events import BaseEvent
from cppagent.trace.jsonl import JsonlWriter, next_run_id


@runtime_checkable
class Tracer(Protocol):
    def emit(self, event: BaseEvent) -> None: ...


class NullTracer:
    """A true no-op — no file is ever created."""

    def emit(self, event: BaseEvent) -> None:
        return None


class JsonlTracer:
    def __init__(self, project_root: str, run_id: str | None = None):
        self.run_id = run_id or next_run_id(project_root)
        self._writer = JsonlWriter(project_root, self.run_id)
        self._seq = 0

    @property
    def path(self):
        return self._writer.path

    @property
    def html_path(self):
        return self._writer.path.with_suffix(".html")

    def write_html(self):
        """Renders everything traced so far as a self-contained HTML page next to the JSONL
        (see trace/html.py) and returns its path. Safe to call repeatedly — each call
        rewrites the page from the full JSONL."""
        from cppagent.trace.html import write_html

        return write_html(self.path, self.html_path)

    def finalize(self, *, close: bool) -> None:
        """End-of-run housekeeping: writes the HTML report (a failure there only warns — it
        must never fail or mask the run) and, when `close`, closes the JSONL file."""
        try:
            self.write_html()
        except Exception as exc:
            warnings.warn(f"could not render HTML trace: {exc}", RuntimeWarning, stacklevel=2)
        if close:
            self.close()

    def emit(self, event: BaseEvent) -> None:
        if not event.ts:
            event.ts = time.time()
        event.run_id = self.run_id
        event.seq = self._seq
        self._seq += 1
        self._writer.write_line(event.model_dump_json())

    def close(self) -> None:
        self._writer.close()
