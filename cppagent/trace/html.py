"""Renders a run's JSONL trace as a single self-contained HTML page.

The page is the step viewer (viewer.html, the same page trace/web.py serves) with the run's
events embedded and a stand-in for the viewer's `fetch` that answers its /api/... calls from
them, so one renderer serves both the live viewer and the static report. No external
assets — it opens straight from disk; the live-only parts (LLM call control, New run,
project files) stay hidden.

JsonlTracer.write_html() writes it next to the JSONL after every agent run; for an existing
trace file:

    python -m cppagent.trace.html .cppagent/traces/run_000001.jsonl [-o out.html]
"""

from __future__ import annotations

import argparse
import json
import time
from html import escape
from pathlib import Path
from typing import Any

_VIEWER_HTML = Path(__file__).with_name("viewer.html")

# Answers the viewer's API calls from the embedded run instead of a server, and hides
# the controls that only make sense against a live server.
_STATIC_API = """<style>#reloadRuns, label:has(#follow), #tabFiles { display: none !important; }</style>
<script>
window.fetch = async (url) => {
  const { run, events } = window.CPPAGENT_TRACE, path = new URL(url, "http://x").pathname;
  const since = +(new URL(url, "http://x").searchParams.get("since") ?? -1);
  const body = path === "/api/runs" ? [run]
    : path === "/api/events" ? { events: events.filter((e) => (e.seq ?? 0) > since) }
    : path === "/api/files" ? { root: null, files: [] }
    : { available: false };
  return { ok: true, status: 200, json: async () => body };
};
</script>
"""


def load_events(jsonl_path: str | Path) -> list[dict[str, Any]]:
    events = []
    for line in Path(jsonl_path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            try:
                events.append(json.loads(line))
            except json.JSONDecodeError:
                continue  # a partially-written last line must not break the whole report
    return sorted(events, key=lambda e: e.get("seq", 0))


def render_html(events: list[dict[str, Any]], title: str = "trace") -> str:
    finish = next((e for e in reversed(events) if e.get("event") == "run.finish"), None)
    run = {
        "key": "static",
        "label": title,
        "mtime": events[0].get("ts", time.time()) if events else time.time(),  # when the run started
        "num_events": len(events),
        "finished": finish is not None,
        "success": finish.get("success") if finish else None,
        "usage": finish.get("usage") if finish else None,
    }
    # "<" escaped so no string in the data can close the script element
    data = json.dumps({"run": run, "events": events}, default=str).replace("<", "\\u003c")
    page = _VIEWER_HTML.read_text(encoding="utf-8")
    page = page.replace("<title>cppagent step viewer</title>", f"<title>cppagent trace — {escape(title)}</title>", 1)
    return page.replace("<script>", f"<script>window.CPPAGENT_TRACE = {data};</script>\n{_STATIC_API}<script>", 1)


def write_html(jsonl_path: str | Path, html_path: str | Path | None = None) -> Path:
    jsonl_path = Path(jsonl_path)
    out = Path(html_path) if html_path is not None else jsonl_path.with_suffix(".html")
    out.write_text(render_html(load_events(jsonl_path), title=jsonl_path.stem), encoding="utf-8")
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Render a cppagent JSONL trace as HTML.")
    parser.add_argument("jsonl", help="path to a run_NNNNNN.jsonl trace file")
    parser.add_argument("-o", "--output", help="output .html path (default: next to the .jsonl)")
    args = parser.parse_args(argv)
    print(write_html(args.jsonl, args.output))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
