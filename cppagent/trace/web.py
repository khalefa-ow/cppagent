"""Local web UI for stepping through cppagent traces one event at a time.

Where trace/html.py renders a finished run as one static page, this serves an interactive
step-by-step replay: a timeline of every event in seq order, the task tree with each task's
status *as of the current step*, and the full detail of the current step (prompt messages,
model output with generated files broken out, program output, validation diffs, repairs).
Runs still in progress are followed live — the page polls for new events.

Stdlib only; binds to 127.0.0.1 by default. Each PATH may be a run_NNNNNN.jsonl file, a
project root (its .cppagent/traces/ is used), a traces directory, or a directory whose
immediate subdirectories are project roots (e.g. /tmp, to pick up every cppagent_cmake_*):

    python -m cppagent.trace.web [PATH ...] [--port 8765] [--open]

Runs are re-discovered on every page load, so new runs appear without a restart.

Started in-process with an InteractiveGate (start_server(..., gate=gate), with the same gate
passed to LM(gate=...)), the page can also pause the agent at each LLM call and each
response, to inspect and edit them — see llm/gate.py. With a Launcher (see below)
the page also gets a "New run" form that starts agent runs from the browser. The standalone
CLI only replays traces; it has no agent to control.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import socket
import threading
import time
import traceback
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Protocol
from urllib.parse import parse_qs, urlparse

from cppagent.llm.gate import InteractiveGate
from cppagent.trace.html import load_events
from cppagent.trace.jsonl import traces_dir

_VIEWER_HTML = Path(__file__).with_name("viewer.html")
_RUN_GLOB = "run_*.jsonl"
_SKIP_DIRS = {"build", ".cppagent", ".git", "node_modules", "__pycache__"}
_MAX_FILES = 200
_MAX_FILE_BYTES = 256 * 1024


_SEARCH_PRUNE = {".git", "node_modules", "__pycache__", ".venv", "venv"}


def _find_project_traces(root: Path) -> list[Path]:
    """Every run_*.jsonl anywhere below root (any depth, any layout)."""
    found: list[Path] = []
    for dirpath, dirnames, _ in os.walk(root):
        dirnames[:] = [n for n in dirnames if n not in _SEARCH_PRUNE]
        found += Path(dirpath).glob(_RUN_GLOB)
    return found


def discover_runs(paths: list[Path]) -> list[Path]:
    found: list[Path] = []
    for p in paths:
        if p.is_file():
            found.append(p)
        elif (traces_dir(str(p))).is_dir():
            found += traces_dir(str(p)).glob(_RUN_GLOB)
        elif p.is_dir() and any(p.glob(_RUN_GLOB)):
            found += p.glob(_RUN_GLOB)
        elif p.is_dir():
            found += _find_project_traces(p)
    unique = {f.resolve() for f in found}
    return sorted(unique, key=lambda f: f.stat().st_mtime, reverse=True)


def run_key(path: Path) -> str:
    return hashlib.sha1(str(path).encode()).hexdigest()[:12]


def project_root_of(run_path: Path) -> Path | None:
    """<root>/.cppagent/traces/run_N.jsonl -> <root>; None for a JSONL stored elsewhere."""
    if run_path.parent.name == "traces" and run_path.parent.parent.name == ".cppagent":
        return run_path.parent.parent.parent
    return None


def run_summary(path: Path) -> dict[str, Any]:
    events = load_events(path)
    finish = next((e for e in reversed(events) if e.get("event") == "run.finish"), None)
    root = project_root_of(path)
    return {
        "key": run_key(path),
        "path": str(path),
        "project": str(root) if root else None,
        "label": f"{'/'.join((root or path.parent).parts[-3:])} / {path.stem}",
        "mtime": path.stat().st_mtime,
        "num_events": len(events),
        "finished": finish is not None,
        "success": finish.get("success") if finish else None,
        "usage": finish.get("usage") if finish else None,
    }


def project_files(root: Path) -> list[dict[str, Any]]:
    """Current on-disk text files of a project, skipping build output and agent state."""
    files: list[dict[str, Any]] = []
    for p in sorted(root.rglob("*")):
        rel = p.relative_to(root)
        if not p.is_file() or _SKIP_DIRS & set(rel.parts[:-1]):
            continue
        if len(files) >= _MAX_FILES:
            break
        size = p.stat().st_size
        if size > _MAX_FILE_BYTES:
            files.append({"path": str(rel), "size": size, "content": None, "note": "too large"})
            continue
        try:
            content = p.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            files.append({"path": str(rel), "size": size, "content": None, "note": "binary"})
            continue
        files.append({"path": str(rel), "size": size, "content": content})
    return files


class Launcher(Protocol):
    """Starts agent runs on behalf of the page's "New run" form. The run's project root must
    be one the server's paths discover (e.g. a new subdirectory of a served directory)."""

    def fields(self) -> list[dict[str, Any]]:
        """Form fields: {"name", "label", "type": "text"|"textarea"|"number"|"checkbox"|"select",
        "value", optional "options" (suggestions for a text field, the choices of a select) and "help"}."""
        ...

    def check(self, params: dict[str, Any]) -> dict[str, Any]:
        """Validates and normalizes submitted params; raises ValueError with a readable message."""
        ...

    def run(self, params: dict[str, Any]) -> Any:
        """Performs one run, blocking (it is called on a worker thread)."""
        ...


class _LaunchState:
    """At most one launched run at a time — they would share the gate and the terminal."""

    def __init__(self, launcher: Launcher):
        self.launcher = launcher
        self.lock = threading.Lock()
        self.running = False
        self.last: dict[str, Any] | None = None

    def start(self, params: dict[str, Any]) -> None:
        with self.lock:
            if self.running:
                raise RuntimeError("a run is already in progress")
            self.running = True
            self.last = {"params": params, "started": time.time(), "finished": None, "error": None}
        threading.Thread(target=self._work, args=(params,), name="cppagent-launch", daemon=True).start()

    def _work(self, params: dict[str, Any]) -> None:
        try:
            self.launcher.run(params)
        except Exception as exc:  # the page shows it; the server must keep serving
            traceback.print_exc()
            self.last["error"] = f"{type(exc).__name__}: {exc}"
        finally:
            self.last["finished"] = time.time()
            self.running = False

    def state(self) -> dict[str, Any]:
        return {"available": True, "fields": self.launcher.fields(), "running": self.running, "last": self.last}


class TraceServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(
        self,
        address: tuple[str, int],
        paths: list[Path],
        gate: InteractiveGate | None = None,
        launcher: Launcher | None = None,
    ):
        self.paths = paths
        self.gate = gate
        self.launch = _LaunchState(launcher) if launcher is not None else None
        self.known: dict[str, Path] = {}
        super().__init__(address, _Handler)

    def refresh(self) -> list[Path]:
        runs = discover_runs(self.paths)
        self.known = {run_key(r): r for r in runs}
        return runs

    def lookup(self, key: str) -> Path | None:
        if key not in self.known:
            self.refresh()
        return self.known.get(key)

    @property
    def url(self) -> str:
        host, port = self.server_address[:2]
        return f"http://{host}:{port}/"


class _Handler(BaseHTTPRequestHandler):
    server: TraceServer

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002 - stdlib signature
        return None  # the page polls; per-request logging would flood the terminal

    def do_GET(self) -> None:  # noqa: N802 - stdlib naming
        url = urlparse(self.path)
        query = {k: v[0] for k, v in parse_qs(url.query).items()}
        try:
            if url.path == "/":
                self._send(200, _VIEWER_HTML.read_bytes(), "text/html; charset=utf-8")
            elif url.path == "/api/runs":
                self._json([run_summary(r) for r in self.server.refresh()])
            elif url.path == "/api/events":
                self._events(query)
            elif url.path == "/api/files":
                self._files(query)
            elif url.path == "/api/gate":
                self._gate_state()
            elif url.path == "/api/launch":
                self._json(self.server.launch.state() if self.server.launch else {"available": False})
            else:
                self._json({"error": "not found"}, 404)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def do_POST(self) -> None:  # noqa: N802 - stdlib naming
        # Requiring a JSON content type means a cross-site page cannot forge these requests
        # with a plain form post; it would need a CORS preflight, which is never granted.
        if self.headers.get("Content-Type", "").split(";")[0].strip() != "application/json":
            return self._json({"error": "expected application/json"}, 415)
        try:
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", "0") or 0)) or b"{}")
        except (ValueError, json.JSONDecodeError):
            return self._json({"error": "invalid JSON"}, 400)
        if not isinstance(body, dict):
            return self._json({"error": "expected a JSON object"}, 400)
        path = urlparse(self.path).path
        if path == "/api/launch":
            return self._launch(body)
        gate = self.server.gate
        if gate is None:
            return self._json({"error": "no agent attached; start the viewer with a gate"}, 409)
        if path == "/api/gate":
            gate.set_enabled(bool(body.get("enabled")))
            return self._gate_state()
        if path == "/api/gate/decide":
            messages = body.get("messages")
            if messages is not None and not (
                isinstance(messages, list) and all(isinstance(m, dict) and "role" in m and "content" in m for m in messages)
            ):
                return self._json({"error": "messages must be a list of {role, content}"}, 400)
            response = body.get("response")
            if response is not None and not isinstance(response, str):
                return self._json({"error": "response must be a string"}, 400)
            if body.get("stop_pausing"):
                gate.set_enabled(False)
            ok = gate.decide(
                int(body.get("id", -1)), messages=messages, response=response, abort=body.get("action") == "abort"
            )
            return self._json({"ok": ok}, 200 if ok else 404)
        self._json({"error": "not found"}, 404)

    def _launch(self, body: dict[str, Any]) -> None:
        launch = self.server.launch
        if launch is None:
            return self._json({"error": "this viewer cannot start runs"}, 409)
        try:
            params = launch.launcher.check(body.get("params") or {})
        except ValueError as exc:
            return self._json({"error": str(exc)}, 400)
        try:
            launch.start(params)
        except RuntimeError as exc:
            return self._json({"error": str(exc)}, 409)
        self._json(launch.state())

    def _gate_state(self) -> None:
        gate = self.server.gate
        if gate is None:
            return self._json({"available": False})
        self._json({"available": True, "enabled": gate.enabled, "pending": gate.pending()})

    def _run(self, query: dict[str, str]) -> Path | None:
        path = self.server.lookup(query.get("run", ""))
        if path is None:
            self._json({"error": "unknown run"}, 404)
        return path

    def _events(self, query: dict[str, str]) -> None:
        path = self._run(query)
        if path is None:
            return
        try:
            since = int(query.get("since", "-1"))
        except ValueError:
            since = -1
        events = [e for e in load_events(path) if e.get("seq", 0) > since]
        self._json({"events": events})

    def _files(self, query: dict[str, str]) -> None:
        path = self._run(query)
        if path is None:
            return
        root = project_root_of(path)
        self._json({"root": str(root) if root else None, "files": project_files(root) if root else []})

    def _json(self, payload: Any, status: int = 200) -> None:
        self._send(status, json.dumps(payload, default=str).encode("utf-8"), "application/json")

    def _send(self, status: int, body: bytes, content_type: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)


def start_server(
    paths: list[str | Path],
    host: str = "127.0.0.1",
    port: int = 8765,
    gate: InteractiveGate | None = None,
    launcher: Launcher | None = None,
) -> TraceServer:
    """Starts the viewer on a daemon thread and returns the server (see .url, .shutdown()).
    Pass port=0 to pick a free port, the agent's InteractiveGate to control LLM calls, and a
    Launcher to start runs from the page."""
    server = TraceServer((host, port), [Path(p) for p in paths], gate, launcher)
    threading.Thread(target=server.serve_forever, name="cppagent-trace-web", daemon=True).start()
    return server


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Step through cppagent traces in the browser.")
    parser.add_argument("paths", nargs="*", default=["."], help="trace files, project roots or directories of projects")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--open", action="store_true", help="open the viewer in a browser")
    args = parser.parse_args(argv)

    server = TraceServer((args.host, args.port), [Path(p) for p in args.paths])
    runs = server.refresh()
    port = server.server_address[1]
    print(f"cppagent trace viewer: {server.url}  ({len(runs)} run(s) found; Ctrl+C to stop)", flush=True)
    print(f"listening on host {args.host}, port {port}", flush=True)
    if args.host in ("127.0.0.1", "localhost"):
        print(
            f"from another computer, tunnel it: ssh -L {port}:localhost:{port} {socket.gethostname()}"
            f"  then open http://localhost:{port}/  (or use --host 0.0.0.0)",
            flush=True,
        )
    if args.open:
        webbrowser.open(server.url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
