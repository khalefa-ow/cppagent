"""A minimal synchronous MCP client over the stdio transport.

The MCP stdio transport is newline-delimited JSON-RPC 2.0 on the server's stdin/stdout, so
the handful of calls this framework needs (initialize, tools/call) don't justify pulling in
the async official SDK and bridging it into the synchronous runtime. Only tool calls are
supported — no resources, prompts, sampling or server-initiated requests.

A reader thread feeds a queue so every request can time out instead of hanging forever on
a wedged server.
"""

from __future__ import annotations

import itertools
import json
import queue
import subprocess
import threading
from typing import Any

_PROTOCOL_VERSION = "2024-11-05"


class McpError(RuntimeError):
    pass


class McpStdioClient:
    def __init__(self, command: list[str], *, env: dict[str, str] | None = None, timeout: float = 120.0):
        self.command = command
        self.timeout = timeout
        self._ids = itertools.count(1)
        self._lock = threading.Lock()
        self._inbox: "queue.Queue[dict[str, Any] | None]" = queue.Queue()
        try:
            self._proc = subprocess.Popen(
                command,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                text=True,
                bufsize=1,
                env=env,
            )
        except FileNotFoundError as exc:
            raise McpError(f"MCP server executable not found: {command[0]!r}") from exc
        threading.Thread(target=self._read_loop, daemon=True).start()
        self._initialize()

    def _read_loop(self) -> None:
        assert self._proc.stdout is not None
        for line in self._proc.stdout:
            line = line.strip()
            if not line:
                continue
            try:
                self._inbox.put(json.loads(line))
            except json.JSONDecodeError:
                continue  # stray non-protocol output on stdout
        self._inbox.put(None)  # EOF: the server exited

    def _send(self, message: dict[str, Any]) -> None:
        assert self._proc.stdin is not None
        try:
            self._proc.stdin.write(json.dumps(message) + "\n")
            self._proc.stdin.flush()
        except (BrokenPipeError, OSError) as exc:
            raise McpError("MCP server closed its stdin") from exc

    def _request(self, method: str, params: dict[str, Any], timeout: float | None = None) -> Any:
        with self._lock:
            request_id = next(self._ids)
            self._send({"jsonrpc": "2.0", "id": request_id, "method": method, "params": params})
            while True:
                try:
                    msg = self._inbox.get(timeout=timeout if timeout is not None else self.timeout)
                except queue.Empty:
                    raise McpError(f"timed out waiting for MCP response to {method!r}") from None
                if msg is None:
                    raise McpError("MCP server exited unexpectedly")
                if msg.get("id") != request_id:
                    continue  # notification, or a server->client request we don't support
                if "error" in msg:
                    raise McpError(f"{method} failed: {msg['error']}")
                return msg.get("result")

    def _initialize(self) -> None:
        self._request(
            "initialize",
            {
                "protocolVersion": _PROTOCOL_VERSION,
                "capabilities": {},
                "clientInfo": {"name": "cppagent", "version": "0.1.0"},
            },
        )
        self._send({"jsonrpc": "2.0", "method": "notifications/initialized"})

    def call_tool(self, name: str, arguments: dict[str, Any], timeout: float | None = None) -> Any:
        """Returns the tool's payload: parsed JSON when the text content is JSON, the raw
        text otherwise. Raises McpError when the server flags the result as an error."""
        result = self._request("tools/call", {"name": name, "arguments": arguments}, timeout=timeout)
        text = "".join(
            block.get("text", "") for block in (result or {}).get("content", []) if block.get("type") == "text"
        )
        if (result or {}).get("isError"):
            raise McpError(f"tool {name!r} reported an error: {text[:500]}")
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            return text

    def close(self) -> None:
        if self._proc.poll() is None:
            try:
                assert self._proc.stdin is not None
                self._proc.stdin.close()
            except OSError:
                pass
            try:
                self._proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self._proc.kill()
