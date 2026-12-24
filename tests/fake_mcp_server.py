"""A scripted stand-in for codebase-memory-mcp: speaks real MCP stdio JSON-RPC (newline-
delimited) and answers the handful of tools cppagent calls, with canned data describing
tests/fixtures/tiny_cpp_project.

The tool response shapes here follow codebase-memory-mcp's README as closely as it
documents them — they exercise cppagent's parsing and protocol handling, but are NOT proof
of compatibility with the real server's exact output.

Run as: python fake_mcp_server.py <repo_path> [--log <file>] ; every tools/call is appended
to the log file as one JSON line, so tests can assert what was asked.
"""

import json
import sys

repo = sys.argv[1]
log_path = sys.argv[sys.argv.index("--log") + 1] if "--log" in sys.argv else None

SUM_SRC = "int sum_range(int a, int b) {\n    int total = 0;\n    return total;\n}"
POINT_SRC = "class Point {\npublic:\n    Point(int x, int y);\n};"
NODES = [
    {"name": "sum_range", "label": "Function", "qualified_name": "proj.src.math_utils.sum_range",
     "file": "src/math_utils.cpp", "start_line": 3, "end_line": 9},
    {"name": "Point", "label": "Class", "qualified_name": "proj.include.math_utils.Point",
     "file": "include/math_utils.h", "start_line": 5, "end_line": 12},
    {"name": "Point", "label": "Method", "qualified_name": "proj.src.math_utils.Point.Point",
     "file": "src/math_utils.cpp", "start_line": 11, "end_line": 11},
    {"name": "helper_module", "label": "Module", "qualified_name": "proj.src.math_utils",
     "file": "src/math_utils.cpp"},
]
SNIPPETS = {
    "proj.src.math_utils.sum_range": {"source": SUM_SRC, "language": "cpp", "start_line": 3, "end_line": 9},
    "proj.include.math_utils.Point": {"source": POINT_SRC, "language": "cpp", "start_line": 5, "end_line": 12},
    "proj.src.math_utils.Point.Point": {"source": "Point::Point(int x, int y) {}", "language": "cpp",
                                        "start_line": 11, "end_line": 11},
}


def call(name, args):
    if name == "index_repository":
        assert args["repo_path"] == repo, args
        return {"status": "indexed", "nodes": 4, "edges": 3}
    if name == "list_projects":
        return {"projects": [{"name": repo.strip("/").replace("/", "-"), "node_count": 4, "edge_count": 3}]}
    if name == "search_graph":
        import re
        rows = [n for n in NODES if re.search(args["name_pattern"], n["name"])]
        if "label" in args:
            rows = [n for n in rows if n["label"] == args["label"]]
        return {"structural": rows, "semantic": [], "has_more": False}
    if name == "get_code_snippet":
        return SNIPPETS.get(args["qualified_name"], {"error": "not found"})
    if name == "trace_path":
        if args["function_name"] == "sum_range":
            return {"paths": [{"nodes": [{"name": "sum_range", "label": "Function"},
                                          {"name": "Point", "label": "Class"},
                                          {"name": "std::min", "label": "Function"}],
                               "edges": []}]}
        return {"paths": []}
    raise KeyError(name)


for line in sys.stdin:
    msg = json.loads(line)
    if "id" not in msg:
        continue  # notifications/initialized
    if msg["method"] == "initialize":
        result = {"protocolVersion": "2024-11-05", "capabilities": {"tools": {}},
                  "serverInfo": {"name": "fake-codebase-memory", "version": "0"}}
    elif msg["method"] == "tools/call":
        p = msg["params"]
        if log_path:
            with open(log_path, "a") as f:
                f.write(json.dumps({"tool": p["name"], "args": p["arguments"]}) + "\n")
        print("diagnostic noise, not JSON", flush=True)  # servers may print stray stdout lines
        try:
            payload = call(p["name"], p["arguments"])
            result = {"content": [{"type": "text", "text": json.dumps(payload)}], "isError": False}
        except Exception as exc:
            result = {"content": [{"type": "text", "text": str(exc)}], "isError": True}
    else:
        print(json.dumps({"jsonrpc": "2.0", "id": msg["id"], "error": {"code": -32601, "message": "nope"}}), flush=True)
        continue
    print(json.dumps({"jsonrpc": "2.0", "id": msg["id"], "result": result}), flush=True)
