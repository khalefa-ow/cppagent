import json
import os
import sys
from pathlib import Path

import pytest

from cppagent.intel.codebase_memory import CodebaseMemoryIntelligence
from cppagent.intel.mcp_client import McpError, McpStdioClient
from cppagent.project.context import ContextCollector
from cppagent.project.cpp_project import CPPProject
from cppagent.state import ExecutionState
from cppagent.task import Task

SERVER = str(Path(__file__).parents[1] / "fake_mcp_server.py")


def _server_cmd(repo: str, log: Path | None = None) -> list[str]:
    cmd = [sys.executable, SERVER, os.path.realpath(repo)]
    if log is not None:
        cmd += ["--log", str(log)]
    return cmd


def _calls(log: Path) -> list[dict]:
    return [json.loads(line) for line in log.read_text().splitlines()]


@pytest.fixture
def intel(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    backend = CodebaseMemoryIntelligence(str(repo), command=_server_cmd(str(repo)))
    yield backend
    backend.close()


def test_client_handshake_call_and_error_and_stray_output(tmp_path):
    client = McpStdioClient(_server_cmd(str(tmp_path)))
    try:
        assert client.call_tool("list_projects", {})["projects"][0]["node_count"] == 4
        with pytest.raises(McpError, match="isError|reported an error"):
            client.call_tool("no_such_tool", {})
    finally:
        client.close()


def test_client_missing_executable_raises_clear_error():
    with pytest.raises(McpError, match="not found"):
        McpStdioClient(["definitely-not-a-real-binary-xyz"])


def test_get_symbol_prefers_class_over_same_named_constructor(intel):
    sym = intel.get_symbol("Point")
    assert sym.kind == "class"
    assert sym.file_path == "include/math_utils.h"
    assert (sym.line_start, sym.line_end) == (5, 12)
    assert intel.get_symbol("nonexistent") is None


def test_get_symbol_ignores_non_code_labels(intel):
    assert intel.get_symbol("helper_module") is None


def test_get_code_returns_source_and_outbound_dependencies(intel):
    snippet = intel.get_code("sum_range")
    assert "int sum_range" in snippet.source_text
    assert snippet.source_file == "src/math_utils.cpp"
    assert snippet.line_start == 3
    assert snippet.dependencies == ["Point", "std::min"]  # raw; STL name is filtered by resolve_symbols

    assert [s.name for s in intel.resolve_symbols(snippet.dependencies)] == ["Point"]


def test_get_code_kind_filter(intel):
    assert intel.get_code("Point", kind="class").kind == "class"
    assert intel.get_code("Point", kind="function").kind == "method"
    assert intel.get_code("sum_range", kind="class") is None


def test_list_symbols_covers_functions_and_classes(intel):
    kinds = sorted((s.name, s.kind) for s in intel.list_symbols())
    assert kinds == [("Point", "class"), ("Point", "method"), ("sum_range", "function")]


def test_refresh_reindexes_lazily_before_next_query(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    log = tmp_path / "calls.jsonl"
    backend = CodebaseMemoryIntelligence(str(repo), command=_server_cmd(str(repo), log))
    try:
        backend.get_symbol("sum_range")
        backend.get_symbol("Point")
        assert [c["tool"] for c in _calls(log)].count("index_repository") == 1

        backend.refresh()
        assert [c["tool"] for c in _calls(log)].count("index_repository") == 1  # lazy: nothing yet
        backend.get_symbol("sum_range")
        assert [c["tool"] for c in _calls(log)].count("index_repository") == 2
    finally:
        backend.close()


def test_project_name_discovered_from_list_projects_and_used_in_queries(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    log = tmp_path / "calls.jsonl"
    backend = CodebaseMemoryIntelligence(str(repo), command=_server_cmd(str(repo), log))
    try:
        backend.get_symbol("sum_range")
        search = next(c for c in _calls(log) if c["tool"] == "search_graph")
        assert search["args"]["project"] == os.path.realpath(repo).strip("/").replace("/", "-")
    finally:
        backend.close()


def test_project_context_collection_uses_codebase_memory_backend(tiny_cpp_project, tmp_path):
    """The agent's context collector, pointed at the MCP backend, produces code pieces
    and resolved dependency symbols with no cpplib symbol lookup involved."""
    intel = CodebaseMemoryIntelligence(tiny_cpp_project, command=_server_cmd(tiny_cpp_project))
    project = CPPProject(root_dir=tiny_cpp_project, code_intel=intel)
    try:
        state = ExecutionState(run_id="r1", root_task=Task(id="1", description="root"), project=project)
        task = Task(id="1", description="fix `sum_range`")
        ctx = ContextCollector(project).collect(task, state)

        names = [p.name for p in ctx.code_pieces]
        assert names[0] == "sum_range"
        assert "Point" in names  # resolved dependency, materialized
        assert not any("std::min" in n for n in names) and "std::min" not in ctx.dependencies

        planning = ContextCollector(project).collect_for_planning(task, state)
        assert [s.name for s in planning.symbols] == ["sum_range"]
    finally:
        intel.close()


def test_cpp_project_rejects_unknown_backend(tiny_cpp_project):
    with pytest.raises(ValueError, match="unknown code intelligence backend"):
        CPPProject(root_dir=tiny_cpp_project, code_intel="bogus")


# --- config-driven backend selection --------------------------------------------------


def test_backend_defaults_to_cpplib_without_config(tiny_cpp_project, monkeypatch):
    monkeypatch.delenv("CPPAGENT_CODE_INTEL", raising=False)
    assert CPPProject(root_dir=tiny_cpp_project).code_intel.backend_name == "cpplib"


def test_backend_and_options_read_from_project_config_file(tiny_cpp_project, monkeypatch):
    monkeypatch.delenv("CPPAGENT_CODE_INTEL", raising=False)
    Path(tiny_cpp_project, "cppagent.toml").write_text(
        '[code_intel]\nbackend = "codebase-memory"\ncommand = ["my-bin", "--flag"]\nproject = "p"\ntimeout = 7\n'
    )
    intel = CPPProject(root_dir=tiny_cpp_project).code_intel
    assert intel.backend_name == "codebase-memory"
    assert (intel._command, intel._project, intel._timeout) == (["my-bin", "--flag"], "p", 7.0)


def test_explicit_config_path_and_precedence(tiny_cpp_project, tmp_path, monkeypatch):
    monkeypatch.delenv("CPPAGENT_CODE_INTEL", raising=False)
    cfg = tmp_path / "elsewhere.toml"
    cfg.write_text('[code_intel]\nbackend = "codebase-memory"\n')
    assert CPPProject(root_dir=tiny_cpp_project, config_path=str(cfg)).code_intel.backend_name == "codebase-memory"

    monkeypatch.setenv("CPPAGENT_CODE_INTEL", "cpplib")  # env beats file
    assert CPPProject(root_dir=tiny_cpp_project, config_path=str(cfg)).code_intel.backend_name == "cpplib"

    monkeypatch.setenv("CPPAGENT_CODE_INTEL", "codebase-memory")  # explicit argument beats env
    assert CPPProject(root_dir=tiny_cpp_project, code_intel="cpplib").code_intel.backend_name == "cpplib"


def test_config_errors_are_loud(tiny_cpp_project, tmp_path, monkeypatch):
    monkeypatch.delenv("CPPAGENT_CODE_INTEL", raising=False)
    with pytest.raises(FileNotFoundError):
        CPPProject(root_dir=tiny_cpp_project, config_path=str(tmp_path / "missing.toml"))

    Path(tiny_cpp_project, "cppagent.toml").write_text('[code_intel]\nbackend = "codebase_memory"\n')
    with pytest.raises(Exception, match="backend"):
        CPPProject(root_dir=tiny_cpp_project)

    Path(tiny_cpp_project, "cppagent.toml").write_text('[code_intel]\nbakend = "cpplib"\n')
    with pytest.raises(Exception, match="bakend"):
        CPPProject(root_dir=tiny_cpp_project)

    monkeypatch.setenv("CPPAGENT_CODE_INTEL", "nope")
    Path(tiny_cpp_project, "cppagent.toml").unlink()
    with pytest.raises(Exception, match="backend"):
        CPPProject(root_dir=tiny_cpp_project)


def test_json_config_file_implicit_and_shipped_example(tiny_cpp_project, monkeypatch):
    monkeypatch.delenv("CPPAGENT_CODE_INTEL", raising=False)
    Path(tiny_cpp_project, "cppagent.json").write_text('{"code_intel": {"backend": "codebase-memory", "timeout": 9}}')
    intel = CPPProject(root_dir=tiny_cpp_project).code_intel
    assert (intel.backend_name, intel._timeout) == ("codebase-memory", 9.0)

    example = Path(__file__).parents[2] / "docs" / "cppagent.json"
    assert CPPProject(root_dir=tiny_cpp_project, config_path=str(example)).code_intel.backend_name == "codebase-memory"
