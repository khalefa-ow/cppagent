import pytest

from cppagent.project.cpp_project import CPPProject
from cppagent.state import ExecutionState
from cppagent.task import Task
from cppagent.tools.registry import ToolRegistry
from cppagent.tools.runtime import register_default_tools


def _state(project) -> ExecutionState:
    return ExecutionState(run_id="r1", root_task=Task(id="1", description="root"), project=project)


@pytest.fixture
def registry() -> ToolRegistry:
    r = ToolRegistry()
    register_default_tools(r)
    return r


def test_find_symbol_and_extract_function(tiny_cpp_project, registry):
    proj = CPPProject(root_dir=tiny_cpp_project)
    st = _state(proj)
    task = Task(id="1", description="t")

    sym = registry.call("find_symbol", {"name": "sum_range"}, task, st)
    assert sym["name"] == "sum_range"
    assert sym["kind"] == "function"

    piece = registry.call("extract_function", {"name": "sum_range"}, task, st)
    assert "int sum_range" in piece["source_text"]
    assert piece["source_file"] == "src/math_utils.cpp"


def test_extract_class(tiny_cpp_project, registry):
    proj = CPPProject(root_dir=tiny_cpp_project)
    st = _state(proj)
    task = Task(id="1", description="t")
    piece = registry.call("extract_class", {"name": "Point"}, task, st)
    assert piece["kind"] == "class"
    assert "class Point" in piece["source_text"]


@pytest.mark.requires_cmake
def test_compile_run_and_fix_via_tools(tiny_cpp_project, registry):
    proj = CPPProject(root_dir=tiny_cpp_project)
    st = _state(proj)
    task = Task(id="1", description="t")

    compiled = registry.call("compile", {"clean": True}, task, st)
    assert compiled["success"] is True

    ran = registry.call("run", {"target_name": "tiny_app"}, task, st)
    assert ran["success"] is True
    assert ran["stdout"].strip() == "45"  # seeded bug: excludes the upper bound

    # apply the fix via the apply_patch tool, recompile, rerun, and confirm the fix lands
    fix_diff = """--- src/math_utils.cpp
+++ src/math_utils.cpp
@@ -3,7 +3,7 @@

 int sum_range(int a, int b) {
     int total = 0;
-    for (int i = a; i < b; ++i) {  // bug: excludes b; should be i <= b for an inclusive range
+    for (int i = a; i <= b; ++i) {
         total += i;
     }
     return total;
"""
    touched = registry.call(
        "apply_patch",
        {"patches": [{"file_path": "src/math_utils.cpp", "diff": fix_diff, "strategy": "raw_diff"}]},
        task,
        st,
    )
    assert touched == ["src/math_utils.cpp"]

    recompiled = registry.call("compile", {"clean": True}, task, st)
    assert recompiled["success"] is True

    rerun = registry.call("run", {"target_name": "tiny_app"}, task, st)
    assert rerun["stdout"].strip() == "55"


def test_tool_permission_enforced_via_task_allowed_tools(tiny_cpp_project, registry):
    from cppagent.tools.registry import ToolPermissionError

    proj = CPPProject(root_dir=tiny_cpp_project)
    st = _state(proj)
    task = Task(id="1", description="t", allowed_tools=["find_symbol"])
    with pytest.raises(ToolPermissionError):
        registry.call("compile", {}, task, st)
