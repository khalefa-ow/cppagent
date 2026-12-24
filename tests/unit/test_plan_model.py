"""Model-level tests for Plan/SubtaskSpec, plus dependency_order()/validate_plan() from
runtime/planner.py (those are also exercised indirectly in test_runner_recursive.py and
test_planner_replan_on_failure.py, but get focused unit coverage here)."""

import pytest

from cppagent.plan import Plan, SubtaskSpec
from cppagent.runtime.planner import PlanCycleError, dependency_order, validate_plan
from cppagent.task import Task, TaskType
from cppagent.tools.registry import ToolRegistry, ToolSpec


def test_plan_leaf_defaults():
    p = Plan(task_id="1", is_leaf=True, direct_tool="compile")
    assert p.subtasks == []
    assert p.direct_tool_args == {}


def test_plan_decompose_with_subtasks():
    p = Plan(
        task_id="1",
        is_leaf=False,
        subtasks=[
            SubtaskSpec(local_key="a", type=TaskType.GENERIC, description="inspect"),
            SubtaskSpec(local_key="b", type=TaskType.GENERATE_CODE, description="generate", depends_on=["a"]),
        ],
    )
    assert p.direct_tool is None
    assert [s.local_key for s in p.subtasks] == ["a", "b"]
    assert p.subtasks[1].depends_on == ["a"]


def test_plan_serialization_round_trip():
    p = Plan(
        task_id="1.2",
        is_leaf=False,
        subtasks=[SubtaskSpec(local_key="x", description="x", allowed_tools=["compile"])],
        rationale="needs decomposition",
    )
    restored = Plan.model_validate_json(p.model_dump_json())
    assert restored == p


# --- dependency_order -------------------------------------------------------------------


def test_dependency_order_happy_path():
    specs = [
        SubtaskSpec(local_key="c", description="c", depends_on=["a", "b"]),
        SubtaskSpec(local_key="a", description="a"),
        SubtaskSpec(local_key="b", description="b", depends_on=["a"]),
    ]
    order = dependency_order(specs)
    assert order.index("a") < order.index("b") < order.index("c")


def test_dependency_order_detects_cycle():
    specs = [
        SubtaskSpec(local_key="a", description="a", depends_on=["b"]),
        SubtaskSpec(local_key="b", description="b", depends_on=["a"]),
    ]
    with pytest.raises(PlanCycleError):
        dependency_order(specs)


def test_dependency_order_deterministic_among_ties():
    specs = [
        SubtaskSpec(local_key="z", description="z"),
        SubtaskSpec(local_key="a", description="a"),
        SubtaskSpec(local_key="m", description="m"),
    ]
    assert dependency_order(specs) == ["a", "m", "z"]


# --- validate_plan -----------------------------------------------------------------------


def _state_with_tools(*tool_names: str):
    from cppagent.state import ExecutionState

    registry = ToolRegistry()
    for name in tool_names:
        registry.register(ToolSpec(name=name, description=name), lambda args, task, state: None)
    return ExecutionState(run_id="r1", root_task=Task(id="1", description="root"), project=object(), tool_registry=registry)


def test_validate_plan_rejects_nonexistent_direct_tool():
    task = Task(id="1", description="t")
    plan = Plan(task_id="1", is_leaf=True, direct_tool="some_nonexistent_tool")
    problems = validate_plan(plan, task, _state_with_tools("compile"))
    assert problems
    assert any("some_nonexistent_tool" in p for p in problems)


def test_validate_plan_rejects_tool_not_in_allowed_tools():
    task = Task(id="1", description="t", allowed_tools=["extract_function"])
    plan = Plan(task_id="1", is_leaf=True, direct_tool="find_symbol")
    problems = validate_plan(plan, task, _state_with_tools("find_symbol", "extract_function"))
    assert problems
    assert any("not permitted" in p for p in problems)


def test_validate_plan_accepts_valid_leaf_plan():
    task = Task(id="1", description="t", allowed_tools=["find_symbol"])
    plan = Plan(task_id="1", is_leaf=True, direct_tool="find_symbol")
    assert validate_plan(plan, task, _state_with_tools("find_symbol")) == []


def test_validate_plan_rejects_verification_tool_leaf():
    plan = Plan(task_id="1", is_leaf=True, direct_tool="compile")
    problems = validate_plan(plan, Task(id="1", description="t"), _state_with_tools("compile"))
    assert any("verification step" in p for p in problems)


def test_validate_plan_rejects_verification_subtasks():
    plan = Plan(
        task_id="1",
        is_leaf=False,
        subtasks=[
            SubtaskSpec(local_key="gen", type=TaskType.GENERATE_CODE, description="write the code"),
            SubtaskSpec(local_key="build", type=TaskType.COMPILE, description="compile it", depends_on=["gen"]),
            SubtaskSpec(local_key="check", type=TaskType.COMPARE_OUTPUT, description="compare", depends_on=["build"]),
        ],
    )
    problems = validate_plan(plan, Task(id="1", description="t"), _state_with_tools())
    assert sorted(p.split("'")[1] for p in problems if "verification" in p) == ["build", "check"]


def test_validate_plan_rejects_unknown_dependency_reference():
    task = Task(id="1", description="t")
    plan = Plan(
        task_id="1",
        is_leaf=False,
        subtasks=[SubtaskSpec(local_key="a", description="a", depends_on=["nonexistent"])],
    )
    problems = validate_plan(plan, task, _state_with_tools())
    assert any("nonexistent" in p for p in problems)


def test_validate_plan_rejects_dependency_cycle():
    task = Task(id="1", description="t")
    plan = Plan(
        task_id="1",
        is_leaf=False,
        subtasks=[
            SubtaskSpec(local_key="a", description="a", depends_on=["b"]),
            SubtaskSpec(local_key="b", description="b", depends_on=["a"]),
        ],
    )
    problems = validate_plan(plan, task, _state_with_tools())
    assert any("cycle" in p for p in problems)


def test_validate_plan_rejects_tool_permission_widening_on_decomposition():
    task = Task(id="1", description="t", allowed_tools=["compile"])
    plan = Plan(
        task_id="1",
        is_leaf=False,
        subtasks=[
            SubtaskSpec(local_key="a", description="a"),
            SubtaskSpec(local_key="b", description="b", depends_on=["a"], allowed_tools=["compile", "extract_function"]),
        ],
    )
    problems = validate_plan(plan, task, _state_with_tools("compile", "extract_function"))
    assert any("widens" in p for p in problems)


def test_validate_plan_rejects_degenerate_single_child_near_identical_decomposition():
    task = Task(id="1", description="Fix the compilation failure in the project")
    plan = Plan(
        task_id="1",
        is_leaf=False,
        subtasks=[SubtaskSpec(local_key="a", description="Fix the compilation failure in the project")],
    )
    problems = validate_plan(plan, task, _state_with_tools())
    assert problems
    assert any("nearly identical" in p for p in problems)


def test_validate_plan_accepts_valid_decomposition():
    task = Task(id="1", description="t")
    plan = Plan(
        task_id="1",
        is_leaf=False,
        subtasks=[
            SubtaskSpec(local_key="a", description="inspect"),
            SubtaskSpec(local_key="b", description="generate", depends_on=["a"]),
        ],
    )
    assert validate_plan(plan, task, _state_with_tools()) == []
