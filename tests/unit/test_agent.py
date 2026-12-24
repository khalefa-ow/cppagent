import json
from pathlib import Path

import pytest

from cppagent import CPPProject, ModelRegistry, PromptRegistry, RecursiveCodeAgent, Role
from cppagent.llm.signatures import Prediction
from cppagent.plan import Plan
from cppagent.task import Task, TaskType

from tests.fakes import FakeLM, SEED_PROMPTS_PATH


@pytest.mark.requires_cmake
def test_agent_run_from_string_description_end_to_end(tiny_cpp_project):
    project = CPPProject(root_dir=tiny_cpp_project)
    models = ModelRegistry()
    planner_lm = FakeLM()
    models.register(Role.PLANNER, planner_lm)
    planner_lm.queue(
        Prediction(output=Plan(task_id="1", is_leaf=True, direct_tool="find_symbol", direct_tool_args={"name": "sum_range"}))
    )

    agent = RecursiveCodeAgent(project=project, models=models, prompts=PromptRegistry(str(SEED_PROMPTS_PATH)))
    result = agent.run("Find sum_range")

    assert result.success is True

    trace_file = Path(tiny_cpp_project) / ".cppagent" / "traces" / "run_000001.jsonl"
    assert trace_file.exists()
    lines = [json.loads(line) for line in trace_file.read_text().splitlines()]
    events = [line["event"] for line in lines]
    assert "run.start" in events
    assert "run.finish" in events
    assert "task.finish" in events


def test_agent_run_accepts_explicit_task_with_validation(tiny_cpp_project):
    project = CPPProject(root_dir=tiny_cpp_project)
    models = ModelRegistry()
    planner_lm = FakeLM()
    models.register(Role.PLANNER, planner_lm)
    planner_lm.queue(Prediction(output=Plan(task_id="1", is_leaf=True, direct_tool="find_symbol", direct_tool_args={"name": "sum_range"})))

    agent = RecursiveCodeAgent(project=project, models=models, prompts=PromptRegistry(str(SEED_PROMPTS_PATH)))
    task = Task(description="find sum_range", type=TaskType.GENERIC, allowed_tools=["find_symbol"])
    result = agent.run(task, cache=False)

    assert result.success is True
    assert result.output["name"] == "sum_range"


def test_agent_run_each_call_gets_a_fresh_run_id(tiny_cpp_project):
    project = CPPProject(root_dir=tiny_cpp_project)
    models = ModelRegistry()
    planner_lm = FakeLM()
    models.register(Role.PLANNER, planner_lm)
    for _ in range(2):
        planner_lm.queue(
            Prediction(output=Plan(task_id="1", is_leaf=True, direct_tool="find_symbol", direct_tool_args={"name": "sum_range"}))
        )

    agent = RecursiveCodeAgent(project=project, models=models, prompts=PromptRegistry(str(SEED_PROMPTS_PATH)))
    agent.run("first run", cache=False)
    agent.run("second run", cache=False)

    traces_dir = Path(tiny_cpp_project) / ".cppagent" / "traces"
    assert (traces_dir / "run_000001.jsonl").exists()
    assert (traces_dir / "run_000002.jsonl").exists()


def _planner_agent(project_dir, *plans):
    models = ModelRegistry()
    planner_lm = FakeLM()
    models.register(Role.PLANNER, planner_lm)
    for plan in plans:
        planner_lm.queue(Prediction(output=plan))
    agent = RecursiveCodeAgent(project=CPPProject(root_dir=project_dir), models=models, prompts=PromptRegistry(str(SEED_PROMPTS_PATH)))
    return agent, planner_lm


def test_skip_plan_check_runs_a_leaf_plan_without_the_corrective_retry(tiny_cpp_project):
    bad = Plan(task_id="1", is_leaf=True, direct_tool="no_such_tool", skip_plan_check=True)
    agent, planner_lm = _planner_agent(tiny_cpp_project, bad)

    result = agent.run("Do something", cache=False)

    assert result.success is False and "no_such_tool" in result.error  # the registry rejected it at execution
    assert len(planner_lm.calls) == 1


def test_without_skip_plan_check_a_bad_leaf_plan_is_sent_back_to_the_planner(tiny_cpp_project):
    bad = Plan(task_id="1", is_leaf=True, direct_tool="no_such_tool")
    good = Plan(task_id="1", is_leaf=True, direct_tool="find_symbol", direct_tool_args={"name": "sum_range"})
    agent, planner_lm = _planner_agent(tiny_cpp_project, bad, good)

    result = agent.run("Find sum_range", cache=False)

    assert result.success is True
    assert len(planner_lm.calls) == 2


def test_skip_plan_check_does_not_exempt_verification_tools(tiny_cpp_project):
    bad = Plan(task_id="1", is_leaf=True, direct_tool="compile", skip_plan_check=True)
    good = Plan(task_id="1", is_leaf=True, direct_tool="find_symbol", direct_tool_args={"name": "sum_range"})
    agent, planner_lm = _planner_agent(tiny_cpp_project, bad, good)

    assert agent.run("Find sum_range", cache=False).success is True
    assert len(planner_lm.calls) == 2
