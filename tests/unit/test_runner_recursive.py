from cppagent.llm.signatures import Prediction
from cppagent.plan import Plan, SubtaskSpec
from cppagent.project.cpp_project import CPPProject
from cppagent.runtime.runner import run_task
from cppagent.task import Task, TaskType

from tests.fakes import RecordingTracer, build_test_state, FakeLM


def _leaf_plan(task_id: str) -> Plan:
    return Plan(task_id=task_id, is_leaf=True, direct_tool="find_symbol", direct_tool_args={"name": "sum_range"})


def test_two_level_decomposition_assigns_dotted_ids_and_respects_dependency_order(tiny_cpp_project):
    project = CPPProject(root_dir=tiny_cpp_project)
    planner_lm = FakeLM()
    tracer = RecordingTracer()
    state = build_test_state(project, planner_lm=planner_lm, tracer=tracer)

    # Planner call order follows the recursive DFS: root -> a -> b -> x -> y
    planner_lm.queue(
        Prediction(
            output=Plan(
                task_id="1",
                is_leaf=False,
                subtasks=[
                    SubtaskSpec(local_key="a", type=TaskType.GENERIC, description="inspect a"),
                    SubtaskSpec(local_key="b", type=TaskType.GENERIC, description="inspect b", depends_on=["a"]),
                ],
            )
        )
    )
    planner_lm.queue(Prediction(output=_leaf_plan("1.1")))  # a
    planner_lm.queue(
        Prediction(
            output=Plan(
                task_id="1.2",
                is_leaf=False,
                subtasks=[
                    SubtaskSpec(local_key="x", type=TaskType.GENERIC, description="inspect x"),
                    SubtaskSpec(local_key="y", type=TaskType.GENERIC, description="inspect y"),
                ],
            )
        )
    )
    planner_lm.queue(Prediction(output=_leaf_plan("1.2.1")))  # x
    planner_lm.queue(Prediction(output=_leaf_plan("1.2.2")))  # y

    root_task = Task(id="1", description="root task")
    result = run_task(root_task, state)

    assert result.success is True
    assert set(state.task_registry.keys()) == {"1", "1.1", "1.2", "1.2.1", "1.2.2"}

    # dependency order: "a" (1.1) must fully finish before "b" (1.2) even starts
    event_types_with_id = [(e.event, e.task_id) for e in tracer.events]
    finish_a = event_types_with_id.index(("task.finish", "1.1"))
    start_b = event_types_with_id.index(("task.start", "1.2"))
    assert finish_a < start_b

    # synthesize received the correct child_results maps at both levels
    assert len(result.child_results) == 2  # root: a, b
    b_result = state.completed_tasks["1.2"]
    assert len(b_result.child_results) == 2  # b: x, y

    # recursion_depth is restored after the whole call completes
    assert state.recursion_depth == 0
