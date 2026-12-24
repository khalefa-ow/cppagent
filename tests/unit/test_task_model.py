from cppagent.task import Task, TaskType
from cppagent.validation.harness import ValidationSpec, ValidationType


def test_task_defaults():
    t = Task(description="do a thing")
    assert t.type == TaskType.GENERIC
    assert t.max_attempts == 1
    assert t.attempt == 1
    assert t.allowed_tools is None
    assert t.validation == []
    assert t.metadata == {}
    assert t.id == ""


def test_task_type_enum_covers_spec_types():
    expected = {
        "generic",
        "generate_code",
        "fix_code",
        "optimize_code",
        "apply_patch",
        "compile",
        "run",
        "test",
        "compare_output",
        "measure_performance",
    }
    assert {t.value for t in TaskType} == expected


def test_task_serialization_round_trip():
    t = Task(
        id="1.2",
        parent_id="1",
        type=TaskType.FIX_CODE,
        description="fix the compile error",
        inputs={"symbol": "Foo::bar"},
        expected_output="compiles cleanly",
        validation=[ValidationSpec(type=ValidationType.COMPILE)],
        allowed_tools=["compile"],
        max_attempts=2,
        attempt=2,
        metadata={"origin": "repair_of:1.1"},
        created_by="planner",
    )
    dumped = t.model_dump_json()
    restored = Task.model_validate_json(dumped)
    assert restored == t
