from cppagent.cache.disk import DiskCache
from cppagent.result import TaskResult, ValidationResult
from cppagent.validation.harness import ValidationSpec, ValidationType


def test_get_set_miss(tmp_path):
    cache = DiskCache(str(tmp_path))
    assert cache.get("task:abc", TaskResult) is None
    result = TaskResult(task_id="1", success=True)
    cache.set("task:abc", result)
    assert cache.get("task:abc", TaskResult) == result


def test_round_trips_nested_task_result_exactly(tmp_path):
    cache = DiskCache(str(tmp_path))
    child = TaskResult(
        task_id="1.1",
        success=True,
        output={"patch": "diff text"},
        artifacts=["src/foo.cpp"],
        validation_results=[
            ValidationResult(spec=ValidationSpec(type=ValidationType.COMPILE), passed=True, detail="ok")
        ],
    )
    parent = TaskResult(task_id="1", success=True, child_results=[child], artifacts=["src/foo.cpp"])
    cache.set("task:parent", parent)
    restored = cache.get("task:parent", TaskResult)
    assert restored == parent
    assert restored.child_results[0].validation_results[0].spec.type == ValidationType.COMPILE


def test_hash_collision_key_mismatch_is_treated_as_miss(tmp_path):
    cache = DiskCache(str(tmp_path))
    cache.set("task:real-key", TaskResult(task_id="a", success=True))
    path = cache._path_for("task:real-key")
    import json

    envelope = json.loads(path.read_text())
    envelope["key"] = "task:tampered-key"
    path.write_text(json.dumps(envelope))
    assert cache.get("task:real-key", TaskResult) is None
