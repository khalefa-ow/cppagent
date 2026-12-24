import json

from cppagent.trace.events import TaskFinishEvent, TaskStartEvent
from cppagent.trace.tracer import JsonlTracer, NullTracer


def test_jsonl_tracer_writes_ordered_valid_json_lines(tmp_path):
    tracer = JsonlTracer(str(tmp_path), run_id="000001")
    tracer.emit(TaskStartEvent(ts=0, run_id="", task_id="1"))
    tracer.emit(TaskFinishEvent(ts=0, run_id="", task_id="1", success=True))
    tracer.close()

    path = tmp_path / ".cppagent" / "traces" / "run_000001.jsonl"
    assert path.exists()
    lines = [json.loads(line) for line in path.read_text().splitlines()]
    assert [line["seq"] for line in lines] == [0, 1]
    assert lines[0]["event"] == "task.start"
    assert lines[1]["event"] == "task.finish"
    assert all(line["run_id"] == "000001" for line in lines)


def test_run_numbering_increments_across_instantiations(tmp_path):
    t1 = JsonlTracer(str(tmp_path))
    t1.emit(TaskStartEvent(ts=0, run_id="", task_id="1"))
    t1.close()
    t2 = JsonlTracer(str(tmp_path))
    t2.emit(TaskStartEvent(ts=0, run_id="", task_id="1"))
    t2.close()
    assert t1.run_id == "000001"
    assert t2.run_id == "000002"


def test_null_tracer_creates_no_file(tmp_path):
    tracer = NullTracer()
    tracer.emit(TaskStartEvent(ts=0, run_id="", task_id="1"))
    cppagent_dir = tmp_path / ".cppagent"
    assert not cppagent_dir.exists()
