import json
import re

from cppagent.trace.events import LLMErrorEvent, LLMRequestEvent, LLMResponseEvent, TaskCreatedEvent, TaskFinishEvent
from cppagent.trace.html import load_events, render_html
from cppagent.trace.tracer import JsonlTracer


def _trace(tmp_path) -> JsonlTracer:
    tracer = JsonlTracer(str(tmp_path))
    tracer.emit(TaskCreatedEvent(ts=0, run_id="", task_id="1", task_type="generic", description="root <task>"))
    tracer.emit(
        LLMRequestEvent(
            ts=0, run_id="", task_id="1", model="m", role="planner",
            messages=[{"role": "user", "content": "<b>hi</b></script><script>alert(1)</script>"}],
        )
    )
    tracer.emit(
        LLMErrorEvent(
            ts=0, run_id="", task_id="1", model="m", stage="response_format", error_type="BadRequestError",
            error="unsupported", recovered=True,
        )
    )
    tracer.emit(LLMResponseEvent(ts=0, run_id="", task_id="1", model="m", response_text="plan json", usage={"total_tokens": 7}))
    tracer.emit(TaskCreatedEvent(ts=0, run_id="", task_id="1.1", task_type="compile", description="child", parent_id="1"))
    tracer.emit(TaskFinishEvent(ts=0, run_id="", task_id="1.1", success=False))
    tracer.emit(TaskFinishEvent(ts=0, run_id="", task_id="1", success=False))
    return tracer


def _embedded(page: str) -> dict:
    match = re.search(r"<script>window\.CPPAGENT_TRACE = (.*?);</script>", page)
    assert match, "the run is embedded in the page"
    return json.loads(match.group(1))


def test_page_is_the_viewer_with_the_run_embedded(tmp_path):
    tracer = _trace(tmp_path)
    events = load_events(tracer.path)
    page = render_html(events, title="run_000001")

    data = _embedded(page)
    assert data["events"] == json.loads(json.dumps(events))
    assert data["run"]["num_events"] == 7 and data["run"]["finished"] is False
    assert "<title>cppagent trace — run_000001</title>" in page
    assert "window.fetch = async" in page  # the viewer's /api calls are answered from the page
    assert 'id="timeline"' in page  # the step viewer itself


def test_embedded_text_cannot_close_the_script_element(tmp_path):
    page = render_html(load_events(_trace(tmp_path).path))
    assert "alert(1)</script>" not in page and "<b>hi</b>" not in page
    assert "<b>hi</b></script>" in _embedded(page)["events"][1]["messages"][0]["content"]


def test_write_html_next_to_jsonl_and_tolerates_truncated_last_line(tmp_path):
    tracer = _trace(tmp_path)
    tracer.close()
    with open(tracer.path, "a", encoding="utf-8") as fh:
        fh.write('{"event": "llm.resp')  # a run killed mid-write
    out = tracer.write_html()
    assert out == tracer.path.with_suffix(".html")
    assert "cppagent trace" in out.read_text()
    assert len(load_events(tracer.path)) == 7
    json.loads(tracer.path.read_text().splitlines()[0])  # the JSONL itself is untouched
