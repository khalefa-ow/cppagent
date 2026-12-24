from types import SimpleNamespace

import pytest
from pydantic import BaseModel

import cppagent.llm.lm as lm_module
from cppagent.llm.lm import LM, LMOutputError
from cppagent.trace.events import BaseEvent


class _Patch(BaseModel):
    file_path: str
    code: str


class RecordingTracer:
    def __init__(self):
        self.events: list[BaseEvent] = []

    def emit(self, event: BaseEvent) -> None:
        self.events.append(event)


def _fake_response(content: str, prompt_tokens=10, completion_tokens=5):
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=content))],
        usage=SimpleNamespace(prompt_tokens=prompt_tokens, completion_tokens=completion_tokens, total_tokens=prompt_tokens + completion_tokens),
    )


def test_complete_plain_text_n1(monkeypatch):
    monkeypatch.setattr(lm_module.litellm, "completion", lambda **kwargs: _fake_response("hello world"))
    lm = LM(model="fake/model")
    pred = lm.complete([{"role": "user", "content": "hi"}])
    assert pred.output == "hello world"
    assert pred.usage["prompt_tokens"] == 10


def test_complete_structured_output_success(monkeypatch):
    monkeypatch.setattr(
        lm_module.litellm, "completion", lambda **kwargs: _fake_response('{"file_path": "a.cpp", "code": "int x;"}')
    )
    lm = LM(model="fake/model")
    pred = lm.complete([{"role": "user", "content": "generate"}], response_model=_Patch)
    assert isinstance(pred.output, _Patch)
    assert pred.output.file_path == "a.cpp"


def test_complete_structured_output_repairs_after_bad_first_try(monkeypatch):
    calls = {"count": 0}

    def fake_completion(**kwargs):
        calls["count"] += 1
        if calls["count"] == 1:
            return _fake_response("not json, sorry")
        return _fake_response('{"file_path": "a.cpp", "code": "int x;"}')

    monkeypatch.setattr(lm_module.litellm, "completion", fake_completion)
    lm = LM(model="fake/model")
    pred = lm.complete([{"role": "user", "content": "generate"}], response_model=_Patch)
    assert isinstance(pred.output, _Patch)
    assert calls["count"] == 2


def test_complete_structured_output_raises_after_repair_also_fails(monkeypatch):
    monkeypatch.setattr(lm_module.litellm, "completion", lambda **kwargs: _fake_response("still not json"))
    lm = LM(model="fake/model")
    with pytest.raises(LMOutputError):
        lm.complete([{"role": "user", "content": "generate"}], response_model=_Patch)


def test_complete_best_of_n_loops_independent_calls(monkeypatch):
    responses = iter(["{\"file_path\": \"a.cpp\", \"code\": \"1\"}", "{\"file_path\": \"a.cpp\", \"code\": \"2\"}", "{\"file_path\": \"a.cpp\", \"code\": \"3\"}"])
    monkeypatch.setattr(lm_module.litellm, "completion", lambda **kwargs: _fake_response(next(responses)))
    lm = LM(model="fake/model")
    predictions = lm.complete([{"role": "user", "content": "generate"}], response_model=_Patch, n=3)
    assert len(predictions) == 3
    assert [p.output.code for p in predictions] == ["1", "2", "3"]


def test_complete_traces_request_and_response_per_candidate(monkeypatch):
    responses = iter(["{\"file_path\": \"a.cpp\", \"code\": \"1\"}", "{\"file_path\": \"a.cpp\", \"code\": \"2\"}"])
    monkeypatch.setattr(lm_module.litellm, "completion", lambda **kwargs: _fake_response(next(responses)))
    lm = LM(model="fake/model")
    tracer = RecordingTracer()
    lm.complete(
        [{"role": "user", "content": "generate"}],
        response_model=_Patch,
        n=2,
        tracer=tracer,
        run_id="r1",
        task_id="1.1",
        role="coder",
    )
    event_types = [e.event for e in tracer.events]
    assert event_types == ["llm.request", "llm.response", "llm.response"]
    assert tracer.events[1].candidate_index == 0
    assert tracer.events[2].candidate_index == 1


def test_response_format_kwarg_falls_back_gracefully(monkeypatch):
    """If passing response_format raises (provider doesn't support it), _call_once should
    retry without it rather than failing the whole request."""

    def fake_completion(**kwargs):
        if "response_format" in kwargs:
            raise TypeError("unexpected keyword argument 'response_format'")
        return _fake_response('{"file_path": "a.cpp", "code": "ok"}')

    monkeypatch.setattr(lm_module.litellm, "completion", fake_completion)
    lm = LM(model="fake/model")
    pred = lm.complete([{"role": "user", "content": "generate"}], response_model=_Patch)
    assert pred.output.code == "ok"


def _traced_complete(lm, tracer, **kwargs):
    return lm.complete(
        [{"role": "user", "content": "generate"}], tracer=tracer, run_id="r1", task_id="1.1", role="coder", **kwargs
    )


def test_trace_records_prompt_and_response_content(monkeypatch):
    monkeypatch.setattr(lm_module.litellm, "completion", lambda **kwargs: _fake_response("hello"))
    tracer = RecordingTracer()
    _traced_complete(LM(model="fake/model"), tracer)
    request, response = tracer.events
    assert request.messages == [{"role": "user", "content": "generate"}]
    assert response.response_text == "hello"
    assert response.role == "coder"


def test_trace_content_false_keeps_metadata_only(monkeypatch):
    monkeypatch.setattr(lm_module.litellm, "completion", lambda **kwargs: _fake_response("secret"))
    tracer = RecordingTracer()
    _traced_complete(LM(model="fake/model", trace_content=False), tracer)
    request, response = tracer.events
    assert request.messages is None and request.prompt_hash
    assert response.response_text is None and response.usage["total_tokens"] == 15


def test_parse_repair_retry_is_traced_as_its_own_call(monkeypatch):
    replies = iter(["not json", '{"file_path": "a.cpp", "code": "x"}'])
    monkeypatch.setattr(lm_module.litellm, "completion", lambda **kwargs: _fake_response(next(replies)))
    tracer = RecordingTracer()
    pred = _traced_complete(LM(model="fake/model"), tracer, response_model=_Patch)

    assert [(e.event, e.attempt) for e in tracer.events] == [
        ("llm.request", "initial"),
        ("llm.response", "initial"),
        ("llm.error", "initial"),
        ("llm.request", "parse_repair"),
        ("llm.response", "parse_repair"),
    ]
    assert tracer.events[1].parse_ok is False and tracer.events[1].response_text == "not json"
    assert tracer.events[2].stage == "parse" and tracer.events[2].recovered is True
    assert tracer.events[3].messages[0] == {"role": "assistant", "content": "not json"}
    assert tracer.events[4].parse_ok is True
    assert pred.usage["total_tokens"] == 30  # both calls counted


def test_failed_repair_emits_unrecovered_parse_error(monkeypatch):
    monkeypatch.setattr(lm_module.litellm, "completion", lambda **kwargs: _fake_response("never json"))
    tracer = RecordingTracer()
    with pytest.raises(LMOutputError):
        _traced_complete(LM(model="fake/model"), tracer, response_model=_Patch)
    last = tracer.events[-1]
    assert last.event == "llm.error" and last.attempt == "parse_repair" and last.recovered is False


def test_response_format_fallback_is_traced(monkeypatch):
    def fake_completion(**kwargs):
        if "response_format" in kwargs:
            raise TypeError("response_format not supported")
        return _fake_response('{"file_path": "a.cpp", "code": "ok"}')

    monkeypatch.setattr(lm_module.litellm, "completion", fake_completion)
    tracer = RecordingTracer()
    _traced_complete(LM(model="fake/model"), tracer, response_model=_Patch)
    error, response = tracer.events[1], tracer.events[2]
    assert error.event == "llm.error" and error.stage == "response_format" and error.recovered is True
    assert error.error_type == "TypeError"
    assert response.event == "llm.response" and response.response_format is False


def test_completion_failure_is_traced_then_raised(monkeypatch):
    def boom(**kwargs):
        raise RuntimeError("401 invalid api key")

    monkeypatch.setattr(lm_module.litellm, "completion", boom)
    tracer = RecordingTracer()
    with pytest.raises(RuntimeError):
        _traced_complete(LM(model="fake/model"), tracer)
    error = tracer.events[-1]
    assert error.event == "llm.error" and error.stage == "completion" and error.recovered is False
    assert "401" in error.error


def test_rejected_response_format_is_not_retried_on_later_calls(monkeypatch):
    calls = []

    def fake_completion(**kwargs):
        calls.append("response_format" in kwargs)
        if "response_format" in kwargs:
            raise TypeError("response_format not supported")
        return _fake_response('{"file_path": "a.cpp", "code": "ok"}')

    monkeypatch.setattr(lm_module.litellm, "completion", fake_completion)
    lm = LM(model="fake/model")
    lm.complete([{"role": "user", "content": "a"}], response_model=_Patch)
    lm.complete([{"role": "user", "content": "b"}], response_model=_Patch)
    assert calls == [True, False, False]
