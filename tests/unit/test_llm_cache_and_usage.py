import pytest
from pydantic import BaseModel

import cppagent.llm.lm as lm_module
from cppagent.cache.memory import MemoryCache
from cppagent.llm.lm import LM
from cppagent.trace.events import LLMResponseEvent, TaskCreatedEvent
from cppagent.trace.usage import UsageTally
from tests.unit.test_llm_lm import RecordingTracer, _fake_response

MSGS = [{"role": "user", "content": "hi"}]


class _Out(BaseModel):
    code: str


@pytest.fixture
def provider(monkeypatch):
    calls = []

    def completion(**kw):
        calls.append(kw["messages"])
        return _fake_response(f'{{"code": "answer {len(calls)}"}}', prompt_tokens=100, completion_tokens=20)

    monkeypatch.setattr(lm_module.litellm, "completion", completion)
    return calls


def test_identical_request_is_replayed_from_cache(provider):
    cache = MemoryCache()
    first = LM(model="m", cache=cache).complete(MSGS, response_model=_Out, n=2)
    tracer = RecordingTracer()
    second = LM(model="m", cache=cache).complete(MSGS, response_model=_Out, n=2, tracer=tracer)

    assert len(provider) == 2  # only the first run called the provider (2 candidates)
    assert [p.output.code for p in second] == [p.output.code for p in first] == ["answer 1", "answer 2"]
    responses = [e for e in tracer.events if e.event == "llm.response"]
    assert all(r.cached for r in responses) and responses[0].usage["total_tokens"] == 120
    assert [e.event for e in tracer.events].count("cache.hit") == 2


def test_cache_misses_on_any_difference(provider):
    cache = MemoryCache()
    LM(model="m", cache=cache).complete(MSGS)
    LM(model="m", cache=cache).complete([{"role": "user", "content": "hi!"}])  # edited prompt
    LM(model="other", cache=cache).complete(MSGS)  # other model
    LM(model="m", temperature=0.7, cache=cache).complete(MSGS)  # other settings
    assert len(provider) == 4


def test_no_cache_always_calls(provider):
    LM(model="m").complete(MSGS)
    LM(model="m").complete(MSGS)
    assert len(provider) == 2


def test_usage_tally_separates_spent_and_saved():
    inner = RecordingTracer()
    tally = UsageTally(inner)
    tally.emit(TaskCreatedEvent(ts=0, run_id="", task_id="1", task_type="generic", description="x"))
    usage = {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120}
    tally.emit(LLMResponseEvent(ts=0, run_id="", model="m", role="planner", usage=usage))
    tally.emit(LLMResponseEvent(ts=0, run_id="", model="m", role="coder", usage=usage))
    tally.emit(LLMResponseEvent(ts=0, run_id="", model="m", role="coder", usage=usage, cached=True))

    assert len(inner.events) == 4  # everything is forwarded
    assert tally.total == {
        "calls": 2, "prompt_tokens": 200, "completion_tokens": 40, "total_tokens": 240, "cached_calls": 1, "cached_tokens": 120,
    }
    assert tally.by_role["coder"]["calls"] == 1 and tally.by_role["coder"]["cached_tokens"] == 120
