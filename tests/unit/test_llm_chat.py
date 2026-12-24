"""LM.chat: native tool calls through the same cache, gate and llm.* events as complete()."""

import json
import threading
from types import SimpleNamespace

import cppagent.llm.lm as lm_module
from cppagent.cache.memory import MemoryCache
from cppagent.llm.gate import InteractiveGate
from cppagent.llm.lm import LM, ChatTurn, ToolCall

from tests.fakes import RecordingTracer

TOOLS = [{"type": "function", "function": {"name": "Read", "description": "read", "parameters": {"type": "object"}}}]


def _response(text, calls=()):
    tool_calls = [
        SimpleNamespace(id=f"c{i}", function=SimpleNamespace(name=name, arguments=json.dumps(args)))
        for i, (name, args) in enumerate(calls)
    ]
    message = SimpleNamespace(content=text, tool_calls=tool_calls or None)
    usage = SimpleNamespace(prompt_tokens=10, completion_tokens=5, total_tokens=15)
    return SimpleNamespace(choices=[SimpleNamespace(message=message)], usage=usage)


def test_chat_returns_tool_calls_and_traces_them(monkeypatch):
    sent = []

    def completion(**kwargs):
        sent.append(kwargs)
        return _response(None, [("Read", {"file_path": "a.cpp"})])

    monkeypatch.setattr(lm_module.litellm, "completion", completion)
    tracer = RecordingTracer()

    turn = LM(model="fake/m").chat([{"role": "user", "content": "go"}], tools=TOOLS, tracer=tracer, run_id="r", task_id="1", role="tool")

    assert sent[0]["tools"] == TOOLS
    assert turn.text == ""
    assert turn.tool_calls == [ToolCall(id="c0", name="Read", arguments='{"file_path": "a.cpp"}')]
    assert turn.as_message() == {
        "role": "assistant",
        "content": None,
        "tool_calls": [{"id": "c0", "type": "function", "function": {"name": "Read", "arguments": '{"file_path": "a.cpp"}'}}],
    }
    request, response = tracer.events
    assert request.tools == ["Read"]
    assert response.tool_calls == [{"id": "c0", "name": "Read", "arguments": '{"file_path": "a.cpp"}'}]


def test_chat_replays_tool_calls_from_the_cache_and_keeps_plain_keys_unchanged(monkeypatch):
    calls = []

    def completion(**kwargs):
        calls.append(kwargs)
        return _response("x", [("Read", {"file_path": "a"})] if "tools" in kwargs else [])

    monkeypatch.setattr(lm_module.litellm, "completion", completion)
    cache = MemoryCache()
    lm = LM(model="fake/m", cache=cache)
    messages = [{"role": "user", "content": "go"}]

    first = lm.chat(messages, tools=TOOLS)
    second = lm.chat(messages, tools=TOOLS)
    lm.chat(messages)  # no tools: a different request, so a different key

    assert len(calls) == 2
    assert second.cached and second.tool_calls == first.tool_calls
    ctx = lm_module._TraceCtx(tracer=None, run_id="", task_id=None, role="")
    # a plain completion's key has no "tools" entry, so answers cached before chat() existed still hit
    assert lm._cache_key(messages, None, ctx, "initial") == lm._cache_key(messages, None, ctx, "initial", None)


def test_assistant_message_without_text_or_calls_keeps_empty_content():
    assert ChatTurn(text="").as_message() == {"role": "assistant", "content": ""}


def test_gate_edit_keeps_tool_call_keys():
    gate = InteractiveGate(enabled=True)
    original = [
        {"role": "assistant", "content": None, "tool_calls": [{"id": "c0"}]},
        {"role": "tool", "tool_call_id": "c0", "content": "result"},
    ]
    out = {}
    worker = threading.Thread(target=lambda: out.setdefault("m", gate.review_request(original, {})))
    worker.start()
    while not gate.pending():
        pass
    pending = gate.pending()[0]
    gate.decide(pending["id"], messages=[{"role": "assistant", "content": ""}, {"role": "tool", "content": "edited"}])
    worker.join(5)

    assert out["m"] == [
        {"role": "assistant", "content": None, "tool_calls": [{"id": "c0"}]},
        {"role": "tool", "tool_call_id": "c0", "content": "edited"},
    ]
