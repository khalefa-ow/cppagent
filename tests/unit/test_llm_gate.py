import threading
import time

import pytest
from pydantic import BaseModel

import cppagent.llm.lm as lm_module
from cppagent.llm.gate import InteractiveGate, LLMAborted
from cppagent.llm.lm import LM
from tests.unit.test_llm_lm import RecordingTracer, _fake_response

MSGS = [{"role": "user", "content": "original"}]


class _Out(BaseModel):
    code: str


def _wait_pending(gate: InteractiveGate, kind: str = "request") -> dict:
    for _ in range(200):
        pending = [p for p in gate.pending() if p["kind"] == kind]
        if pending:
            return pending[0]
        time.sleep(0.01)
    raise AssertionError(f"no {kind} became pending")


def _in_thread(fn):
    out: dict = {}

    def run():
        try:
            out["value"] = fn()
        except LLMAborted as exc:
            out["error"] = exc

    t = threading.Thread(target=run)
    t.start()
    return t, out


def test_disabled_gate_passes_through_without_waiting():
    gate = InteractiveGate(enabled=False)
    assert gate.review_request(MSGS, {}) is MSGS
    assert gate.review_response(MSGS, "text", {}) == "text"


def test_request_blocks_until_edited_decision():
    gate = InteractiveGate(enabled=True)
    t, out = _in_thread(lambda: gate.review_request(MSGS, {"task_id": "1", "role": "coder"}))
    pending = _wait_pending(gate)
    assert pending["meta"]["task_id"] == "1" and pending["messages"] == MSGS and pending["response"] is None
    assert gate.decide(pending["id"], messages=[{"role": "user", "content": "edited"}])
    t.join(2)
    assert out["value"] == [{"role": "user", "content": "edited"}]
    assert gate.pending() == [] and not gate.decide(pending["id"])


def test_response_blocks_until_decision_and_can_be_edited():
    gate = InteractiveGate(enabled=True)
    t, out = _in_thread(lambda: gate.review_response(MSGS, "model text", {"role": "coder"}))
    pending = _wait_pending(gate, "response")
    assert pending["response"] == "model text" and pending["messages"] == MSGS
    gate.decide(pending["id"], response="better text", messages=[{"role": "user", "content": "ignored"}])
    t.join(2)
    assert out["value"] == "better text"


def test_abort_raises_and_disabling_releases_waiters():
    gate = InteractiveGate(enabled=True)
    t, out = _in_thread(lambda: gate.review_response(MSGS, "x", {}))
    gate.decide(_wait_pending(gate, "response")["id"], abort=True)
    t.join(2)
    assert isinstance(out["error"], LLMAborted)

    t, out = _in_thread(lambda: gate.review_request(MSGS, {}))
    _wait_pending(gate)
    gate.set_enabled(False)
    t.join(2)
    assert out["value"] == MSGS


class _ScriptedGate:
    """Records every review and applies scripted edits."""

    def __init__(self, request_edit=None, response_edits=None):
        self.calls = []
        self.request_edit = request_edit
        self.response_edits = list(response_edits or [])

    def review_request(self, messages, meta):
        self.calls.append(("request", meta["attempt"]))
        return self.request_edit if self.request_edit and meta["attempt"] == "initial" else messages

    def review_response(self, messages, text, meta):
        self.calls.append(("response", meta["attempt"], meta["candidate_index"], text))
        return self.response_edits.pop(0) if self.response_edits else text


def test_lm_sends_the_reviewed_request_and_uses_the_reviewed_response(monkeypatch):
    sent = []
    monkeypatch.setattr(lm_module.litellm, "completion", lambda **kw: sent.append(kw["messages"]) or _fake_response("model"))
    gate = _ScriptedGate(request_edit=[{"role": "user", "content": "edited"}], response_edits=["reviewer"])
    tracer = RecordingTracer()
    pred = LM(model="fake/model", gate=gate).complete(MSGS, tracer=tracer, role="coder")

    assert sent == [[{"role": "user", "content": "edited"}]]
    assert pred.output == "reviewer"
    assert gate.calls == [("request", "initial"), ("response", "initial", 0, "model")]
    request = next(e for e in tracer.events if e.event == "llm.request")
    response = next(e for e in tracer.events if e.event == "llm.response")
    assert request.edited and request.messages == [{"role": "user", "content": "edited"}]
    assert response.edited and response.response_text == "reviewer" and response.original_response_text == "model"


def test_lm_gates_every_candidate_and_the_repair_retry(monkeypatch):
    replies = iter(["not json", '{"code": "fixed"}', '{"code": "second"}'])
    monkeypatch.setattr(lm_module.litellm, "completion", lambda **kw: _fake_response(next(replies)))
    gate = _ScriptedGate()
    preds = LM(model="fake/model", gate=gate).complete(MSGS, response_model=_Out, n=2)

    assert [p.output.code for p in preds] == ["fixed", "second"]
    assert [c[:2] for c in gate.calls] == [
        ("request", "initial"),
        ("response", "initial"),  # candidate 0: unparseable
        ("request", "parse_repair"),
        ("response", "parse_repair"),
        ("response", "initial"),  # candidate 1
    ]


def test_edited_response_can_fix_unparseable_output(monkeypatch):
    calls = []
    monkeypatch.setattr(lm_module.litellm, "completion", lambda **kw: calls.append(1) or _fake_response("not json"))
    pred = LM(model="fake/model", gate=_ScriptedGate(response_edits=['{"code": "by hand"}'])).complete(
        MSGS, response_model=_Out
    )
    assert pred.output.code == "by hand" and len(calls) == 1  # no repair retry needed


def test_lm_abort_propagates(monkeypatch):
    monkeypatch.setattr(lm_module.litellm, "completion", lambda **kw: pytest.fail("must not be called"))

    class AbortingGate:
        def review_request(self, messages, meta):
            raise LLMAborted("no")

    with pytest.raises(LLMAborted):
        LM(model="fake/model", gate=AbortingGate()).complete(MSGS)
