"""Answers too long for the model's output limit: LM's continuation and truncation handling,
the split-output writer, and ToolAgent's notice for a cut-off turn."""

from types import SimpleNamespace

import pytest
from pydantic import BaseModel

import cppagent.llm.lm as lm_module
from cppagent.llm.lm import LM, ChatTurn, LMOutputTruncated, output_token_limit
from cppagent.llm.signatures import Prediction
from cppagent.modules.generate_code import CodePatchPrediction, candidates_with_retry
from cppagent.modules.split_output import (
    INTERFACE_MARKER,
    OutputSkeleton,
    PlannedFile,
    PlannedFunction,
    generate_in_parts,
    order_files,
    parse_part,
    split_file,
    strip_fence,
)
from cppagent.project.context import CollectedContext
from cppagent.project.cpp_project import CPPProject
from cppagent.task import Task, TaskType

from tests.fakes import FakeLM, RecordingTracer, build_test_state


def _response(content: str, finish_reason: str | None = "stop", completion_tokens: int = 5):
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=content), finish_reason=finish_reason)],
        usage=SimpleNamespace(prompt_tokens=10, completion_tokens=completion_tokens, total_tokens=10 + completion_tokens),
    )


class _Patch(BaseModel):
    file_path: str
    code: str


# --- LM -------------------------------------------------------------------------------


def test_plain_text_cut_off_is_continued_and_joined(monkeypatch):
    replies = [_response("int main() {", "length"), _response(" return 0; }", "stop")]
    sent = []
    monkeypatch.setattr(lm_module.litellm, "completion", lambda **kw: sent.append(kw["messages"]) or replies.pop(0))
    tracer = RecordingTracer()

    pred = LM(model="fake/model").complete([{"role": "user", "content": "write main"}], tracer=tracer)

    assert pred.output == "int main() { return 0; }"
    assert pred.finish_reason == "stop"
    assert pred.usage["completion_tokens"] == 10
    assert sent[1][-2] == {"role": "assistant", "content": "int main() {"}
    assert sent[1][-1]["content"] == lm_module.CONTINUE_PROMPT
    responses = [e for e in tracer.events if e.event == "llm.response"]
    assert [(e.attempt, e.finish_reason) for e in responses] == [("initial", "length"), ("continuation", "stop")]


def test_continuations_are_bounded(monkeypatch):
    monkeypatch.setattr(lm_module.litellm, "completion", lambda **kw: _response("x", "length"))

    pred = LM(model="fake/model").complete([{"role": "user", "content": "go"}])

    assert pred.output == "x" * (lm_module.MAX_CONTINUATIONS + 1)
    assert pred.finish_reason == "length"


def test_cut_off_structured_answer_raises_without_a_repair_retry(monkeypatch):
    calls = []
    monkeypatch.setattr(
        lm_module.litellm, "completion", lambda **kw: calls.append(1) or _response('{"file_path": "a.cpp", "code": "int', "length")
    )
    tracer = RecordingTracer()

    with pytest.raises(LMOutputTruncated):
        LM(model="fake/model").complete([{"role": "user", "content": "go"}], response_model=_Patch, tracer=tracer)

    assert len(calls) == 1  # the repair retry would hit the same limit
    assert [e.stage for e in tracer.events if e.event == "llm.error"] == ["truncated"]


def test_one_cut_off_candidate_of_several_is_dropped(monkeypatch):
    replies = [_response('{"file_path": "a.cpp", "code": "x', "length"), _response('{"file_path": "a.cpp", "code": "ok"}')]
    monkeypatch.setattr(lm_module.litellm, "completion", lambda **kw: replies.pop(0))

    preds = LM(model="fake/model").complete([{"role": "user", "content": "go"}], response_model=_Patch, n=2)

    assert [p.output.code for p in preds] == ["ok"]


def test_finish_reason_survives_the_cache(monkeypatch):
    from cppagent.cache.memory import MemoryCache

    monkeypatch.setattr(lm_module.litellm, "completion", lambda **kw: _response("hi", "stop"))
    lm = LM(model="fake/model", cache=MemoryCache())
    lm.complete([{"role": "user", "content": "q"}])
    monkeypatch.setattr(lm_module.litellm, "completion", lambda **kw: pytest.fail("should be cached"))

    assert lm.complete([{"role": "user", "content": "q"}]).finish_reason == "stop"


def test_chat_turn_reports_truncation(monkeypatch):
    monkeypatch.setattr(lm_module.litellm, "completion", lambda **kw: _response("partial", "length"))

    turn = LM(model="fake/model").chat([{"role": "user", "content": "q"}])

    assert turn.truncated and turn.finish_reason == "length"


def test_output_token_limit_of_deepseek_and_unknown_models():
    assert output_token_limit("deepseek/deepseek-chat") == 8192
    assert output_token_limit("nobody/no-such-model") is None


# --- split output: pure helpers ---------------------------------------------------------


def _fn(name: str) -> PlannedFunction:
    return PlannedFunction(name=name, signature=f"int {name}(int x);", contract=f"{name} of x")


def test_files_are_ordered_by_dependency_and_cycles_do_not_hang():
    a = PlannedFile(path="src/a.cpp", depends_on=["include/a.h"])
    h = PlannedFile(path="include/a.h")
    m = PlannedFile(path="src/main.cpp", depends_on=["include/a.h", "src/a.cpp", "missing.h"])
    assert [f.path for f in order_files([m, a, h])] == ["include/a.h", "src/a.cpp", "src/main.cpp"]

    x = PlannedFile(path="x", depends_on=["y"])
    y = PlannedFile(path="y", depends_on=["x"])
    assert [f.path for f in order_files([x, y])] == ["x", "y"]


def test_large_files_are_split_into_groups_of_functions():
    f = PlannedFile(path="big.cpp", functions=[_fn(f"f{i}") for i in range(5)], estimated_lines=700)
    parts = split_file(f, part_lines=300)
    assert [[fn.name for fn in p.functions] for p in parts] == [["f0", "f1"], ["f2", "f3"], ["f4"]]
    assert [(p.first, p.last) for p in parts] == [(True, False), (False, False), (False, True)]
    assert len(split_file(PlannedFile(path="CMakeLists.txt", estimated_lines=900))) == 1


def test_part_answers_lose_fences_and_keep_interface_changes():
    text = f"Here it is:\n```cpp\nint f(int x) {{ return x; }}\n```\n{INTERFACE_MARKER}\n- int g(long y);  // new helper\n"
    code, changes = parse_part(text)
    assert code == "int f(int x) { return x; }"
    assert changes == ["int g(long y);  // new helper"]
    assert strip_fence("```\nunclosed\n") == "unclosed"
    assert strip_fence("plain") == "plain"


# --- split output: the writer -----------------------------------------------------------


SKELETON = OutputSkeleton(
    overview="sum library",
    shared_declarations="constexpr int LIMIT = 10;",
    files=[
        PlannedFile(path="src/sum.cpp", purpose="sums", depends_on=["include/sum.h"], functions=[_fn("sum"), _fn("twice")], estimated_lines=40),
        PlannedFile(path="include/sum.h", purpose="declarations", functions=[_fn("sum"), _fn("twice")], estimated_lines=10),
    ],
)


def _state(root: str):
    lm = FakeLM()
    tracer = RecordingTracer()
    state = build_test_state(CPPProject(root_dir=root), tracer=tracer)
    state.model_registry.register("coder", lm)
    return state, lm, tracer


def _task(**metadata) -> Task:
    return Task(id="1", description="write the sum library", type=TaskType.GENERATE_CODE, metadata=metadata)


def _user(call) -> str:
    return next(m["content"] for m in call["messages"] if m["role"] == "user")


def test_parts_are_written_in_dependency_order_and_see_what_they_use(tiny_cpp_project):
    state, lm, tracer = _state(tiny_cpp_project)
    lm.queue(Prediction(output=SKELETON, usage={"completion_tokens": 50}))
    lm.queue(Prediction(output="#pragma once\nint sum(int x);\nint twice(int x);", usage={"completion_tokens": 20}))
    lm.queue(Prediction(output='```cpp\n#include "sum.h"\nint sum(int x) { return x; }\nint twice(int x) { return 2 * x; }\n```'))

    pred = generate_in_parts(_task(), CollectedContext(), state, reason="test")

    out: CodePatchPrediction = pred.output
    assert out.strategy == "write_file" and out.file_path == "include/sum.h"
    assert [(f.file_path, f.content) for f in out.additional_files] == [
        ("src/sum.cpp", '#include "sum.h"\nint sum(int x) { return x; }\nint twice(int x) { return 2 * x; }\n')
    ]
    assert pred.usage["completion_tokens"] == 70
    header_prompt, source_prompt = _user(lm.calls[1]), _user(lm.calls[2])
    for prompt in (header_prompt, source_prompt):  # the shared interface goes to every part
        assert "constexpr int LIMIT = 10;" in prompt and "int twice(int x);  // twice of x" in prompt
    assert "Called from: src/sum.cpp" in header_prompt
    assert "// ===== include/sum.h =====\n#pragma once" in source_prompt  # the header it uses, in full
    assert lm.calls[1]["response_model"] is None  # parts are plain text, so LM can continue them
    assert [e.event for e in tracer.events if e.event.startswith("output.")] == ["output.plan", "output.part", "output.part"]


def test_a_part_still_cut_off_is_split_in_two(tiny_cpp_project):
    state, lm, tracer = _state(tiny_cpp_project)
    lm.queue(Prediction(output=OutputSkeleton(files=[PlannedFile(path="src/sum.cpp", functions=[_fn("sum"), _fn("twice")])])))
    lm.queue(Prediction(output="int sum(int x) { ret", finish_reason="length"))
    lm.queue(Prediction(output="int sum(int x) { return x; }"))
    lm.queue(Prediction(output="int twice(int x) { return 2 * x; }"))

    out = generate_in_parts(_task(), CollectedContext(), state).output

    assert out.code == "int sum(int x) { return x; }\n\nint twice(int x) { return 2 * x; }\n"
    assert "Write only these functions (no includes or declarations already there): twice" in _user(lm.calls[3])
    assert "// ===== src/sum.cpp so far =====\nint sum(int x) { return x; }" in _user(lm.calls[3])
    assert [e.resplit for e in tracer.events if e.event == "output.part"] == [True, False, False]


def test_an_interface_change_rewrites_the_file_that_owns_it(tiny_cpp_project):
    state, lm, _ = _state(tiny_cpp_project)
    lm.queue(Prediction(output=SKELETON))
    lm.queue(Prediction(output="int sum(int x);\nint twice(int x);"))
    lm.queue(Prediction(output=f"long sum(long x) {{ return x; }}\nint twice(int x) {{ return 2 * x; }}\n{INTERFACE_MARKER}\nlong sum(long x);  // widened"))
    lm.queue(Prediction(output="long sum(long x);\nint twice(int x);"))

    out = generate_in_parts(_task(), CollectedContext(), state).output

    assert out.code == "long sum(long x);\nint twice(int x);\n"
    rewrite_prompt = _user(lm.calls[3])
    assert "Changes made by parts already written (these override the plan above):\n- long sum(long x);  // widened" in rewrite_prompt
    assert "as written before (write it again so it matches the changes)" in rewrite_prompt
    assert len(lm.calls) == 4  # rewritten once, not again


def test_candidates_fall_back_to_parts_when_every_candidate_is_cut_off(tiny_cpp_project):
    state, lm, tracer = _state(tiny_cpp_project)
    lm.queue(LMOutputTruncated("cut off at 8192 tokens"))
    lm.queue(Prediction(output=OutputSkeleton(files=[PlannedFile(path="src/extra.cpp", functions=[_fn("f")])])))
    lm.queue(Prediction(output="int f(int x) { return x; }"))

    candidates = candidates_with_retry(_task(), CollectedContext(), state)

    assert len(candidates) == 1 and candidates[0].output.file_path == "src/extra.cpp"
    assert next(e for e in tracer.events if e.event == "output.plan").reason == "cut off at 8192 tokens"


def test_split_output_metadata_skips_the_single_answer(tiny_cpp_project):
    state, lm, _ = _state(tiny_cpp_project)
    lm.queue(Prediction(output=OutputSkeleton(files=[PlannedFile(path="src/extra.cpp")])))
    lm.queue(Prediction(output="int f() { return 1; }"))

    candidates = candidates_with_retry(_task(split_output=True), CollectedContext(), state)

    assert lm.calls[0]["response_model"] is OutputSkeleton
    assert candidates[0].output.code == "int f() { return 1; }\n"


# --- ToolAgent --------------------------------------------------------------------------


def test_tool_agent_is_told_when_a_turn_is_cut_off(tiny_cpp_project):
    from cppagent import ModelRegistry, Role
    from cppagent.toolagent import ToolAgent
    from cppagent.toolagent.loop import TRUNCATED_NOTE

    lm = FakeLM()
    lm.queue(ChatTurn(text="Here is the whole file: int ma", finish_reason="length", usage={"completion_tokens": 8192}))
    lm.queue(ChatTurn(text="done"))
    models = ModelRegistry()
    models.register(Role.TOOL, lm)

    result = ToolAgent(project=CPPProject(root_dir=tiny_cpp_project), models=models, tracer=RecordingTracer()).run(Task(description="x"))

    assert result.success
    last = lm.calls[-1]["messages"][-1]
    assert last["role"] == "user" and last["content"] == TRUNCATED_NOTE.format(tokens=8192)
