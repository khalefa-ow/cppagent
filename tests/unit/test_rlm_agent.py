import json
import shutil
from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("dspy")

from dspy.lm15 import Message, Request  # noqa: E402

import cppagent.llm.lm as lm_module  # noqa: E402
from cppagent import LM, CPPProject, ModelRegistry, Role, Task  # noqa: E402
from cppagent.rlm import RLMCodeAgent  # noqa: E402
from cppagent.rlm.engine import CallContext, LMEngine  # noqa: E402
from cppagent.validation.compare import ComparisonMode, ComparisonSpec  # noqa: E402
from cppagent.validation.harness import ValidationSpec, ValidationType  # noqa: E402

from tests.fakes import RecordingTracer  # noqa: E402

needs_deno = pytest.mark.skipif(shutil.which("deno") is None, reason="dspy.RLM's default sandbox needs Deno")

FIX_BUG = """\
src = read_file("src/math_utils.cpp")
write_file("src/math_utils.cpp", src.replace("i < b", "i <= b"))
print(check())"""


def step(code: str) -> str:
    """One REPL iteration in dspy's chat format: reasoning, then the code to run."""
    return f"[[ ## reasoning ## ]]\nnext step\n\n[[ ## code ## ]]\n```python\n{code}\n```\n\n[[ ## completed ## ]]"


@pytest.fixture
def scripted(monkeypatch):
    """A real LM whose provider returns the queued replies in order; `sent` records each
    call's messages."""
    replies: list[str] = []
    sent: list[list[dict]] = []

    def completion(**kwargs):
        sent.append(kwargs["messages"])
        if not replies:
            raise AssertionError("model called with nothing queued")
        usage = SimpleNamespace(prompt_tokens=10, completion_tokens=5, total_tokens=15)
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=replies.pop(0)))], usage=usage)

    monkeypatch.setattr(lm_module.litellm, "completion", completion)
    return SimpleNamespace(lm=LM(model="fake/model"), replies=replies, sent=sent)


def make_task(max_attempts: int = 1) -> Task:
    return Task(
        description="Make tiny_app print the sum of 1..10.",
        inputs={"target_name": "tiny_app"},
        validation=[
            ValidationSpec(type=ValidationType.COMPILE),
            ValidationSpec(
                type=ValidationType.COMPARE_OUTPUT,
                config=ComparisonSpec(mode=ComparisonMode.EXACT, actual="$run_output", expected="gold_output.txt").model_dump(),
            ),
        ],
        max_attempts=max_attempts,
    )


def make_agent(project_dir: str, lm: LM, tracer=None) -> RLMCodeAgent:
    models = ModelRegistry()
    models.register(Role.RLM, lm)
    return RLMCodeAgent(project=CPPProject(root_dir=project_dir), models=models, tracer=tracer, max_iters=4)


def test_engine_sends_system_and_messages_through_lm_and_traces_the_task(scripted):
    scripted.replies.append("hi")
    tracer = RecordingTracer()
    engine = LMEngine(scripted.lm, "rlm", CallContext(tracer=tracer, run_id="r", task_id="1.2"))

    response = engine.complete(Request(model="fake", system="sys", messages=(Message.user("q"),)))

    assert response.message.parts[0].text == "hi"
    assert response.usage.total_tokens == 15
    assert scripted.sent == [[{"role": "system", "content": "sys"}, {"role": "user", "content": "q"}]]
    assert [(e.event, e.task_id, e.role) for e in tracer.events] == [
        ("llm.request", "1.2", "rlm"),
        ("llm.response", "1.2", "rlm"),
    ]


@needs_deno
@pytest.mark.requires_cmake
def test_rlm_agent_fixes_the_bug_and_the_framework_verifies_it(tiny_cpp_project, scripted):
    scripted.replies += [step(FIX_BUG), step('SUBMIT(summary="made the range inclusive")')]

    agent = make_agent(tiny_cpp_project, scripted.lm)
    result = agent.run(make_task())

    assert result.success, result
    assert result.output["summary"] == "made the range inclusive"
    assert result.artifacts == ["src/math_utils.cpp"]
    assert all(v.passed for v in result.validation_results)
    assert agent.last_usage["by_role"]["rlm"]["calls"] == 2
    # the second iteration saw what check() printed after the fix
    assert "'passed': True" in scripted.sent[1][-1]["content"]

    trace = Path(tiny_cpp_project) / ".cppagent" / "traces" / "run_000001.jsonl"
    events = [json.loads(line) for line in trace.read_text().splitlines()]
    kinds = [e["event"] for e in events]
    assert kinds[0] == "run.start" and kinds[-1] == "run.finish"
    assert {"llm.request", "llm.response", "tool.request", "validation.result"} <= set(kinds)
    assert [e["tool"] for e in events if e["event"] == "tool.request"] == ["apply_patch"]
    assert trace.with_suffix(".html").exists()


@needs_deno
@pytest.mark.requires_cmake
def test_rlm_agent_repairs_a_failed_attempt_with_the_failure_in_the_task(tiny_cpp_project, scripted):
    scripted.replies += [
        step('SUBMIT(summary="nothing to do")'),  # attempt 1: leaves the bug in
        step(FIX_BUG),  # attempt 2: repair task 1.1
        step('SUBMIT(summary="fixed")'),
    ]
    tracer = RecordingTracer()

    result = make_agent(tiny_cpp_project, scripted.lm, tracer).run(make_task(max_attempts=2))

    assert result.success and result.task_id == "1" and result.attempt == 2
    assert [c.task_id for c in result.child_results] == ["1.1"]
    repair_prompt = scripted.sent[1][-1]["content"]
    assert "Latest failure" in repair_prompt and "compare_output" in repair_prompt
    repairs = [e for e in tracer.events if e.event == "repair.created"]
    assert [(e.parent_task_id, e.repair_task_id) for e in repairs] == [("1", "1.1")]
    assert {e.task_id for e in tracer.events if e.event == "llm.request"} == {"1", "1.1"}


@needs_deno
def test_rlm_agent_fails_when_attempts_are_used_up(tiny_cpp_project, scripted):
    scripted.replies.append(step('SUBMIT(summary="nothing to do")'))
    task = make_task()
    task.validation = [ValidationSpec(
        type=ValidationType.COMPARE_OUTPUT,
        config=ComparisonSpec(mode=ComparisonMode.EXACT, actual="45\n", expected="gold_output.txt").model_dump(),
    )]

    result = make_agent(tiny_cpp_project, scripted.lm, RecordingTracer()).run(task)

    assert not result.success
    assert result.child_results == []
    assert not result.validation_results[0].passed


@needs_deno
def test_rlm_tools_respect_allowed_tools(tiny_cpp_project, scripted):
    scripted.replies += [
        step('try:\n    write_file("x.txt", "x")\nexcept Exception as e:\n    print("DENIED", e)'),
        step('SUBMIT(summary="could not write")'),
    ]
    tracer = RecordingTracer()
    task = Task(description="Write x.txt", allowed_tools=["find_symbol"])

    result = make_agent(tiny_cpp_project, scripted.lm, tracer).run(task)

    assert result.success  # no validation declared
    assert "DENIED" in scripted.sent[1][-1]["content"]
    assert not (Path(tiny_cpp_project) / "x.txt").exists()
    assert [e.tool for e in tracer.events if e.event == "tool.denied"] == ["apply_patch"]


@needs_deno
def test_llm_query_subcalls_are_traced_under_the_sub_role_and_the_task(tiny_cpp_project, scripted):
    scripted.replies += [
        step('print("SUB:", llm_query("What is 2+2? Answer with the number only."))'),
        "4",  # the llm_query() sub-call
        step('SUBMIT(summary="asked a sub-question")'),
    ]
    tracer = RecordingTracer()

    agent = make_agent(tiny_cpp_project, scripted.lm, tracer)
    result = agent.run(Task(description="Ask a sub-question"))

    assert result.success, result
    calls = [(e.event, e.role, e.task_id) for e in tracer.events if e.event in ("llm.request", "llm.response")]
    assert ("llm.request", "rlm_sub", "1") in calls and ("llm.response", "rlm_sub", "1") in calls
    sub_request = next(e for e in tracer.events if e.event == "llm.request" and e.role == "rlm_sub")
    assert "What is 2+2?" in sub_request.messages[-1]["content"]
    assert "SUB: 4" in scripted.sent[2][-1]["content"]  # the main model saw the sub-call's answer
    assert agent.last_usage["by_role"]["rlm_sub"]["calls"] == 1
