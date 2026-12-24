import json
from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("dspy")

import cppagent.llm.lm as lm_module  # noqa: E402
from cppagent import LM, CPPProject, ModelRegistry, Role, Task  # noqa: E402
from cppagent.dspyagent import DSPyCodeAgent  # noqa: E402
from cppagent.llm.gate import LLMAborted  # noqa: E402
from cppagent.validation.compare import ComparisonMode, ComparisonSpec  # noqa: E402
from cppagent.validation.harness import ValidationSpec, ValidationType  # noqa: E402

from tests.fakes import RecordingTracer  # noqa: E402


def act(tool: str, args: dict | None = None) -> str:
    """One ReAct step in dspy's chat format: a thought, the tool to call and its JSON args."""
    return (
        f"[[ ## next_thought ## ]]\nnext step\n\n[[ ## next_tool_name ## ]]\n{tool}\n\n"
        f"[[ ## next_tool_args ## ]]\n{json.dumps(args or {})}\n\n[[ ## completed ## ]]"
    )


def extract(summary: str) -> str:
    """The ChainOfThought extract step that follows `finish`."""
    return f"[[ ## reasoning ## ]]\ndone\n\n[[ ## summary ## ]]\n{summary}\n\n[[ ## completed ## ]]"


def fix_bug(project_dir: str) -> str:
    src = (Path(project_dir) / "src" / "math_utils.cpp").read_text()
    return act("write_file", {"path": "src/math_utils.cpp", "content": src.replace("i < b", "i <= b")})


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


def make_agent(project_dir: str, lm: LM, tracer=None) -> DSPyCodeAgent:
    models = ModelRegistry()
    models.register(Role.DSPY, lm)
    return DSPyCodeAgent(project=CPPProject(root_dir=project_dir), models=models, tracer=tracer, max_iters=4)


@pytest.mark.requires_cmake
def test_dspy_agent_fixes_the_bug_and_the_framework_verifies_it(tiny_cpp_project, scripted):
    scripted.replies += [fix_bug(tiny_cpp_project), act("check"), act("finish"), extract("made the range inclusive")]

    agent = make_agent(tiny_cpp_project, scripted.lm)
    result = agent.run(make_task())

    assert result.success, result
    assert result.output["summary"] == "made the range inclusive"
    assert result.artifacts == ["src/math_utils.cpp"]
    assert all(v.passed for v in result.validation_results)
    assert agent.last_usage["by_role"]["dspy"]["calls"] == 4
    # the step after check() saw its result in the trajectory
    assert "'passed': True" in scripted.sent[2][-1]["content"] or '"passed": true' in scripted.sent[2][-1]["content"]

    trace = Path(tiny_cpp_project) / ".cppagent" / "traces" / "run_000001.jsonl"
    events = [json.loads(line) for line in trace.read_text().splitlines()]
    kinds = [e["event"] for e in events]
    assert kinds[0] == "run.start" and kinds[-1] == "run.finish"
    assert {"llm.request", "llm.response", "tool.request", "validation.result"} <= set(kinds)
    assert trace.with_suffix(".html").exists()


@pytest.mark.requires_cmake
def test_dspy_agent_repairs_a_failed_attempt_with_the_failure_in_the_task(tiny_cpp_project, scripted):
    scripted.replies += [
        act("finish"), extract("nothing to do"),  # attempt 1: leaves the bug in
        fix_bug(tiny_cpp_project), act("finish"), extract("fixed"),  # attempt 2: repair task 1.1
    ]
    tracer = RecordingTracer()

    result = make_agent(tiny_cpp_project, scripted.lm, tracer).run(make_task(max_attempts=2))

    assert result.success and result.task_id == "1" and result.attempt == 2
    assert [c.task_id for c in result.child_results] == ["1.1"]
    repair_prompt = scripted.sent[2][-1]["content"]
    assert "Latest failure" in repair_prompt and "compare_output" in repair_prompt
    repairs = [e for e in tracer.events if e.event == "repair.created"]
    assert [(e.parent_task_id, e.repair_task_id) for e in repairs] == [("1", "1.1")]
    assert {e.task_id for e in tracer.events if e.event == "llm.request"} == {"1", "1.1"}


def test_dspy_tools_respect_allowed_tools(tiny_cpp_project, scripted):
    scripted.replies += [act("write_file", {"path": "x.txt", "content": "x"}), act("finish"), extract("could not write")]
    tracer = RecordingTracer()
    task = Task(description="Write x.txt", allowed_tools=["find_symbol"])

    result = make_agent(tiny_cpp_project, scripted.lm, tracer).run(task)

    assert result.success  # no validation declared
    assert "Execution error in write_file" in scripted.sent[1][-1]["content"]
    assert not (Path(tiny_cpp_project) / "x.txt").exists()
    assert [e.tool for e in tracer.events if e.event == "tool.denied"] == ["apply_patch"]


def test_an_aborted_llm_call_ends_the_run_instead_of_starting_a_repair(tiny_cpp_project, scripted):
    class AbortingGate:
        def review_request(self, messages, meta):
            raise LLMAborted("aborted by reviewer")

        def review_response(self, messages, text, meta):
            return text

    scripted.lm.gate = AbortingGate()
    tracer = RecordingTracer()

    with pytest.raises(LLMAborted):
        make_agent(tiny_cpp_project, scripted.lm, tracer).run(make_task(max_attempts=3))

    assert scripted.sent == []
    assert not [e for e in tracer.events if e.event == "repair.created"]
    assert tracer.events[-1].event == "run.finish" and not tracer.events[-1].success
