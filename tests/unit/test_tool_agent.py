import json
from pathlib import Path

import pytest

from cppagent import CPPProject, ModelRegistry, Role, Task
from cppagent.llm.lm import ChatTurn, ToolCall
from cppagent.toolagent import AgentConfig, AgentHooks, ToolAgent
from cppagent.toolagent.compact import split_index
from cppagent.validation.compare import ComparisonMode, ComparisonSpec
from cppagent.validation.harness import ValidationSpec, ValidationType

from tests.fakes import FakeLM, RecordingTracer

FIXED = "for (int i = a; i <= b; ++i) {"
BUGGY = "for (int i = a; i < b; ++i) {"


def turn(text: str = "", *calls: tuple[str, dict | str]) -> ChatTurn:
    return ChatTurn(
        text=text,
        tool_calls=[
            ToolCall(id=f"c{i}", name=name, arguments=args if isinstance(args, str) else json.dumps(args))
            for i, (name, args) in enumerate(calls)
        ],
        usage={"prompt_tokens": 100, "completion_tokens": 5, "total_tokens": 105},
    )


def make_task(max_attempts: int = 1, **kwargs) -> Task:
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
        **kwargs,
    )


def make_agent(root: str, lm: FakeLM, sub: FakeLM | None = None, tracer=None, hooks=None, **config) -> ToolAgent:
    models = ModelRegistry()
    models.register(Role.TOOL, lm)
    if sub is not None:
        models.register(Role.TOOL_SUB, sub)
    return ToolAgent(
        project=CPPProject(root_dir=root),
        models=models,
        tracer=tracer if tracer is not None else RecordingTracer(),
        config=AgentConfig(**config),
        hooks=hooks,
    )


def tool_results(call: dict) -> list[str]:
    return [m["content"] for m in call["messages"] if m["role"] == "tool"]


def offered(call: dict) -> set[str]:
    return {t["function"]["name"] for t in call["tools"] or []}


# --- tools ------------------------------------------------------------------


def test_read_edit_write_rules(tiny_cpp_project):
    lm = FakeLM()
    lm.queue(turn("", ("Edit", {"file_path": "src/math_utils.cpp", "old_string": BUGGY, "new_string": FIXED})))
    lm.queue(turn("", ("Read", {"file_path": "src/math_utils.cpp", "offset": 5, "limit": 1})))
    lm.queue(turn("", ("Edit", {"file_path": "src/math_utils.cpp", "old_string": "x_", "new_string": "y_"})))
    lm.queue(turn("", ("Write", {"file_path": "src/main.cpp", "content": "x"})))
    lm.queue(turn("", ("Write", {"file_path": "../escape.txt", "content": "x"})))
    lm.queue(turn("", ("Edit", {"file_path": "src/math_utils.cpp", "old_string": BUGGY, "new_string": FIXED})))
    lm.queue(turn("", ("Write", {"file_path": "notes/new.txt", "content": "hello"})))
    lm.queue(turn("done"))

    result = make_agent(tiny_cpp_project, lm).run(Task(description="fix it"))

    results = tool_results(lm.calls[-1])
    assert results[0].startswith("Error: Read src/math_utils.cpp before editing it")
    assert results[1] == f"     5\t    {BUGGY}  // bug: excludes b; should be i <= b for an inclusive range\n… 10 more lines (read on with offset=6)"
    assert "occurs" in results[2] and "replace_all" in results[2]
    assert "Read it before overwriting it" in results[3]
    assert "outside the project root" in results[4]
    assert results[5] == "Edited src/math_utils.cpp: replaced 1 occurrence(s)."
    assert FIXED in (Path(tiny_cpp_project) / "src/math_utils.cpp").read_text()
    assert (Path(tiny_cpp_project) / "notes/new.txt").read_text() == "hello\n"
    assert result.success and result.output["summary"] == "done"
    assert result.artifacts == ["notes/new.txt", "src/math_utils.cpp"]


def test_glob_grep_and_bash(tiny_cpp_project):
    (Path(tiny_cpp_project) / "build").mkdir()
    (Path(tiny_cpp_project) / "build" / "junk.cpp").write_text("sum_range")
    lm = FakeLM()
    lm.queue(turn(
        "",
        ("Glob", {"pattern": "**/*.cpp"}),
        ("Grep", {"pattern": "SUM_RANGE", "ignore_case": True, "files_only": True}),
        ("Bash", {"command": "echo hi && echo oops >&2"}),
        ("Bash", {"command": "git push origin main"}),
    ))
    lm.queue(turn("done"))
    tracer = RecordingTracer()

    make_agent(tiny_cpp_project, lm, tracer=tracer).run(Task(description="look"))

    glob, grep, bash, denied = tool_results(lm.calls[-1])
    assert glob == "src/main.cpp\nsrc/math_utils.cpp"
    assert grep.splitlines() == ["include/math_utils.h", "src/main.cpp", "src/math_utils.cpp"]
    assert bash == "exit code 0\nhi\n[stderr]\noops"
    assert denied.startswith("Permission denied: the command matches the deny rule")
    assert [e.tool for e in tracer.events if e.event == "tool.denied"] == ["Bash"]


def test_bad_arguments_and_unknown_tools_are_reported_to_the_model(tiny_cpp_project):
    lm = FakeLM()
    lm.queue(turn("", ("Read", "{not json"), ("Read", {"path": "x"}), ("Teleport", {})))
    lm.queue(turn("ok"))

    make_agent(tiny_cpp_project, lm).run(Task(description="x"))

    bad_json, bad_schema, unknown = tool_results(lm.calls[-1])
    assert bad_json.startswith("Error: invalid arguments for Read")
    assert "'file_path' is a required property" in bad_schema
    assert unknown.startswith("Error: no tool named 'Teleport'")


def test_allowed_tools_narrow_what_is_offered(tiny_cpp_project):
    lm = FakeLM()
    lm.queue(turn("", ("Write", {"file_path": "x.txt", "content": "x"})))
    lm.queue(turn("could not write"))
    tracer = RecordingTracer()

    result = make_agent(tiny_cpp_project, lm, tracer=tracer).run(Task(description="Write x.txt", allowed_tools=["find_symbol"]))

    assert offered(lm.calls[0]) == {"Read", "Glob", "Grep", "AskUserQuestion", "EnterPlanMode", "Agent", "FindSymbol"}
    assert result.success  # no validation declared
    assert not (Path(tiny_cpp_project) / "x.txt").exists()
    assert [e.tool for e in tracer.events if e.event == "tool.denied"] == ["Write"]


def test_turn_limit_fails_the_attempt(tiny_cpp_project):
    lm = FakeLM()
    for _ in range(2):
        lm.queue(turn("", ("Glob", {"pattern": "*"})))

    result = make_agent(tiny_cpp_project, lm, max_turns=2).run(Task(description="x"))

    assert not result.success and "TurnLimitError" in result.error


def test_ask_mode_needs_and_uses_confirm(tiny_cpp_project):
    with pytest.raises(ValueError):
        make_agent(tiny_cpp_project, FakeLM(), permission_mode="ask")
    lm = FakeLM()
    lm.queue(turn("", ("Bash", {"command": "echo hi"}), ("Read", {"file_path": "CMakeLists.txt"})))
    lm.queue(turn("ok"))
    asked = []

    make_agent(
        tiny_cpp_project, lm, hooks=AgentHooks(confirm=lambda tool, args: asked.append(tool) or False), permission_mode="ask"
    ).run(Task(description="x"))

    bash, read = tool_results(lm.calls[-1])
    assert asked == ["Bash"]  # read-only tools are not asked about
    assert bash.startswith("Permission denied: the user declined this call")
    assert read.startswith("     1\t")


# --- prompts, memory ----------------------------------------------------------


def test_prompt_has_instruction_files_memory_and_the_task(tiny_cpp_project, tmp_path):
    (Path(tiny_cpp_project) / "CLAUDE.md").write_text("Use tabs.")
    memory_dir = tmp_path / "mem"
    memory_dir.mkdir()
    (memory_dir / "MEMORY.md").write_text("- [Tabs](tabs.md) — user likes tabs")
    lm = FakeLM()
    lm.queue(turn("", ("Write", {"file_path": str(memory_dir / "x.md"), "content": "fact"})))
    lm.queue(turn("done"))

    make_agent(tiny_cpp_project, lm, memory_dir=str(memory_dir)).run(make_task(max_attempts=1).model_copy(update={"validation": []}))

    system, user = lm.calls[0]["messages"]
    assert "persistent file-based memory" in system["content"] and str(memory_dir) in system["content"]
    assert "Use tabs." in user["content"] and "user likes tabs" in user["content"]
    assert user["content"].endswith("Make tiny_app print the sum of 1..10.")
    assert (memory_dir / "x.md").read_text() == "fact"
    assert "mihaileric" not in system["content"]


# --- the agent: check, repair -------------------------------------------------


@pytest.mark.requires_cmake
def test_agent_fixes_the_bug_and_the_framework_verifies_it(tiny_cpp_project):
    lm = FakeLM()
    lm.queue(turn("Let me look.", ("Read", {"file_path": "src/math_utils.cpp"})))
    lm.queue(turn("", ("Edit", {"file_path": "src/math_utils.cpp", "old_string": BUGGY, "new_string": FIXED})))
    lm.queue(turn("", ("Check", {})))
    lm.queue(turn("Made the range inclusive; the checks pass."))
    tracer = RecordingTracer()
    agent = make_agent(tiny_cpp_project, lm, tracer=tracer)

    result = agent.run(make_task())

    assert result.success, result
    assert result.output["summary"] == "Made the range inclusive; the checks pass."
    assert result.artifacts == ["src/math_utils.cpp"]
    assert "Call Check" in lm.calls[0]["messages"][1]["content"]
    assert {"Build", "Run", "Check"} <= offered(lm.calls[0])
    assert json.loads(tool_results(lm.calls[-1])[-1])["passed"] is True
    tools = [e.tool for e in tracer.events if e.event == "tool.request"]
    assert tools[:3] == ["Read", "Edit", "apply_patch"] and "Check" in tools


@pytest.mark.requires_cmake
def test_repair_continues_the_same_conversation(tiny_cpp_project):
    lm = FakeLM()
    lm.queue(turn("Nothing to do."))  # attempt 1 leaves the bug in
    lm.queue(turn("", ("Read", {"file_path": "src/math_utils.cpp"})))
    lm.queue(turn("", ("Edit", {"file_path": "src/math_utils.cpp", "old_string": BUGGY, "new_string": FIXED})))
    lm.queue(turn("Fixed."))
    tracer = RecordingTracer()

    result = make_agent(tiny_cpp_project, lm, tracer=tracer).run(make_task(max_attempts=2))

    assert result.success and result.attempt == 2
    assert [c.task_id for c in result.child_results] == ["1.1"]
    repair_messages = lm.calls[1]["messages"]
    assert repair_messages[2] == {"role": "assistant", "content": "Nothing to do."}  # same conversation
    assert "Latest failure" in repair_messages[3]["content"] and "compare_output" in repair_messages[3]["content"]
    assert [c["task_id"] for c in lm.calls] == ["1", "1.1", "1.1", "1.1"]
    repairs = [e for e in tracer.events if e.event == "repair.created"]
    assert [(e.parent_task_id, e.repair_task_id) for e in repairs] == [("1", "1.1")]


# --- plan mode ------------------------------------------------------------------


def test_plan_mode_is_read_only_until_the_plan_is_approved(tiny_cpp_project):
    lm = FakeLM()
    lm.queue(turn("", ("Write", {"file_path": "src/main.cpp", "content": "x"}), ("Glob", {"pattern": "src/*"})))
    lm.queue(turn("", ("ExitPlanMode", {})))
    lm.queue(turn("", ("Write", {"file_path": ".cppagent/plans/manual-1.md", "content": "# Plan\nfix it"})))
    lm.queue(turn("", ("ExitPlanMode", {})))
    lm.queue(turn("", ("ExitPlanMode", {})))
    lm.queue(turn("implementing"))
    decisions = ["make it shorter", True]
    tracer = RecordingTracer()
    hooks = AgentHooks(approve_plan=lambda plan: decisions.pop(0))
    agent = ToolAgent(
        project=CPPProject(root_dir=tiny_cpp_project),
        models=_models(lm),
        tracer=tracer,
        config=AgentConfig(plan_mode=True),
        hooks=hooks,
    )

    result = agent.run(Task(description="plan a fix"))

    first = lm.calls[0]
    assert "Plan mode is active" in first["messages"][1]["content"]
    assert offered(first) == {"Read", "Glob", "Grep", "AskUserQuestion", "ExitPlanMode", "Write", "Edit", "Agent", "FindSymbol"}
    results = tool_results(lm.calls[-1])
    assert "the only file you may change is the plan file" in results[0]
    assert "is empty; write your plan there first" in results[2]
    assert "rejected the plan" in results[4] and "make it shorter" in results[4]
    assert "approved your plan" in results[5]
    assert {"Bash", "Build", "EnterPlanMode"} <= offered(lm.calls[-1]) and "ExitPlanMode" not in offered(lm.calls[-1])
    assert result.success and result.artifacts == []  # the plan file is not an artifact
    events = [(e.active, e.approved) for e in tracer.events if e.event == "agent.plan_mode"]
    assert events == [(True, None), (True, False), (False, True)]


def test_ending_in_plan_mode_fails_without_validation(tiny_cpp_project):
    lm = FakeLM()
    lm.queue(turn("Here is my plan."))

    result = make_agent(tiny_cpp_project, lm, plan_mode=True).run(make_task())

    assert not result.success and "ended in plan mode" in result.error
    assert result.validation_results == []


def _models(lm, sub=None):
    models = ModelRegistry()
    models.register(Role.TOOL, lm)
    if sub is not None:
        models.register(Role.TOOL_SUB, sub)
    return models


# --- subagents ------------------------------------------------------------------


def test_explore_subagent_runs_isolated_and_reports_back(tiny_cpp_project):
    lm, sub = FakeLM(), FakeLM()
    brief = "Find where sum_range is defined and report file:line."
    lm.queue(turn("", ("Agent", {"description": "find sum_range", "prompt": brief, "subagent_type": "Explore"})))
    lm.queue(turn("done"))
    sub.queue(turn("", ("Grep", {"pattern": "int sum_range"})))
    sub.queue(turn("src/math_utils.cpp:3"))
    tracer = RecordingTracer()

    make_agent(tiny_cpp_project, lm, sub=sub, tracer=tracer).run(Task(description="x"))

    child_first = sub.calls[0]
    assert child_first["messages"][1]["content"] == brief  # only the brief, not the parent's conversation
    assert "read-only search subagent" in child_first["messages"][0]["content"]
    assert offered(child_first) == {"Read", "Glob", "Grep", "FindSymbol"}
    assert child_first["task_id"] == "1.1" and child_first["role"] == "tool_sub"
    report = tool_results(lm.calls[-1])[0]
    assert report.startswith("src/math_utils.cpp:3") and "has not seen it" in report
    created = [(e.task_id, e.parent_id) for e in tracer.events if e.event == "task.created"]
    assert created == [("1", None), ("1.1", "1")]


def test_general_subagent_cannot_nest_and_its_writes_are_artifacts(tiny_cpp_project):
    lm, sub = FakeLM(), FakeLM()
    lm.queue(turn("", ("Agent", {"description": "write", "prompt": "Write a.txt"})))
    lm.queue(turn("done"))
    sub.queue(turn("", ("Write", {"file_path": "a.txt", "content": "a"})))
    sub.queue(turn("wrote a.txt"))

    result = make_agent(tiny_cpp_project, lm, sub=sub).run(Task(description="x"))

    assert "Agent" not in offered(sub.calls[0]) and "ExitPlanMode" not in offered(sub.calls[0])
    assert "Write" in offered(sub.calls[0])
    assert result.artifacts == ["a.txt"]


# --- compaction -----------------------------------------------------------------


def test_split_never_separates_tool_calls_from_their_results():
    messages = [
        {"role": "system", "content": "s"},
        {"role": "user", "content": "task"},
        {"role": "assistant", "content": None, "tool_calls": [{"id": "a"}, {"id": "b"}]},
        {"role": "tool", "tool_call_id": "a", "content": "1"},
        {"role": "tool", "tool_call_id": "b", "content": "2"},
        {"role": "assistant", "content": "x"},
    ]
    assert split_index(messages, 2, 2) == 2  # would start at a tool result; moves to its assistant message
    assert split_index(messages, 2, 1) == 5


def test_compaction_replaces_old_turns_with_a_summary(tiny_cpp_project):
    lm = FakeLM()
    for i in range(3):
        lm.queue(turn("", ("Read", {"file_path": "src/math_utils.cpp"})))
    lm.queue(turn("<analysis>a</analysis>\n<summary>\n1. Primary Request: fix it\n</summary>"))  # the compaction call
    lm.queue(turn("done"))
    tracer = RecordingTracer()

    make_agent(tiny_cpp_project, lm, tracer=tracer, compact_at_tokens=1000, keep_recent=2).run(Task(description="fix it"))

    compaction = next(c for c in lm.calls if c["role"] == "compact")
    assert compaction["tools"] is None
    assert "[tool call] Read" in compaction["messages"][1]["content"]
    assert "Do NOT call any tools" in compaction["messages"][1]["content"]
    final = lm.calls[-1]["messages"]
    assert final[2]["role"] == "user" and "Primary Request: fix it" in final[2]["content"]
    assert final[2]["content"].startswith("This session is being continued")
    assert final[3]["role"] == "assistant" and final[3].get("tool_calls")  # kept tail starts at a call, not a result
    (event,) = [e for e in tracer.events if e.event == "agent.compact"]
    assert event.tokens_after < event.tokens_before


# --- through the real LM ----------------------------------------------------------


def test_real_lm_trace_records_tool_calls_and_usage(tiny_cpp_project, monkeypatch):
    import copy
    from types import SimpleNamespace

    import cppagent.llm.lm as lm_module
    from cppagent import LM

    replies = [
        [("Grep", {"pattern": "sum_range", "files_only": True})],
        "Found it in three files.",
    ]
    sent = []

    def completion(**kwargs):
        sent.append(copy.deepcopy(kwargs))  # the agent keeps appending to the list it passed
        reply = replies.pop(0)
        calls = [] if isinstance(reply, str) else [
            SimpleNamespace(id=f"c{i}", function=SimpleNamespace(name=n, arguments=json.dumps(a))) for i, (n, a) in enumerate(reply)
        ]
        message = SimpleNamespace(content=reply if isinstance(reply, str) else None, tool_calls=calls or None)
        usage = SimpleNamespace(prompt_tokens=10, completion_tokens=5, total_tokens=15)
        return SimpleNamespace(choices=[SimpleNamespace(message=message)], usage=usage)

    monkeypatch.setattr(lm_module.litellm, "completion", completion)
    models = ModelRegistry()
    models.register(Role.TOOL, LM(model="fake/model"))
    agent = ToolAgent(project=CPPProject(root_dir=tiny_cpp_project), models=models)

    result = agent.run(Task(description="where is sum_range?"))

    assert result.success and result.output["summary"] == "Found it in three files."
    assert agent.last_usage["by_role"]["tool"]["calls"] == 2
    assert sent[1]["messages"][-1] == {"role": "tool", "tool_call_id": "c0", "content": "include/math_utils.h\nsrc/main.cpp\nsrc/math_utils.cpp"}
    trace = Path(tiny_cpp_project) / ".cppagent" / "traces" / "run_000001.jsonl"
    events = [json.loads(line) for line in trace.read_text().splitlines()]
    (first_response, _) = [e for e in events if e["event"] == "llm.response"]
    assert first_response["tool_calls"][0]["name"] == "Grep"
    (tool_result,) = [e for e in events if e["event"] == "tool.result"]
    assert tool_result["tool"] == "Grep" and "src/main.cpp" in tool_result["output"]
    html = trace.with_suffix(".html").read_text()
    assert "Grep" in html
