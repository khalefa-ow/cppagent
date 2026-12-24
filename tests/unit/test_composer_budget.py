from cppagent.project.context import CollectedContext, CodePieceRef, SymbolRef, TaskResultSummary
from cppagent.prompts.composer import _allocate_budget, compose
from cppagent.prompts.selector import PromptSelection
from cppagent.task import Task, TaskType


def _selection() -> PromptSelection:
    return PromptSelection(main_prompt="You are an expert.", main_prompt_id="generic_task")


def test_allocate_budget_under_budget_returns_naive_join():
    sections = [(0, "first"), (1, "second")]
    assert _allocate_budget(sections, 1000) == "first\n\nsecond"


def test_allocate_budget_drops_lowest_priority_first():
    sections = [(0, "A" * 50), (5, "B" * 50)]
    result = _allocate_budget(sections, 60)
    assert "A" * 50 in result
    assert "B" not in result


def test_allocate_budget_truncates_the_first_section_that_overflows():
    sections = [(0, "A" * 30), (1, "B" * 100)]
    result = _allocate_budget(sections, 100)
    assert "A" * 30 in result
    assert "truncated" in result
    assert len(result) <= 100


def test_allocate_budget_drops_section_entirely_when_too_little_budget_remains_to_truncate():
    sections = [(0, "A" * 30), (1, "B" * 100)]
    result = _allocate_budget(sections, 50)
    assert "A" * 30 in result
    assert "B" not in result
    assert "truncated" not in result
    assert len(result) <= 50


def test_allocate_budget_never_exceeds_max_chars_across_sizes():
    sections = [(0, "task " * 20), (1, "diag " * 500), (5, "prev " * 500)]
    for budget in (50, 200, 1000, 5000, 100_000):
        result = _allocate_budget(sections, budget)
        assert len(result) <= budget


def test_compose_under_budget_matches_full_content():
    ctx = CollectedContext(diagnostics=["a compile error at line 5"])
    task = Task(id="1", description="fix it")
    messages = compose(_selection(), ctx, task, max_chars=12_000)
    assert "Diagnostics/feedback" in messages[1]["content"]
    assert "a compile error at line 5" in messages[1]["content"]


def test_compose_over_budget_protects_diagnostics_over_previous_results():
    huge_previous = [
        TaskResultSummary(task_id=f"1.{i}", description="irrelevant prior step", success=True, summary="x" * 200)
        for i in range(20)
    ]
    ctx = CollectedContext(
        diagnostics=["THE ACTUAL COMPILE ERROR: foo.cpp:12: expected ';'"],
        previous_results=huge_previous,
    )
    task = Task(id="1", description="fix it", type=TaskType.FIX_CODE)
    messages = compose(_selection(), ctx, task, max_chars=600)

    user = messages[1]["content"]
    assert "THE ACTUAL COMPILE ERROR" in user
    assert len(user) <= 600


def test_compose_diagnostics_alone_too_large_still_gets_truncated():
    ctx = CollectedContext(diagnostics=["E" * 5000])
    task = Task(id="1", description="fix it")
    messages = compose(_selection(), ctx, task, max_chars=300)
    user = messages[1]["content"]
    assert len(user) <= 300
    # task description (priority 0) still wins out over diagnostics (priority 1) when both compete
    assert "Task: fix it" in user


def test_compose_never_exceeds_max_chars_general_invariant():
    ctx = CollectedContext(
        symbols=[SymbolRef(name="Foo", kind="class")],
        code_pieces=[CodePieceRef(name="Foo::bar", kind="method", source_text="void bar() {}" * 50)],
        dependencies=["Baz", "Qux"],
        previous_results=[TaskResultSummary(task_id="1.1", description="x", success=True, summary="y" * 100)],
        diagnostics=["error: something broke" * 20],
    )
    task = Task(id="1", description="a reasonably long task description " * 5, expected_output="works")
    for budget in (100, 500, 2000, 8000):
        messages = compose(_selection(), ctx, task, max_chars=budget)
        assert len(messages[1]["content"]) <= budget
