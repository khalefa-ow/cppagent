from pathlib import Path

from cppagent.project.context import CollectedContext, CodePieceRef
from cppagent.prompts.registry import PromptRegistry
from cppagent.prompts.selector import RuleBasedPromptSelector
from cppagent.task import Task, TaskType

SEED_PATH = Path(__file__).parents[2] / "cppagent" / "prompts" / "prompts.json"


class _FakeCodebase:
    def __init__(self, std_display="C++17"):
        self._std_display = std_display

    def get_cpp_standard_display(self):
        return self._std_display


class _FakeProject:
    def __init__(self, std_display="C++17"):
        self.codebase = _FakeCodebase(std_display)


class _FakeState:
    def __init__(self, std_display="C++17"):
        self.project = _FakeProject(std_display)


def _selector() -> RuleBasedPromptSelector:
    return RuleBasedPromptSelector(PromptRegistry(str(SEED_PATH)))


def test_fix_code_compile_error_vs_compare_mismatch_select_different_main_prompts():
    selector = _selector()
    state = _FakeState()
    empty_ctx = CollectedContext()

    compile_task = Task(
        id="1", description="fix it", type=TaskType.FIX_CODE, metadata={"diagnostic_kind": "compile_error"}
    )
    mismatch_task = Task(
        id="2", description="fix it", type=TaskType.FIX_CODE, metadata={"diagnostic_kind": "compare_mismatch"}
    )

    compile_selection = selector.select(compile_task, state, empty_ctx)
    mismatch_selection = selector.select(mismatch_task, state, empty_ctx)

    assert compile_selection.main_prompt_id == "compiler_guided_fix"
    assert mismatch_selection.main_prompt_id == "fix_output_mismatch"


def test_cpp17_style_guide_only_added_when_project_standard_is_cxx17():
    selector = _selector()
    empty_ctx = CollectedContext()
    task = Task(id="1", description="generate", type=TaskType.GENERATE_CODE)

    cxx17_selection = selector.select(task, _FakeState("C++17"), empty_ctx)
    cxx20_selection = selector.select(task, _FakeState("C++20"), empty_ctx)

    assert "cpp17_style_guide" in cxx17_selection.additional_prompt_ids
    assert "cpp17_style_guide" not in cxx20_selection.additional_prompt_ids


def test_context_dependent_additional_prompts_only_added_when_context_has_pieces():
    selector = _selector()
    state = _FakeState()
    task = Task(id="1", description="fix", type=TaskType.FIX_CODE, metadata={"diagnostic_kind": "compile_error"})

    empty_selection = selector.select(task, state, CollectedContext())
    with_context = CollectedContext(code_pieces=[CodePieceRef(name="Foo", kind="function", source_text="void Foo() {}")])
    context_selection = selector.select(task, state, with_context)

    assert "follow_existing_patterns" not in empty_selection.additional_prompt_ids
    assert "preserve_interfaces" not in empty_selection.additional_prompt_ids
    assert "follow_existing_patterns" in context_selection.additional_prompt_ids
    assert "preserve_interfaces" in context_selection.additional_prompt_ids


def test_generate_code_prompt_depends_on_context_presence():
    selector = _selector()
    state = _FakeState()
    task = Task(id="1", description="generate", type=TaskType.GENERATE_CODE)

    fresh = selector.select(task, state, CollectedContext())
    with_context = CollectedContext(code_pieces=[CodePieceRef(name="Foo", kind="function", source_text="void Foo() {}")])
    integrating = selector.select(task, state, with_context)

    assert fresh.main_prompt_id == "generate_new_function"
    assert integrating.main_prompt_id == "generate_with_context"


def test_performance_target_reminder_added_for_a_speed_goal():
    from cppagent.validation.harness import ValidationSpec, ValidationType

    selector = _selector()
    state = _FakeState()
    goal = ValidationSpec(type=ValidationType.PERFORMANCE, config={"min_speedup": 2})
    task = Task(id="1", description="optimize", type=TaskType.OPTIMIZE_CODE, validation=[goal])
    selection = selector.select(task, state, CollectedContext())
    assert selection.main_prompt_id == "runtime_optimization"
    assert "performance_target_reminder" in selection.additional_prompt_ids


def test_minimal_patch_only_added_for_repair_fix_code_tasks():
    selector = _selector()
    state = _FakeState()
    repair_task = Task(
        id="1",
        description="fix",
        type=TaskType.FIX_CODE,
        metadata={"origin": "repair_of:1", "diagnostic_kind": "compile_error"},
    )
    non_repair_task = Task(id="2", description="fix", type=TaskType.FIX_CODE, metadata={"diagnostic_kind": "compile_error"})

    repair_selection = selector.select(repair_task, state, CollectedContext())
    non_repair_selection = selector.select(non_repair_task, state, CollectedContext())

    assert "minimal_patch" in repair_selection.additional_prompt_ids
    assert "minimal_patch" not in non_repair_selection.additional_prompt_ids


def test_plan_purpose_always_selects_planning_prompt_regardless_of_task_type():
    selector = _selector()
    state = _FakeState()
    task = Task(id="1", description="anything", type=TaskType.OPTIMIZE_CODE)
    selection = selector.select(task, state, CollectedContext(), purpose="plan")
    assert selection.main_prompt_id == "planning_decompose_or_direct"
