from cppagent.llm.signatures import Prediction
from cppagent.modules.context import ContextSelection, enrich_context_if_empty
from cppagent.project.context import CollectedContext, CodePieceRef
from cppagent.project.cpp_project import CPPProject
from cppagent.task import Task, TaskType

from tests.fakes import build_test_state, FakeLM


def test_enrich_context_if_empty_skips_when_context_already_has_pieces(tiny_cpp_project):
    project = CPPProject(root_dir=tiny_cpp_project)
    context_lm = FakeLM()
    state = build_test_state(project)
    state.model_registry.register("context", context_lm)

    task = Task(id="1", description="do something", type=TaskType.GENERIC)
    existing = CollectedContext(code_pieces=[CodePieceRef(name="x", kind="function", source_text="void x() {}")])
    result = enrich_context_if_empty(task, state, existing)

    assert result is existing
    assert context_lm.calls == []  # never consulted — direct lookup already found something


def test_enrich_context_if_empty_asks_llm_and_materializes_chosen_symbols(tiny_cpp_project):
    project = CPPProject(root_dir=tiny_cpp_project)
    context_lm = FakeLM()
    state = build_test_state(project)
    state.model_registry.register("context", context_lm)
    context_lm.queue(Prediction(output=ContextSelection(symbol_names=["sum_range"], rationale="relevant")))

    task = Task(id="1", description="the sorting logic elsewhere", type=TaskType.GENERIC)
    empty = CollectedContext()
    result = enrich_context_if_empty(task, state, empty)

    assert len(result.code_pieces) == 1
    assert result.code_pieces[0].name == "sum_range"

    # the LLM was only ever shown symbol names, never source bodies
    sent_content = context_lm.calls[0]["messages"][1]["content"]
    assert "int total" not in sent_content
    assert "sum_range" in sent_content


def test_enrich_context_if_empty_no_context_role_registered_leaves_context_unchanged(tiny_cpp_project):
    project = CPPProject(root_dir=tiny_cpp_project)
    state = build_test_state(project)  # no roles registered at all on the ModelRegistry

    task = Task(id="1", description="anything", type=TaskType.GENERIC)
    empty = CollectedContext()
    result = enrich_context_if_empty(task, state, empty)

    assert result.code_pieces == []
