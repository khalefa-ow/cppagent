from cppagent.cache.keys import build_task_cache_key
from cppagent.project.context import CodePieceRef, CollectedContext, SymbolRef
from cppagent.task import Task, TaskType


def _base_task() -> Task:
    return Task(description="generate the thing", type=TaskType.GENERATE_CODE, inputs={"symbol": "Foo::bar"})


def _base_context() -> CollectedContext:
    return CollectedContext(
        symbols=[SymbolRef(name="Foo", kind="class")],
        code_pieces=[CodePieceRef(name="Foo::bar", kind="method", source_text="void bar() {}")],
    )


def test_build_task_cache_key_changes_with_source_hash():
    task = _base_task()
    ctx = _base_context()
    assert build_task_cache_key(task, ctx, "h1") != build_task_cache_key(task, ctx, "h2")
    assert build_task_cache_key(task, ctx, "h1") == build_task_cache_key(task, ctx, "h1")


def test_build_task_cache_key_changes_with_task_and_context():
    key = build_task_cache_key(_base_task(), _base_context(), "h1")
    other_task = Task(description="a completely different task", type=TaskType.GENERATE_CODE)
    other_context = CollectedContext(symbols=[SymbolRef(name="Bar", kind="class")])
    assert build_task_cache_key(other_task, _base_context(), "h1") != key
    assert build_task_cache_key(_base_task(), other_context, "h1") != key


def test_build_task_cache_key_ignores_dict_key_order():
    a = Task(description="d", inputs={"x": 1, "y": 2})
    b = Task(description="d", inputs={"y": 2, "x": 1})
    assert build_task_cache_key(a, _base_context(), "h") == build_task_cache_key(b, _base_context(), "h")
