"""The fixer is shown the script a non-CMake stage runs (code intelligence indexes only C++)."""

from types import SimpleNamespace

from cppagent.project.context import CollectedContext, task_named_files, with_whole_files


def _empty() -> CollectedContext:
    return CollectedContext(symbols=[], code_pieces=[], dependencies=[], previous_results=[], diagnostics="")


def test_command_and_traceback_files_are_found(tmp_path):
    (tmp_path / "setup.py").write_text("print(1)\n")
    (tmp_path / "helper.py").write_text("x = 1\n")
    diagnostics = (
        f'Traceback (most recent call last):\n  File "{tmp_path}/helper.py", line 3, in f\n'
        '  File "/usr/lib/python3.12/array.py", line 9, in g\n'
    )
    task = SimpleNamespace(inputs={"command": ["python3", "setup.py"]}, metadata={"diagnostics": diagnostics})

    assert task_named_files(task, tmp_path) == ["setup.py", "helper.py"]  # not python3, not the stdlib


def test_the_script_is_shown_whole_and_kept_over_other_files(tmp_path):
    (tmp_path / "setup.py").write_text("s" * 100)
    (tmp_path / "main.cpp").write_text("int main() {}\n")
    project = SimpleNamespace(root_dir=str(tmp_path))

    ctx = with_whole_files(_empty(), project, extra_files=["setup.py"])
    assert [p.name for p in ctx.code_pieces] == ["setup.py"]  # no C++ fallback once the script is known
    assert ctx.code_pieces[0].source_text == "s" * 100

    ctx = with_whole_files(_empty(), project, max_chars=50, extra_files=["setup.py"])
    assert ctx.code_pieces == []  # too big even alone: fragments (here none) stand
