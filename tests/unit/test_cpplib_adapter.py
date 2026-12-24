from pathlib import Path

from cpplib import CPPCodebase

from cppagent.project.cpplib_adapter import (
    code_piece_to_source,
    resolve_dependency_names,
    to_relative_path,
)


def _source_lines(root_dir: str, source_file: str, line_start: int, line_end: int) -> str:
    text = Path(source_file).read_text()
    lines = text.splitlines()[line_start - 1 : line_end]
    return "\n".join(lines)


def test_code_piece_to_source_round_trips_function(tiny_cpp_project):
    cb = CPPCodebase(root_dir=tiny_cpp_project)
    piece = cb.extract_function("sum_range")
    reconstructed = code_piece_to_source(piece)
    original = _source_lines(tiny_cpp_project, piece.source_file, piece.line_start, piece.line_end)
    # Whitespace-tolerant: compares tokenized content, not exact formatting.
    assert reconstructed.split() == original.split()


def _normalize(text: str) -> str:
    return " ".join(text.split()).rstrip(";").rstrip()


def test_code_piece_to_source_round_trips_class(tiny_cpp_project):
    cb = CPPCodebase(root_dir=tiny_cpp_project)
    piece = cb.extract_class("Point")
    reconstructed = code_piece_to_source(piece)
    original = _source_lines(tiny_cpp_project, piece.source_file, piece.line_start, piece.line_end)
    # cpplib's own class extraction drops the trailing ";" a class definition needs — the
    # adapter deliberately mirrors that (see module docstring) rather than "fixing" it, so
    # the round-trip comparison also tolerates a missing trailing semicolon.
    assert _normalize(reconstructed) == _normalize(original)


def test_resolve_dependency_names_drops_stl_keeps_project_local(tiny_cpp_project):
    cb = CPPCodebase(root_dir=tiny_cpp_project)
    resolved = resolve_dependency_names(cb, ["sum_range", "std::vector", "Point", "std::string"])
    resolved_names = {s.full_name for s in resolved}
    assert "sum_range" in resolved_names
    assert "Point" in resolved_names
    assert "std::vector" not in resolved_names
    assert "std::string" not in resolved_names


def test_resolve_dependency_names_deduplicates():
    class FakeCodebase:
        def __init__(self):
            self.calls = []

        def get_symbol(self, name):
            self.calls.append(name)
            return object() if name == "Foo" else None

    fake = FakeCodebase()
    resolve_dependency_names(fake, ["Foo", "Foo", "Bar"])
    assert fake.calls == ["Foo", "Bar"]


def test_to_relative_path():
    root = "/some/project/root"
    assert to_relative_path(root, "/some/project/root/src/foo.cpp") == "src/foo.cpp"
    assert to_relative_path(root, None) is None
