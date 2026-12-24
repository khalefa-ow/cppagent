import pytest

from cppagent.project.cpp_project import CPPProject
from cppagent.validation.compile import parse_compile_errors

GCC_STDERR = """\
/repo/src/foo.cpp: In function 'int bar()':
/repo/src/foo.cpp:12:5: error: 'x' was not declared in this scope
   12 |     x = 5;
      |     ^
/repo/src/foo.cpp:20:10: error: expected ';' before 'return'
"""

CLANG_STDERR = """\
/repo/src/foo.cpp:8:3: error: use of undeclared identifier 'y'
  y = 10;
  ^
1 error generated.
"""

UNRECOGNIZED_LINKER_ERROR = """\
/usr/bin/ld: undefined reference to `missing_symbol()'
collect2: error: ld returned 1 exit status
"""


def test_parses_strict_gcc_diagnostics():
    errors = parse_compile_errors("", GCC_STDERR)
    strict = [e for e in errors if e.line is not None]
    assert len(strict) == 2
    assert strict[0].file == "/repo/src/foo.cpp"
    assert strict[0].line == 12
    assert strict[0].column == 5
    assert "not declared" in strict[0].message
    assert strict[1].line == 20


def test_parses_strict_clang_diagnostics():
    errors = parse_compile_errors("", CLANG_STDERR)
    strict = [e for e in errors if e.line is not None]
    assert len(strict) == 1
    assert strict[0].file == "/repo/src/foo.cpp"
    assert strict[0].line == 8
    assert strict[0].column == 3
    assert "undeclared identifier" in strict[0].message


def test_loose_fallback_captures_unrecognized_error_text_without_dropping_it():
    # The individual "undefined reference" line from `ld` never contains the word "error"
    # itself — only ld's own summary line ("collect2: error: ...") does. This is realistic
    # linker output shape, and it's exactly the loose-fallback case: no structured
    # file/line/column, but the diagnostic text is still captured rather than dropped.
    errors = parse_compile_errors("", UNRECOGNIZED_LINKER_ERROR)
    assert len(errors) >= 1
    assert any("collect2: error" in e.raw for e in errors)
    unrecognized = [e for e in errors if "collect2: error" in e.raw]
    assert unrecognized[0].file is None
    assert unrecognized[0].line is None


def test_no_errors_on_clean_text():
    assert parse_compile_errors("build succeeded", "") == []


@pytest.mark.requires_cmake
def test_real_compile_failure_produces_structured_errors(tiny_cpp_project):
    from pathlib import Path

    math_utils = Path(tiny_cpp_project) / "src" / "math_utils.cpp"
    content = math_utils.read_text()
    # Inject a real syntax error (drop the semicolon after `int total = 0`).
    broken = content.replace("int total = 0;", "int total = 0 /* missing semicolon */")
    math_utils.write_text(broken)

    proj = CPPProject(root_dir=tiny_cpp_project)
    result = proj.validate(clean=True)

    assert result.success is False
    assert len(result.errors) > 0
    assert any("math_utils.cpp" in (e.file or "") for e in result.errors)
