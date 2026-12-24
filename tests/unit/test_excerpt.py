from cppagent.project.excerpt import excerpt_around_line


def _numbered_text(n: int) -> str:
    return "\n".join(f"line {i}" for i in range(1, n + 1))


def test_excerpt_around_line_middle_of_file():
    text = _numbered_text(50)
    excerpt = excerpt_around_line(text, 25, context_lines=3)
    lines = excerpt.splitlines()
    assert lines[0] == "22: line 22"
    assert lines[-1] == "28: line 28"
    assert len(lines) == 7


def test_excerpt_around_line_clamped_at_start():
    text = _numbered_text(50)
    excerpt = excerpt_around_line(text, 1, context_lines=5)
    lines = excerpt.splitlines()
    assert lines[0] == "1: line 1"
    assert lines[-1] == "6: line 6"


def test_excerpt_around_line_clamped_at_end():
    text = _numbered_text(50)
    excerpt = excerpt_around_line(text, 50, context_lines=5)
    lines = excerpt.splitlines()
    assert lines[0] == "45: line 45"
    assert lines[-1] == "50: line 50"


def test_excerpt_around_line_locator_beyond_bounds_is_clamped():
    text = _numbered_text(10)
    excerpt = excerpt_around_line(text, 9999, context_lines=2)
    lines = excerpt.splitlines()
    assert lines[-1] == "10: line 10"
    assert lines[0] == "8: line 8"


def test_excerpt_around_line_locator_below_one_is_clamped():
    text = _numbered_text(10)
    excerpt = excerpt_around_line(text, -5, context_lines=2)
    lines = excerpt.splitlines()
    assert lines[0] == "1: line 1"


def test_excerpt_around_line_empty_text():
    assert excerpt_around_line("", 5) == ""
