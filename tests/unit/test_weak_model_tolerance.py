"""Slips a weak model makes that should cost at most one attempt, not the fix or the run."""

from pathlib import Path

from pydantic import BaseModel

from cppagent.llm.lm import LMOutputError
from cppagent.llm.structured import parse_structured
from cppagent.project.cpp_project import CPPProject
from cppagent.project.patch import Patch, PatchApplier
from cppagent.result import TaskResult
from cppagent.runtime.runner import run_task
from cppagent.task import Task, TaskType

from tests.fakes import build_test_state

SOURCE = """int parse() {
    auto fail = [&](const char* what) { return what != nullptr; };
    // SUM ( v )
    if (toks[i] != "SUM") return fail("SUM");
    ++i;
    if (toks[i] != ")") return fail("')'");
    ++i;

    int64_t lo = 0;
}
"""

# The model retyped the last removed line wrongly: fail("')"") instead of fail("')'").
MISCOPIED_DIFF = """--- main.cpp
+++ main.cpp
@@ -3,7 +3,5 @@
     // SUM ( v )
-    if (toks[i] != "SUM") return fail("SUM");
-    ++i;
-    if (toks[i] != ")") return fail("')"");
+    if (toks[i] != "SUM(v)") return fail("SUM(v)");
     ++i;
 
     int64_t lo = 0;
"""


def test_a_hunk_with_a_near_copy_of_a_removed_line_still_applies(tmp_path):
    (tmp_path / "main.cpp").write_text(SOURCE)
    PatchApplier(str(tmp_path)).apply_raw_diff(Patch(file_path="main.cpp", diff=MISCOPIED_DIFF, strategy="raw_diff"))

    text = (tmp_path / "main.cpp").read_text()
    assert 'toks[i] != "SUM(v)"' in text
    assert "fail(\"')'\")" not in text and 'toks[i] != "SUM")' not in text  # the file's own lines were removed


def test_a_removed_line_unlike_any_file_line_is_still_rejected(tmp_path):
    import pytest

    from cppagent.project.patch import PatchApplyError

    (tmp_path / "main.cpp").write_text(SOURCE)
    wrong = MISCOPIED_DIFF.replace("""-    if (toks[i] != ")") return fail("')"");""", "-    total += compute_everything(blocks);")
    with pytest.raises(PatchApplyError):
        PatchApplier(str(tmp_path)).apply_raw_diff(Patch(file_path="main.cpp", diff=wrong, strategy="raw_diff"))
    assert (tmp_path / "main.cpp").read_text() == SOURCE


class _Code(BaseModel):
    code: str


def test_invalid_json_escapes_are_read_as_meant():
    reply = '{"code": "fail(\\\'x\\\'); re = \\d+; ok = \\\\d; nl = \\n; bad = \\uZZ"}'
    assert parse_structured(reply, _Code).code == "fail('x'); re = \\d+; ok = \\d; nl = \n; bad = \\uZZ"


def test_an_unparseable_model_reply_fails_the_attempt_not_the_run(tmp_path):
    state = build_test_state(CPPProject(root_dir=str(tmp_path)))
    calls: list[str] = []

    def crashing(task, st):
        calls.append(task.id)
        raise LMOutputError("structured output failed to parse after repair retry: Invalid \\escape")

    state.task_handlers[TaskType.FIX_CODE] = crashing
    result = run_task(Task(id="1", type=TaskType.FIX_CODE, description="fix it", max_attempts=2), state)

    assert isinstance(result, TaskResult) and not result.success
    assert "could not be used" in (result.error or "")
    assert calls == ["1", "1.1"]  # the repair loop still ran its second attempt
