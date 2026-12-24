from pathlib import Path

import pytest

from cppagent.project.cpp_project import CPPProject
from cppagent.project.patch import Patch, PatchApplier, PatchApplyError

RAW_DIFF = """--- src/math_utils.cpp
+++ src/math_utils.cpp
@@ -3,7 +3,7 @@

 int sum_range(int a, int b) {
     int total = 0;
-    for (int i = a; i < b; ++i) {  // bug: excludes b; should be i <= b for an inclusive range
+    for (int i = a; i <= b; ++i) {
         total += i;
     }
     return total;
"""


def test_apply_raw_diff_modifies_file(tiny_cpp_project):
    applier = PatchApplier(tiny_cpp_project)
    patch = Patch(file_path="src/math_utils.cpp", diff=RAW_DIFF, strategy="raw_diff")
    touched = applier.apply_raw_diff(patch)
    assert touched == "src/math_utils.cpp"
    content = (Path(tiny_cpp_project) / "src/math_utils.cpp").read_text()
    assert "i <= b" in content
    assert "bug: excludes b" not in content


def test_apply_raw_diff_bad_patch_raises(tiny_cpp_project):
    applier = PatchApplier(tiny_cpp_project)
    bogus = Patch(file_path="src/math_utils.cpp", diff="not a real diff at all", strategy="raw_diff")
    with pytest.raises(PatchApplyError):
        applier.apply_raw_diff(bogus)


def test_insert_function_staged_until_commit_then_reindexed(tiny_cpp_project):
    proj = CPPProject(root_dir=tiny_cpp_project)
    file_path = "src/math_utils.cpp"
    full_path = Path(tiny_cpp_project) / file_path
    before = full_path.read_text()
    assert "quadruple" not in before
    assert proj.get_symbol("quadruple") is None

    patch = Patch(
        file_path=file_path,
        diff="int quadruple(int x) {\n    return x * 4;\n}",
        strategy="insert_function",
        symbol_name="quadruple",
    )
    proj.stage_patch(patch)

    # Not applied to disk yet, and the in-memory index doesn't know about it either.
    assert full_path.read_text() == before
    assert proj.get_symbol("quadruple") is None

    touched = proj.commit_patches()
    assert file_path in touched

    after = full_path.read_text()
    assert "quadruple" in after
    # reindex() ran as part of commit_patches() — the new symbol is now findable.
    assert proj.get_symbol("quadruple") is not None


def test_commit_patches_applies_raw_diff_before_inserts(tiny_cpp_project):
    proj = CPPProject(root_dir=tiny_cpp_project)
    proj.stage_patch(Patch(file_path="src/math_utils.cpp", diff=RAW_DIFF, strategy="raw_diff"))
    proj.stage_patch(
        Patch(
            file_path="src/math_utils.cpp",
            diff="int cube(int x) {\n    return x * x * x;\n}",
            strategy="insert_function",
            symbol_name="cube",
        )
    )
    proj.commit_patches()
    content = (Path(tiny_cpp_project) / "src/math_utils.cpp").read_text()
    assert "i <= b" in content
    assert "cube" in content
    assert proj.get_symbol("cube") is not None


def test_write_file_creates_new_file_and_parent_dirs(tiny_cpp_project):
    applier = PatchApplier(tiny_cpp_project)
    patch = Patch(file_path="lib/new/util.h", diff="#pragma once\nint util();", strategy="write_file")
    assert applier.write_file(patch) == "lib/new/util.h"
    assert (Path(tiny_cpp_project) / "lib/new/util.h").read_text() == "#pragma once\nint util();\n"


def test_write_file_rejects_path_outside_root(tiny_cpp_project):
    applier = PatchApplier(tiny_cpp_project)
    with pytest.raises(PatchApplyError):
        applier.write_file(Patch(file_path="../escape.txt", diff="x", strategy="write_file"))


def test_failed_commit_does_not_leave_patch_staged(tiny_cpp_project):
    proj = CPPProject(root_dir=tiny_cpp_project)
    proj.stage_patch(Patch(file_path="src/math_utils.cpp", diff="not a real diff at all", strategy="raw_diff"))
    with pytest.raises(PatchApplyError):
        proj.commit_patches()

    # The bad patch must not be re-applied ahead of the next, valid one.
    proj.stage_patch(Patch(file_path="src/math_utils.cpp", diff=RAW_DIFF, strategy="raw_diff"))
    assert proj.commit_patches() == ["src/math_utils.cpp"]
    assert "i <= b" in (Path(tiny_cpp_project) / "src/math_utils.cpp").read_text()


SLOPPY_DIFF = """--- src/math_utils.cpp
+++ src/math_utils.cpp
@@
 int sum_range(int a, int b) {
     int total = 0;
-    for (int i = a; i < b; ++i) {  // bug: excludes b; should be i <= b for an inclusive range
+    for (int i = a; i <= b; ++i) {
         total += i;
"""


def test_apply_raw_diff_without_hunk_ranges_falls_back_to_context(tiny_cpp_project):
    applier = PatchApplier(tiny_cpp_project)
    applier.apply_raw_diff(Patch(file_path="src/math_utils.cpp", diff=SLOPPY_DIFF, strategy="raw_diff"))
    content = (Path(tiny_cpp_project) / "src/math_utils.cpp").read_text()
    assert "i <= b" in content and "bug: excludes b" not in content


def test_context_fallback_leaves_file_untouched_when_a_hunk_misses(tiny_cpp_project):
    path = Path(tiny_cpp_project) / "src/math_utils.cpp"
    before = path.read_text()
    diff = SLOPPY_DIFF + "@@\n-no such line\n+x\n"
    with pytest.raises(PatchApplyError, match="hunk 2"):
        PatchApplier(tiny_cpp_project).apply_raw_diff(Patch(file_path="src/math_utils.cpp", diff=diff))
    assert path.read_text() == before
