"""Patch: one proposed change to one file, and PatchApplier for the raw_diff and write_file
strategies (insert_* go through cpplib, see CPPProject.commit_patches). No rollback."""

from __future__ import annotations

import difflib
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

PatchStrategy = Literal["insert_function", "insert_class", "raw_diff", "write_file"]


@dataclass(slots=True)
class Patch:
    file_path: str
    diff: str
    """raw_diff: a unified diff applied with `patch -p0` (no a/ b/ prefixes); insert_*: the
    complete definition; write_file: the complete new file content."""
    strategy: PatchStrategy = "raw_diff"
    symbol_name: str | None = None
    """The function/class name, for insert_function/insert_class."""


class PatchApplyError(RuntimeError):
    def __init__(self, file_path: str, detail: str):
        super().__init__(f"failed to apply patch to {file_path}: {detail}")
        self.file_path = file_path
        self.detail = detail


class PatchApplier:
    """Applies raw_diff Patches with the system `patch` (then by hunk text) and write_file ones directly."""

    def __init__(self, root_dir: str):
        self.root_dir = root_dir

    def apply_raw_diff(self, patch: Patch) -> str:
        if patch.strategy != "raw_diff":
            raise ValueError(f"PatchApplier.apply_raw_diff called with strategy={patch.strategy!r}")
        command = ["patch", "-p0", "--no-backup-if-mismatch", "-r", "-", patch.file_path]
        result = subprocess.run(command, input=patch.diff, cwd=self.root_dir, capture_output=True, text=True, timeout=30)
        if result.returncode != 0:
            # a model's hunk headers and counts are often wrong; the hunks' text still says where they go
            patch_error = (result.stdout + result.stderr).strip()
            try:
                self._apply_by_context(patch)
            except PatchApplyError as exc:
                raise PatchApplyError(patch.file_path, f"{patch_error}\n{exc.detail}") from None
        return patch.file_path

    def _apply_by_context(self, patch: Patch) -> None:
        """Applies the hunks ignoring their line numbers and counts: each hunk's old side is
        found in the file (exactly, then ignoring surrounding whitespace, then fuzzily) and
        replaced. All hunks apply or the file is left untouched."""
        path = Path(self.root_dir) / patch.file_path
        if not path.is_file():
            raise PatchApplyError(patch.file_path, "no such file")
        lines = path.read_text().split("\n")
        hunks = _parse_hunk_ops(patch.diff)
        if not hunks:
            raise PatchApplyError(patch.file_path, "the diff has no @@ hunks")
        for number, ops in enumerate(hunks, 1):
            old = [t for op, t in ops if op != "+"]
            if not old:
                raise PatchApplyError(patch.file_path, f"hunk {number} has no context or removed lines to locate it by")
            at = _find_block(lines, old)
            if at is None:  # a hand-copied context line is often slightly off: keep the file's version
                at = _find_block_fuzzy(lines, ops)
            if at is None:
                raise PatchApplyError(patch.file_path, f"hunk {number} does not match the file; its first lines are: {old[:3]!r}")
            lines[at : at + len(old)] = _apply_ops(lines[at : at + len(old)], ops)
        path.write_text("\n".join(lines))

    def write_file(self, patch: Patch) -> str:
        """Creates or replaces patch.file_path with patch.diff (parents created as needed)."""
        if patch.strategy != "write_file":
            raise ValueError(f"PatchApplier.write_file called with strategy={patch.strategy!r}")
        root = Path(self.root_dir).resolve()
        target = (root / patch.file_path).resolve()
        if not target.is_relative_to(root):
            raise PatchApplyError(patch.file_path, "path escapes the project root")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(patch.diff if patch.diff.endswith("\n") else patch.diff + "\n")
        return patch.file_path


def _find_block(lines: list[str], block: list[str]) -> int | None:
    """Index where `block` occurs in `lines`: exact first, else ignoring surrounding whitespace.
    Only a unique loose match counts."""
    n = len(block)
    for normalize in (lambda x: x, str.strip):
        wanted = [normalize(b) for b in block]
        hits = [i for i in range(len(lines) - n + 1) if [normalize(x) for x in lines[i : i + n]] == wanted]
        if hits:
            return hits[0] if normalize is not str.strip or len(hits) == 1 else None
    return None


def _parse_hunk_ops(diff: str) -> list[list[tuple[str, str]]]:
    """The @@ hunks of a unified diff, however their headers are written, as (op, text) lists
    with op " " (context), "-" or "+"."""
    hunks: list[list[tuple[str, str]]] = []
    ops: list[tuple[str, str]] = []
    in_hunk = False
    for line in diff.rstrip("\n").split("\n"):
        if line.startswith("@@"):
            if in_hunk and ops:
                hunks.append(ops)
            ops, in_hunk = [], True
        elif not in_hunk or line.startswith(("--- ", "+++ ")) and not ops:
            continue
        elif line.startswith(("+", "-")):
            ops.append((line[0], line[1:]))
        elif line.startswith("\\"):  # "\ No newline at end of file"
            continue
        else:  # context; a model often drops the leading space of blank or short lines
            ops.append((" ", line[1:] if line.startswith(" ") else line))
    if in_hunk and ops:
        hunks.append(ops)
    return hunks


FUZZY_CONTEXT_MISMATCH = 0.2
"""Share of a hunk's context lines (at least one) that may differ from the file."""
FUZZY_REMOVED_MISMATCH = 0.2
"""Share of a hunk's removed lines (at least one) that may be near-copies of the file's."""
FUZZY_REMOVED_SIMILARITY = 0.85
"""difflib ratio for a near-copy: `fail("')"")` for `fail("')'")` is one, an unrelated line is not."""


def _near(a: str, b: str) -> bool:
    return difflib.SequenceMatcher(a=a, b=b, autojunk=False).ratio() >= FUZZY_REMOVED_SIMILARITY


def _find_block_fuzzy(lines: list[str], ops: list[tuple[str, str]]) -> int | None:
    """The unique best place for a hunk's old side when some lines differ (ignoring surrounding
    whitespace): within the FUZZY_* limits, removed lines only as near-copies, and in a hunk
    that only adds lines, context lines only as near-copies too. The file's own text is what
    is removed, so a miscopied removed line deletes the line the model meant."""
    old = [(op, text.strip()) for op, text in ops if op in " -"]
    n = len(old)
    context = sum(1 for op, _ in old if op == " ")
    removed = n - context
    allowed = max(1, int(context * FUZZY_CONTEXT_MISMATCH))
    allowed_removed = max(1, int(removed * FUZZY_REMOVED_MISMATCH))
    if n < 3 or context <= allowed:
        return None
    best: list[tuple[int, int]] = []
    for i in range(len(lines) - n + 1):
        misses = removed_misses = 0
        ok = True
        for (op, text), line in zip(old, lines[i : i + n]):
            line = line.strip()
            if line == text:
                continue
            if op == "-":
                removed_misses += 1
                if removed_misses > allowed_removed or not _near(line, text):
                    ok = False
                    break
            else:
                misses += 1
                if misses > allowed or (not removed and not _near(line, text)):
                    ok = False
                    break
        if ok:
            best.append((misses + removed_misses, i))
    best.sort()
    return best[0][1] if best and (len(best) == 1 or best[0][0] < best[1][0]) else None


def _apply_ops(window: list[str], ops: list[tuple[str, str]]) -> list[str]:
    """`window` (where the old side of `ops` matched) with removed lines dropped and added lines
    inserted; context lines keep the file's version."""
    out: list[str] = []
    k = 0
    for op, text in ops:
        if op == " ":
            out.append(window[k])
            k += 1
        elif op == "-":
            k += 1
        else:
            out.append(text)
    return out

