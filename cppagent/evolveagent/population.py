"""The evolve agent's population: program snapshots and the candidates scored on them.

A *program* is the text of the project's own source files ({relative path: content}). Only
source is ever snapshotted, written or restored: data, gold and query files are never part
of a program, so the inputs a use case shares between agents (data_dir, <output_dir>/data,
../q1.txt, ...) stay one copy on disk that every candidate of every agent reads.
"""

from __future__ import annotations

import difflib
import json
import random
from dataclasses import asdict, dataclass, field
from pathlib import Path

from cppagent.runtime.programs import is_source, snapshot, write_program  # noqa: F401  (one definition of a program's files)


def program_diff(before: dict[str, str], after: dict[str, str], limit: int = 4000) -> str:
    """A unified diff from `before` to `after`, cut to `limit` characters."""
    chunks: list[str] = []
    for rel in sorted(before.keys() | after.keys()):
        a, b = before.get(rel), after.get(rel)
        if a == b:
            continue
        chunks.extend(
            difflib.unified_diff(
                (a or "").splitlines(keepends=True), (b or "").splitlines(keepends=True),
                fromfile=rel if a is not None else "/dev/null", tofile=rel if b is not None else "/dev/null",
            )
        )
    text = "".join(chunks)
    return text if len(text) <= limit else text[:limit] + f"\n... (diff cut at {limit} characters)\n"


@dataclass
class Candidate:
    id: int
    parent_id: int | None
    files: dict[str, str]
    iteration: int
    summary: str = ""
    correct: bool = False
    checks_passed: int = 0
    runtime_ms: float | None = None
    feedback: str = ""
    """What a model needs to improve on it: the failing checks in full, or the program's own
    timing report when it is correct."""

    def score(self) -> tuple:
        """Higher is better: correct first, then faster (when measured), then more checks passed."""
        speed = -self.runtime_ms if self.runtime_ms is not None else 0.0
        return (self.correct, speed if self.correct else 0.0, self.checks_passed)

    def status(self) -> str:
        if not self.correct:
            return f"FAILS its checks ({self.checks_passed} passed)"
        return "correct" + (f", {self.runtime_ms:.1f} ms" if self.runtime_ms is not None else "")


@dataclass
class Population:
    """Every candidate of one evolve run, kept across repair attempts."""

    seed: int = 0
    candidates: list[Candidate] = field(default_factory=list)

    def __post_init__(self) -> None:
        self._rng = random.Random(self.seed)

    def add(self, candidate: Candidate) -> None:
        self.candidates.append(candidate)

    def next_id(self) -> int:
        return len(self.candidates)

    def best(self) -> Candidate | None:
        return max(self.candidates, key=lambda c: (c.score(), -c.id), default=None)

    def ranked(self) -> list[Candidate]:
        return sorted(self.candidates, key=lambda c: (c.score(), -c.id), reverse=True)

    def sample(self, top_k: int = 4, exploit: float = 0.7, num_context: int = 2) -> tuple[Candidate, list[Candidate]]:
        """A parent and up to `num_context` other good candidates to show next to it. The
        parent is the best candidate with probability `exploit`, else one of the top_k;
        the context are the next best candidates that differ from the parent."""
        ranked = self.ranked()
        pool = ranked[:top_k]
        parent = pool[0] if self._rng.random() < exploit or len(pool) == 1 else self._rng.choice(pool[1:])
        context = [c for c in ranked if c.id != parent.id and c.files != parent.files][:num_context]
        return parent, context

    def save(self, path: Path) -> None:
        """The population as JSON (files left out: they are large and the best one is on disk)."""
        rows = [{k: v for k, v in asdict(c).items() if k != "files"} | {"files": sorted(c.files)} for c in self.candidates]
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(rows, indent=1))
