"""A cppagent project as one SkyDiscover program.

SkyDiscover evolves a single text (its "solution"); a cppagent project is several source
files. The bundle is every source file of the project (population.snapshot: source only,
never data, gold or query files) in one text, each file under a header line:

    ==== FILE: main.cpp ====
    #include <cstdio>
    ...
    ==== FILE: src/index.hpp ====
    ...

so SkyDiscover's SEARCH/REPLACE diffs and full rewrites work on it unchanged, and
unbundle() turns any evolved text back into {relative path: content}.
"""

from __future__ import annotations

import re

HEADER = "==== FILE: {path} ===="
HEADER_RE = re.compile(r"^==== FILE: (?P<path>[^\n]+?) ====[ \t]*$", re.MULTILINE)
EMPTY = "==== FILE: (none yet) ====\n(the project has no source files yet: replace this whole text with them)\n"
"""The bundle of a project without any source file (the use case creates it from scratch)."""


def bundle(files: dict[str, str]) -> str:
    """The files as one text, sorted by path; EMPTY when there are none."""
    if not files:
        return EMPTY
    parts = []
    for rel in sorted(files):
        text = files[rel]
        parts.append(HEADER.format(path=rel) + "\n" + text + ("" if text.endswith("\n") or not text else "\n"))
    return "".join(parts)


def unbundle(text: str) -> dict[str, str]:
    """{path: content} of every file header in `text` (a later header for the same path
    wins). Text before the first header is ignored; "(none yet)" is never a file."""
    files: dict[str, str] = {}
    matches = list(HEADER_RE.finditer(text))
    for i, m in enumerate(matches):
        rel = m.group("path").strip()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        body = text[m.end() + 1 if m.end() < len(text) and text[m.end()] == "\n" else m.end():end]
        if rel.startswith("./"):
            rel = rel[2:]
        if rel and rel != "(none yet)":
            files[rel] = body
    return files
