"""Schema-guided prompting and forgiving JSON parsing: not every model keeps to "JSON only",
even with response_format."""

from __future__ import annotations

import json
import re
from typing import Any

from pydantic import BaseModel


def schema_instructions(model: type[BaseModel]) -> str:
    return (
        "Respond with a single JSON object matching exactly this JSON Schema, and nothing "
        "else (no markdown fences, no commentary):\n" + json.dumps(model.model_json_schema())
    )


def extract_json_object(text: str) -> str:
    """The outermost {...} of `text`, without a markdown fence."""
    stripped = text.strip()
    if stripped.startswith("```"):
        stripped = stripped.strip("`")
        if "\n" in stripped:
            first_line, rest = stripped.split("\n", 1)
            if first_line.strip().lower() in ("json", ""):
                stripped = rest
    start, end = stripped.find("{"), stripped.rfind("}")
    return stripped[start : end + 1] if -1 < start < end else stripped


def parse_structured(text: str, model: type[BaseModel]) -> Any:
    """Raises json.JSONDecodeError / pydantic.ValidationError; LM.complete does the repair retry.
    Tried in turn: the outermost {...}; the first complete object (one followed by more text);
    the outermost {...} with escapes JSON forbids (\\d, \\') and raw control characters
    accepted, as weak models write C++/regex text; the first object made only of the model's
    fields (prose with a brace of its own first; a nested `{}` of C++ text never counts)."""
    candidate = extract_json_object(text)
    try:
        return model.model_validate(json.loads(candidate))
    except json.JSONDecodeError as exc:
        error = exc
    data = _object_at(text, text.find("{"))
    if data is None:
        try:
            data = json.loads(_ESCAPE_RE.sub(_fix_escape, candidate), strict=False)
        except json.JSONDecodeError:
            data = _first_object_of(text, set(model.model_fields))
    if data is None:
        raise error
    return model.model_validate(data)


_ESCAPE_RE = re.compile(r"\\(u[0-9a-fA-F]{4}|.)", re.DOTALL)
"""A backslash and what follows it, scanned left to right so that pairs stay aligned."""


def _fix_escape(match: "re.Match[str]") -> str:
    """A valid JSON escape unchanged, \\' as a quote, any other backslash as a literal one."""
    escaped = match.group(1)
    if len(escaped) == 5 or escaped in '"\\/bfnrt':
        return match.group(0)
    return "'" if escaped == "'" else "\\\\" + escaped


def _object_at(text: str, start: int) -> dict | None:
    """The complete JSON object starting at text[start], or None."""
    if start == -1:
        return None
    try:
        value, _ = json.JSONDecoder().raw_decode(text, start)
    except json.JSONDecodeError:
        return None
    return value if isinstance(value, dict) else None


def _first_object_of(text: str, fields: set[str]) -> dict | None:
    """The first non-empty JSON object in `text` whose keys are all in `fields`, or None."""
    start = text.find("{")
    while start != -1:
        value = _object_at(text, start)
        if value and set(value) <= fields:
            return value
        start = text.find("{", start + 1)
    return None
