"""Loads and validates the JSON prompt library.

Prompts here are reusable instruction snippets selected per-task by PromptSelector
(prompts/selector.py) — they never define subtasks; only the planner creates tasks.
"""

from __future__ import annotations

import json
from pathlib import Path

from pydantic import BaseModel, ValidationError


class PromptEntry(BaseModel):
    id: str
    description: str
    prompt: str


class PromptRegistryError(ValueError):
    pass


class PromptRegistry:
    def __init__(self, path: str):
        self._entries: dict[str, PromptEntry] = self._load(path)

    def _load(self, path: str) -> dict[str, PromptEntry]:
        try:
            raw = json.loads(Path(path).read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise PromptRegistryError(f"malformed prompts JSON at {path}: {exc}") from exc

        entries_raw = raw.get("prompts") if isinstance(raw, dict) else raw
        if not isinstance(entries_raw, list):
            raise PromptRegistryError(f"expected a 'prompts' list in {path}")

        entries: dict[str, PromptEntry] = {}
        for item in entries_raw:
            try:
                entry = PromptEntry.model_validate(item)
            except ValidationError as exc:
                raise PromptRegistryError(f"invalid prompt entry in {path}: {exc}") from exc
            if entry.id in entries:
                raise PromptRegistryError(f"duplicate prompt id {entry.id!r} in {path}")
            entries[entry.id] = entry
        return entries

    def get(self, prompt_id: str) -> PromptEntry:
        try:
            return self._entries[prompt_id]
        except KeyError:
            raise KeyError(f"unknown prompt id: {prompt_id!r}") from None

    def all(self) -> list[PromptEntry]:
        return list(self._entries.values())

    def has(self, prompt_id: str) -> bool:
        return prompt_id in self._entries
