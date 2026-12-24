"""Per-role model registration — different roles may use different models, but none are
required to (a single "default" registration covers every unregistered role)."""

from __future__ import annotations

from contextlib import contextmanager
from enum import Enum
from typing import Iterator

from cppagent.llm.lm import LM


class Role(str, Enum):
    PLANNER = "planner"
    CODER = "coder"
    REPAIR = "repair"
    OPTIMIZER = "optimizer"
    CONTEXT = "context"
    RLM = "rlm"
    """RLMCodeAgent's main model: writes the REPL code each iteration (see cppagent/rlm/)."""
    RLM_SUB = "rlm_sub"
    """RLMCodeAgent's llm_query() model inside the REPL; RLM's model when not registered."""
    DSPY = "dspy"
    """DSPyCodeAgent's model: the dspy.ReAct tool-selection and extract steps (see cppagent/dspyagent/)."""
    TOOL = "tool"
    """ToolAgent's model: the tool-calling conversation (see cppagent/toolagent/)."""
    TOOL_SUB = "tool_sub"
    """ToolAgent's subagents (the Agent tool); TOOL's model when not registered."""
    EVOLVE = "evolve"
    """EvolveAgent's model: writes each candidate of the evolutionary search (see cppagent/evolveagent/)."""
    SKYDISCOVER = "skydiscover"
    """SkyDiscoverAgent's model: every call of SkyDiscover's search (see cppagent/skydiscoveragent/); EVOLVE's model when not registered."""


class ModelRegistry:
    def __init__(self) -> None:
        self._models: dict[str, LM] = {}
        self._ladder: list[LM] = []
        self._level = 0

    def register(self, role: str | Role, lm: LM) -> None:
        self._models[role] = lm

    def register_ladder(self, lms: list[LM]) -> None:
        """Models to try in turn, weakest first: every role without its own registration uses
        the first one until the agent escalates (`at_least`), then the next, and the last one
        from there on. Replaces the "default" registration."""
        if not lms:
            raise ValueError("a model ladder needs at least one model")
        self._ladder = list(lms)
        self._level = 0
        self._models["default"] = self._ladder[0]

    @property
    def level(self) -> int:
        """Index of the ladder's current model (0 without a ladder)."""
        return self._level

    @contextmanager
    def at_least(self, level: int) -> Iterator[None]:
        """Within the block the ladder's model is at least rung `level` (clamped to its last
        rung); the previous rung is restored afterwards. Nested blocks never go back down."""
        previous = self._level
        self._level = max(previous, min(level, len(self._ladder) - 1)) if self._ladder else 0
        try:
            yield
        finally:
            self._level = previous

    def has(self, role: str | Role) -> bool:
        """Whether `role` itself is registered (not counting the "default" fallback)."""
        return role in self._models

    def get(self, role: str | Role, fallback: str | Role | None = None) -> LM:
        """`role`'s model, else `fallback`'s (when given and registered), else "default"'s."""
        if role in self._models:
            return self._models[role]
        if fallback is not None and fallback in self._models:
            return self._models[fallback]
        if self._ladder:
            return self._ladder[self._level]
        if "default" in self._models:
            return self._models["default"]
        raise KeyError(f"no model registered for role {role!r} and no 'default' fallback registered")
