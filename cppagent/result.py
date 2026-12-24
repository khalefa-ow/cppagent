"""TaskResult — the structured value every task execution produces."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

from cppagent.validation.harness import ValidationSpec


class ValidationResult(BaseModel):
    spec: ValidationSpec
    passed: bool
    detail: str | None = None
    data: dict[str, Any] = Field(default_factory=dict)
    """e.g. {"compile": CompileResult.model_dump()} — the raw structured evidence behind the verdict."""


class TaskResult(BaseModel):
    task_id: str
    success: bool
    output: Any = None
    """Structured payload specific to the task type (a CompileResult, a Patch summary, a dict, ...)."""
    artifacts: list[str] = Field(default_factory=list)
    """File paths produced/modified while executing this task (and its children)."""
    child_results: list["TaskResult"] = Field(default_factory=list)
    validation_results: list[ValidationResult] = Field(default_factory=list)
    error: str | None = None
    attempt: int = 1
    from_cache: bool = False


TaskResult.model_rebuild()
