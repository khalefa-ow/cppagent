"""Cache protocol shared by MemoryCache and DiskCache.

Values are typed at the call site (`cache.get(key, SomeModel)`), so Pydantic models
(TaskResult, CompileResult, Plan, PromptSelection, ...) round-trip cleanly through either
backend without the cache itself needing to know their shapes.
"""

from __future__ import annotations

from typing import Protocol, TypeVar, runtime_checkable

from pydantic import BaseModel

T = TypeVar("T", bound=BaseModel)


@runtime_checkable
class Cache(Protocol):
    def get(self, key: str, model: type[T]) -> T | None: ...

    def set(self, key: str, value: BaseModel, ttl: int | None = None) -> None: ...
