"""In-process cache backend — a bounded LRU dict."""

from __future__ import annotations

import time
from collections import OrderedDict
from typing import TypeVar

from pydantic import BaseModel

T = TypeVar("T", bound=BaseModel)


class MemoryCache:
    def __init__(self, max_entries: int = 10_000):
        self.max_entries = max_entries
        self._store: OrderedDict[str, tuple[BaseModel, float | None]] = OrderedDict()

    def get(self, key: str, model: type[T]) -> T | None:
        entry = self._store.get(key)
        if entry is None:
            return None
        value, expires_at = entry
        if expires_at is not None and time.time() > expires_at:
            del self._store[key]
            return None
        self._store.move_to_end(key)
        if not isinstance(value, model):
            return None
        return value

    def set(self, key: str, value: BaseModel, ttl: int | None = None) -> None:
        expires_at = time.time() + ttl if ttl is not None else None
        self._store[key] = (value, expires_at)
        self._store.move_to_end(key)
        while len(self._store) > self.max_entries:
            self._store.popitem(last=False)
