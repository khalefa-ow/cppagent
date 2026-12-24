"""Persistent cache backend — one JSON envelope file per key under
.cppagent/cache/<namespace>/<hash>.json.

The original key is stored inside the envelope (not just hashed into the filename), so a
hash collision reads as a miss rather than as another key's value.
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import TypeVar

from pydantic import BaseModel, ValidationError

T = TypeVar("T", bound=BaseModel)


class DiskCache:
    def __init__(self, root_dir: str):
        self.root_dir = Path(root_dir)
        self.root_dir.mkdir(parents=True, exist_ok=True)

    def _namespace(self, key: str) -> str:
        return key.split(":", 1)[0] or "misc"

    def _path_for(self, key: str) -> Path:
        digest = hashlib.sha256(key.encode("utf-8")).hexdigest()[:32]
        return self.root_dir / self._namespace(key) / f"{digest}.json"

    def get(self, key: str, model: type[T]) -> T | None:
        path = self._path_for(key)
        if not path.exists():
            return None
        try:
            envelope = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None
        if envelope.get("key") != key:
            # Hash collision (astronomically unlikely at 32 hex chars) — fail closed as a miss.
            return None
        expires_at = envelope.get("expires_at")
        if expires_at is not None and time.time() > expires_at:
            path.unlink(missing_ok=True)
            return None
        try:
            return model.model_validate(envelope["value"])
        except ValidationError:
            return None

    def set(self, key: str, value: BaseModel, ttl: int | None = None) -> None:
        path = self._path_for(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        envelope = {
            "key": key,
            "value": value.model_dump(mode="json"),
            "expires_at": (time.time() + ttl) if ttl is not None else None,
        }
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_text(json.dumps(envelope), encoding="utf-8")
        tmp.replace(path)
