"""The task-result cache key (see runtime/runner.py).

It includes `project_source_hash`, a fresh hash of the project's current file contents
(CPPProject.source_hash(), never itself cached), so a cached result never survives a source
change. Model answers have their own key, built by LM (llm/lm.py).
"""

from __future__ import annotations

import hashlib
import json
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from cppagent.project.context import CollectedContext
    from cppagent.task import Task


def _hash(obj: Any) -> str:
    payload = json.dumps(obj, sort_keys=True, default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:24]


def build_task_cache_key(task: "Task", context: "CollectedContext", project_source_hash: str) -> str:
    payload = {
        "task": {
            "type": task.type.value,
            "description": task.description,
            "inputs": task.inputs,
            "expected_output": task.expected_output,
        },
        "context": context.to_cache_repr(),
        "source": project_source_hash,
    }
    return f"task:{_hash(payload)}"
