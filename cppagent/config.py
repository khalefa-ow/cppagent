"""Settings that choose the underlying systems cppagent runs on.

Currently one choice: which backend the agent uses to *read* the codebase (see
intel/base.py). Resolution order, first hit wins:

  1. an explicit `CPPProject(code_intel=...)` argument
  2. the CPPAGENT_CODE_INTEL environment variable ("cpplib" or "codebase-memory")
  3. the config file: `CPPProject(config_path=...)`, else `<project root>/cppagent.toml`,
     else `<project root>/cppagent.json` (format is chosen by the file extension)
  4. the default, "cpplib"

Example cppagent.toml:

    [code_intel]
    backend = "codebase-memory"                    # or "cpplib" (default)
    command = ["/opt/bin/codebase-memory-mcp"]     # optional; default: codebase-memory-mcp on PATH
    project = "my-graph-project"                   # optional; default: discovered from the server
    timeout = 600                                  # optional; seconds per MCP call

The same settings in JSON (see docs/cppagent.json):

    {"code_intel": {"backend": "codebase-memory", "timeout": 600}}

Unknown keys are rejected so a typo doesn't silently fall back to the default backend.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

if sys.version_info >= (3, 11):
    import tomllib
else:  # pragma: no cover
    import tomli as tomllib

CONFIG_FILENAMES = ("cppagent.toml", "cppagent.json")
CODE_INTEL_ENV_VAR = "CPPAGENT_CODE_INTEL"


class CodeIntelConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    backend: Literal["cpplib", "codebase-memory"] = "cpplib"
    command: list[str] | None = None
    project: str | None = None
    timeout: float = 600.0


class CppAgentConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    code_intel: CodeIntelConfig = Field(default_factory=CodeIntelConfig)


def _parse(config_file: Path) -> CppAgentConfig:
    text = config_file.read_text()
    data = json.loads(text) if config_file.suffix.lower() == ".json" else tomllib.loads(text)
    return CppAgentConfig.model_validate(data)


def load_config(root_dir: str, path: str | None = None) -> CppAgentConfig:
    """Loads the config file (see module docstring for lookup) and applies environment
    overrides. An explicit `path` must exist; the implicit files under the project root are
    optional."""
    if path is not None:
        config_file: Path | None = Path(path)
        if not config_file.is_file():
            raise FileNotFoundError(f"cppagent config file not found: {path}")
    else:
        config_file = next((f for f in (Path(root_dir) / n for n in CONFIG_FILENAMES) if f.is_file()), None)
    config = _parse(config_file) if config_file is not None else CppAgentConfig()
    env_backend = os.environ.get(CODE_INTEL_ENV_VAR)
    if env_backend:
        config.code_intel = CodeIntelConfig.model_validate(
            {**config.code_intel.model_dump(), "backend": env_backend}
        )
    return config
