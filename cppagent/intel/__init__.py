"""Pluggable code-understanding backends. See intel/base.py."""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal

from cppagent.intel.base import CodeIntelligence, CodeSnippet, SymbolInfo, materialize

if TYPE_CHECKING:
    from cppagent.project.cpp_project import CPPProject

BackendName = Literal["cpplib", "codebase-memory"]


def build_code_intelligence(
    spec: "BackendName | CodeIntelligence | None", project: "CPPProject", config_path: str | None = None
) -> CodeIntelligence:
    """`spec` is a backend name, an already-constructed CodeIntelligence (e.g. a test
    double), or None to resolve from environment/config file (see cppagent/config.py)."""
    if spec is not None and not isinstance(spec, str):
        return spec

    from cppagent.config import CodeIntelConfig, load_config

    if spec is None:
        cfg = load_config(project.root_dir, config_path).code_intel
    else:
        cfg = CodeIntelConfig.model_validate({"backend": spec}) if spec in ("cpplib", "codebase-memory") else None
        if cfg is None:
            raise ValueError(f"unknown code intelligence backend {spec!r}; expected 'cpplib' or 'codebase-memory'")

    if cfg.backend == "cpplib":
        from cppagent.intel.cpplib_backend import CpplibIntelligence

        return CpplibIntelligence(project)

    from cppagent.intel.codebase_memory import CodebaseMemoryIntelligence

    return CodebaseMemoryIntelligence(project.root_dir, command=cfg.command, project=cfg.project, timeout=cfg.timeout)


__all__ = ["CodeIntelligence", "CodeSnippet", "SymbolInfo", "materialize", "build_code_intelligence", "BackendName"]
