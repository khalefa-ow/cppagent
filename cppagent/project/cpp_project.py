"""CPPProject — explicit project state wrapping cpplib's CPPCodebase, plus the
capabilities cpplib itself doesn't provide (raw-diff patching, source-hash-based cache
invalidation). Never a global: constructed once by the caller and threaded explicitly
through ExecutionState.

All paths this class accepts/returns (Patch.file_path, commit_patches()'s return value)
are root-relative, never root_dir-prefixed — see cpplib_adapter.to_relative_path for why
that normalization is necessary given how cpplib itself reports paths.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import TYPE_CHECKING

from cpplib import CPPCodebase, CppStandard

from cppagent.intel import BackendName, CodeIntelligence, build_code_intelligence
from cppagent.project.cpplib_adapter import stage_insert
from cppagent.project.patch import Patch, PatchApplier
from cppagent.validation.compile import CompileResult, build_compile_result

if TYPE_CHECKING:
    from cpplib import CodePiece
    from cpplib.semantic.scope_resolver import Symbol


class CPPProject:
    def __init__(
        self,
        root_dir: str,
        cmake_dir: str | None = None,
        cpp_standard: CppStandard | None = None,
        code_intel: "BackendName | CodeIntelligence | None" = None,
        config_path: str | None = None,
    ):
        """`code_intel` selects how the agent *reads* the codebase (symbol lookup, source
        extraction, dependencies): "cpplib" (the original in-process behaviour),
        "codebase-memory" (the codebase-memory-mcp server), or a ready-made CodeIntelligence.
        When None (default) it is resolved from the CPPAGENT_CODE_INTEL env var, then the
        config file at `config_path` (default `<root_dir>/cppagent.toml`), then "cpplib" —
        see cppagent/config.py. Compiling and patching always go through cpplib regardless."""
        self.root_dir = root_dir
        self.cmake_dir = cmake_dir
        self.cpp_standard = cpp_standard
        self.codebase = CPPCodebase(root_dir, cmake_dir=cmake_dir, cpp_standard=cpp_standard)
        self._patch_applier = PatchApplier(root_dir)
        self._raw_diff_patches: list[Patch] = []
        self._insert_patches: list[Patch] = []
        self.code_intel: CodeIntelligence = build_code_intelligence(code_intel, self, config_path)

    # --- thin pass-throughs to cpplib ---------------------------------------

    def get_symbol(self, name: str) -> "Symbol | None":
        return self.codebase.get_symbol(name)

    def extract_function(self, name: str) -> "CodePiece | None":
        return self.codebase.extract_function(name)

    def extract_class(self, name: str) -> "CodePiece | None":
        return self.codebase.extract_class(name)

    def get_all_functions(self) -> list["Symbol"]:
        return self.codebase.get_all_functions()

    def get_all_classes(self) -> list["Symbol"]:
        return self.codebase.get_all_classes()

    def get_dependencies(self, symbol_name: str) -> dict:
        return self.codebase.get_dependencies(symbol_name)

    # --- capabilities cpplib does not provide -------------------------------

    def stage_patch(self, patch: Patch) -> None:
        if patch.strategy in ("raw_diff", "write_file"):
            self._raw_diff_patches.append(patch)
        else:
            self._insert_patches.append(patch)

    def commit_patches(self) -> list[str]:
        """Applies all staged raw_diff/write_file patches first (immediately), then stages+generate()s
        all insert_function/insert_class patches as one batch, then reindexes — see
        cpplib_adapter module docstring point 5 for why the insert path must be staged
        then committed in a single generate() call rather than one call per patch.

        The staged queues are always emptied, even when a patch fails to apply — otherwise
        a malformed patch would stay staged and be re-applied (and fail again) ahead of
        every later commit, e.g. every remaining best-of-N candidate."""
        touched: list[str] = []
        raw_patches, self._raw_diff_patches = self._raw_diff_patches, []
        insert_patches, self._insert_patches = self._insert_patches, []

        for patch in raw_patches:
            if patch.strategy == "write_file":
                touched.append(self._patch_applier.write_file(patch))
            else:
                touched.append(self._patch_applier.apply_raw_diff(patch))

        if insert_patches:
            for patch in insert_patches:
                full_path = str(Path(self.root_dir) / patch.file_path)
                stage_insert(self.codebase, full_path, patch)
                touched.append(patch.file_path)
            self.codebase.generate()

        if touched:
            self.reindex()
        return touched

    def validate(self, clean: bool = True) -> CompileResult:
        success, message = self.codebase.validate(clean=clean)
        return build_compile_result(success, message, self.codebase.validator)

    def source_hash(self) -> str:
        """Hash of all indexed source files' contents (via mtime+size, not full re-read)
        — the first component of every compile/run/symbol/dependency cache key (see
        cache/keys.py), so those never survive a source change."""
        hasher = hashlib.sha256()
        for file_path in sorted((str(p) for p in self.codebase.file_index.list_files())):
            try:
                stat = Path(file_path).stat()
            except OSError:
                continue
            hasher.update(file_path.encode("utf-8"))
            hasher.update(str(stat.st_mtime_ns).encode("utf-8"))
            hasher.update(str(stat.st_size).encode("utf-8"))
        return hasher.hexdigest()

    def reindex(self) -> None:
        """Rebuilds CPPCodebase from disk. cpplib parses eagerly at construction and never
        incrementally re-syncs itself, so after commit_patches() writes new source, the
        in-memory symbol/dependency index is stale until this runs."""
        self.codebase = CPPCodebase(self.root_dir, cmake_dir=self.cmake_dir, cpp_standard=self.cpp_standard)
        self._patch_applier = PatchApplier(self.root_dir)
        self.code_intel.refresh()
