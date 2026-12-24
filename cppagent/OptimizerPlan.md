# Plan: one checkable contract between task markdown and code, and a measured optimizer loop

## Context

Goal: a robust, efficient C++ optimizer. I reviewed the agents, `usecase/run_task.py`, the
harness, the program store and the FastLanes use case (`.usecase/`: `task.json` + `stage*.md`)
together with the traces of its past runs. The agents share a sound core (one `Task`, one
harness, one repair loop, one program store). The weak point is the **boundary between the
markdown and the code**: the markdown states rules the code cannot check, and the code knows
things the markdown has to repeat by hand.

### What the review found (with evidence)

| # | Finding | Evidence |
|---|---------|----------|
| 1 | **The speed goal lives only in prose.** `stage4.md` asks for "at least 5x, compute only, I/O excluded", self-reported on stderr against a `BASELINE_COMPUTE_MS` constant the model copies into the source. The harness times whole-process wall time, never reads stderr, and `task.json` sets no `speedup`. | `work3` run 4 **passed** stage 4 while printing `speedup 0.000992696x over baseline 1 ms`; wall time went 1836 → 1820 ms. |
| 2 | **Optimize candidates are chosen by "it compiles".** `_quick_validate_correctness` compares with gold only when `inputs.gold_output_path` is set, and nothing sets it. The first candidate that builds wins; the others are never timed. | `modules/optimize_code.py:53-63`, `generate_code.py:215` |
| 3 | **Measurements are noisy and any gain counts.** Mean of N wall runs, `iterations: 1` in the use case, no warm-up (first run reads 190 MB cold), no noise margin: `ms < best_ms` accepts 1836 → 1813. | `exec_runner.py::measure_performance`, `programs.py::BestAttempt.after` |
| 4 | **One input per stage.** A stage checks one command line, so "still correct on the small data" became separate stages 5, 6 and `stage_encodings_check`. The optimizer learns that it broke the small input only after the stage passed, and `BestAttempt` may keep a "fastest correct" program that is wrong elsewhere. | `task.json` stages 5-6, 8 |
| 5 | **The same fact is written 2-3 times and drifts.** Paths (`../data/column.csv` in md, `data/column.csv` + `locate()` in json), a long hand-written `expected_output` restating the md, stage numbers inside the prose ("stage 5 checks…"), and how the agent shows measurements ("each optimization step is then shown…"). | `projects/.usecase/stage2.md` and `cppagent/.usecase/stage2.md` already differ; `nolearned/` renumbers the stages by hand |
| 6 | **Markdown is passed as one opaque string.** Repairs clip it at 6000 chars (`REPAIR_TASK_CHARS`), `stage1.md` is 8762, so a repair loses the end of the spec. Spec, hard constraints and advice for weak models ("`SUM(v)` is ONE token") are mixed, so nothing can be dropped safely. | `planner.py:188`; `work2`: 8 runs failing on the same parse error |
| 7 | **Implicit switches.** `"setup_args" in description` appends the values; `iterations` present means "speed task". | `run_task.py:319`, `optimize_code.py::is_speed_task` |
| 8 | The model optimizes blind: its only profile is whatever the program prints. `perf` is installed and unused. Attempts that were correct but no faster leave no record of *what* was tried. | `with_measurements`, `repair_loop` history |

## Handoff notes for the implementer

This plan is written to be executed in a later session without this conversation.

- Repo: `/mnt/data/agent-workspace/projects/cppagent`, branch `split-output` (branch off it;
  commit only when the user asks). Read `CLAUDE.md` first: its invariants hold (verification is
  never planned, all model calls through `LM`, all project access through `tools/registry.py`,
  typed trace events in `trace/events.py` with viewer support in `trace/viewer.html`).
- Commands: `uv sync --extra dev`, `uv run pytest tests/unit`. Unit tests never call a model:
  use `tests/fakes.py` (`FakeLM`, `RecordingTracer`, `build_test_state()`) and the
  `tiny_cpp_project` fixture (copied to `tmp_path`; never build the fixture in place).
- User preference: wrap failure-prone code in try/except and report the error. Hints added to
  a prompt (profile, ledger, baseline) must never fail a task; follow the existing
  `except Exception as exc: print(...)` pattern in `optimize_code.py` and `programs.py`.
- Every phase must leave existing `task.json` files and tests working. No stage key is removed.
- Files to read before starting, in this order: `usecase/run_task.py` (config keys, `make_task`),
  `usecase/common.py::output_checks`, `cppagent/validation/harness.py` (`_run_now`, `_compare`,
  `_check_speedup`, `run_target_inputs`), `cppagent/project/exec_runner.py::measure_performance`,
  `cppagent/validation/performance.py`, `cppagent/modules/optimize_code.py`,
  `cppagent/modules/generate_code.py::apply_candidates_and_select`,
  `cppagent/modules/fix_code.py::fix_candidate_check`, `cppagent/runtime/agent_base.py::repair_loop`,
  `cppagent/runtime/programs.py` (`BestAttempt`, `choose_start`, `_save_result`),
  `cppagent/runtime/planner.py::maybe_create_repair_task`.
- The use case to migrate: `/mnt/data/agent-workspace/projects/.usecase/` (`task.json`,
  `stage1.md` … `stage6.md`, `stage_encodings*.md`). `cppagent/.usecase/` is an older,
  git-ignored copy with run folders (`work0` … `work6`) whose traces are the evidence below.
- Do not implement `forge` (`cppagent/Plan.md`); it is unrelated planned work.

## Design rule

**Markdown says what the program must do. Code owns everything that is run, compared or
measured, and writes that part of the prompt itself.** A number the task asks for is a number
the harness reads.

## Changes

### Phase 1: the stage file is the contract (`cppagent/taskspec.py`, new)

Move config loading out of the script `usecase/run_task.py` (`load_config`, `merge_stage`,
`resolve_stage`, `fill`, `locate`, `make_task`) into the package as `cppagent/taskspec.py`, with a
pydantic `StageSpec`. `run_task.py` keeps the CLI, `Progress` and `StageRunner`.

- **Front matter.** A stage `.md` may start with a `---` YAML block holding any stage key
  (`cases`, `check`, `time`, `speedup`, `metric`, `timeout`, `optional`, …). It overrides the
  same key in `task.json`, which keeps only run-wide settings (models, `output_dir`,
  `setup_args`, stage order). Existing configs keep working unchanged. PyYAML is already in the
  environment through litellm; declare it in `pyproject.toml`.
- **Sections.** Recognized headings: `## Goal`, `## Interface`, `## Constraints`, `## Hints`,
  `## Done`. A file without headings is all Goal (today's behaviour). Stored on the task as
  `metadata["sections"]`; `maybe_create_repair_task` keeps Goal/Interface/Constraints whole and
  clips Hints first, replacing the flat 6000-char cut.
- **Placeholders in the body**: `{data_dir}`, `{output_dir}`, `{agent_dir}`,
  `{setup_args.<key>}`, `{case.<name>.command}`. An unknown placeholder is an error at load
  time. This replaces hard-coded `../data/…` paths and the `"setup_args" in description` test.
- **Generated "How this is checked" block**, appended by code from the specs: each case's exact
  command line and comparison, the metric and the goal with the measured baseline. It replaces
  hand-written `expected_output` (still accepted, appended as is).
- **`run_task.py --check`**: prints, per stage, the resolved contract and the exact text the
  agent will receive, and validates files and placeholders, without calling a model.

### Phase 2: several cases per stage (`validation/harness.py`, `usecase/common.py`)

```yaml
# task.json (top level) or front matter
cases:
  small: {args: [data/column.csv, q1.txt], expected: gold1.txt}
  big:   {args: [data/big.csv, q2.txt],   expected: gold2.txt, timeout: 600}
# stage front matter
check: [big, small]     # all must match
time: big               # the case the speed goal is measured on
```

- `output_checks` emits one `COMPARE_OUTPUT` spec per case, with `config["case"]` and
  `config["args"]`. `_run_now` runs and caches per case (`run_cache[case]`); failure details start
  with the case name and command line. A single `args`/`expected` stays as the unnamed case.
- `carry: true` (default) on a case: once a stage that checks it passes, later stages check it
  too. Stages 5, 6 and `stage_encodings_check` then disappear from the FastLanes use case.
- `is_correct` and `choose_start` already go through `validate_task_result`, so the fastest
  *correct* program now means correct on every case.

### Phase 3: the harness owns the metric (`project/exec_runner.py`, `validation/performance.py`, `harness.py`, `runtime/programs.py`)

- `measure_performance`: one untimed warm-up run, then N timed runs (default 3 for a speed
  stage), keep all samples, report **min** and spread. `PerformanceResult` gains `samples` and
  `metric_value`; `runtime_ms` stays the headline number so existing readers keep working.
- `metric` key: `wall` (default) or `{stderr: 'compute total ([\d.]+) ms'}`. The harness parses
  the value from the stderr of its own runs for the baseline and for every attempt, and computes
  the speedup itself. `BASELINE_COMPUTE_MS` in the source and the self-printed speedup line go
  away. Guards: a reported value above the wall time, or missing, fails the check with a
  message naming the expected line.
- Baseline for a stderr metric: when the unchanged program does not print it, the first attempt
  is "add the timers only", accepted only if every case still matches and wall time stays within
  the noise margin; the baseline is then taken from that program.
- Noise margin: "faster" in `BestAttempt.after` and `evaluate_performance` means better by more
  than `max(3%, 2 × spread)`. A result within the margin of the goal is re-measured, baseline
  and candidate alternating.
- `is_speed_task` reads an explicit flag (`speedup`, `time` or `metric` present); `iterations`
  alone remains a fallback.

### Phase 4: the optimizer loop (`modules/optimize_code.py`, `modules/generate_code.py`, `runtime/agent_base.py`)

- **Fastest correct candidate wins.** `handle_optimize_code` checks every candidate against the
  task's correctness specs (`validate_task_result` without PERFORMANCE, like
  `fix_candidate_check`), times the correct ones and keeps the fastest; `apply_candidates_and_select`
  gets a `score` hook. Removes the dead `gold_output_path` path.
- **Ledger of what was tried.** Every attempt, including correct-but-no-faster ones, records
  `changed` symbols and before/after metric in the program store; `repair_loop` passes the last
  entries to the next attempt ("per-block sums: 1836 → 1820 ms, within noise, dropped").
- **Profile evidence.** With `perf` on PATH, `with_measurements` adds the top symbols of
  `perf record` on the timed case (skipped silently otherwise, wrapped in try/except like the
  other hints). EvolveAgent and SkyDiscoverAgent get the same text through `EvolveAgent._evaluate`.

### Phase 5: migrate and document

- Rewrite the FastLanes use case in the new format: 5 stages (data, engine, learned index,
  optimize with `speedup: 5` + `metric`, optional encodings), cases `small`/`big`, no paths or
  stage numbers in the prose, weak-model advice under `## Hints`. I will migrate
  `projects/.usecase/` (the newest copy) and leave `cppagent/.usecase/` as it is.
- Update `usage.md`, `README.md`, `CLAUDE.md`, `docs/architecture.html` (run_task flow), the
  `run_task.py` docstring and `usecase/task.example.json`.
- **Write the manual for task markdown: `docs/task-markdown.md`** (new, linked from `README.md`
  and `usage.md`). Its reader is someone writing a use case who has not read the code. Contents:
  1. *What goes where*: the design rule in one paragraph, and a table "you write / the agent
     adds / the harness checks" (spec and hints; baseline, code status, "How this is checked";
     cases, metric, speedup).
  2. *A minimal stage file*, complete and runnable against `tiny_cpp_project`, then the same
     file growing: a second case, a speed goal, a stderr metric.
  3. *Front matter reference*: every key with type, default, where else it may be set
     (`task.json`, flag) and which wins. Generated from the `StageSpec` field descriptions by
     `run_task.py --check --keys`, so the manual and the code cannot drift; a unit test fails
     when the table in the manual differs from the generated one.
  4. *Sections*: `## Goal`, `## Interface`, `## Constraints`, `## Hints`, `## Done`: what
     belongs in each, what a repair keeps in full and what it clips first.
  5. *Placeholders*: the list, with an example of each, and the load-time error for an unknown one.
  6. *Cases and carried checks*: defining `cases`, `check`, `time`, `carry`, with the FastLanes
     small/big example.
  7. *Speed goals*: `speedup`, `metric`, how the baseline is taken, warm-up, min of N, the
     noise margin, and the line format a stderr metric needs.
  8. *What not to write*: paths to data, stage numbers, how the agent measures, a baseline
     constant in the source, a restated `expected_output`. Each with the before/after from the
     FastLanes stage files.
  9. *Checking a file*: `run_task.py --check` and how to read its output.
  10. *Migrating an old `task.json`*: key by key, with the FastLanes diff as the worked example.
  Every example in the manual is loaded by a unit test (`tests/unit/test_manual_examples.py`
  extracts the fenced blocks and runs them through `taskspec`), so the manual stays correct.

### Phase 6: remove code that is not needed

Goal: the package ends smaller than it started. Each phase deletes what it replaces in the
same commit, and a final pass removes what nothing uses. Rule for every removal: grep the
name across `cppagent/`, `usecase/`, `tests/`, `../cppagent-usecases/` and the docs first;
delete the code together with its tests and doc mentions; run `uv run pytest tests/unit`
after each group. Anything a planner prompt names (`planner.py::_VALIDATION_CONFIG_GUIDANCE`)
is removed from the prompt too.

Replaced by this plan (delete in the phase that replaces it):

- Phase 1: `load_config`, `merge_stage`, `resolve_stage`, `fill`, `locate`, `make_task` in
  `usecase/run_task.py` (moved, not copied); the `"setup_args" in description` branch; the
  60-line key list in the `run_task.py` docstring (generate `--help` text from `StageSpec`
  field descriptions instead, one source).
- Phase 2: stages 5, 6 and `stage_encodings_check.md` of the use case; `missing_expected`
  if the per-case check in the harness covers it.
- Phase 3: the `target_ms` / `compare_to` branches of `evaluate_performance` and the non-speedup
  PERFORMANCE branch at the end of `harness.py::_dispatch` (including the `current_performance`
  key, used nowhere else), if no config or test other than their own unit tests uses them;
  the matching lines of the planner guidance and `prompts/selector.py`.
- Phase 4: `_quick_validate_correctness` and `inputs.gold_output_path` (never set by any caller).

#### Inventory of code that is not needed

Found by scanning every top-level name, method, class field and enum value of `cppagent/` and
`usecase/` for uses outside its own definition, and every tracked non-Python file for
references. The scan found no module that is never imported: the package is already tight, so
this list is short. "Tests only" means the name is used by unit tests but by no source code.

**A. Dead: defined, used by nothing (delete, no behaviour changes)**

| What | Where | Note |
|------|-------|------|
| `ValidationSpec.harness_task` | `cppagent/validation/harness.py:59` | read nowhere, no test |
| `TaskType.ANALYZE_FAILURE`, `TaskType.BUILD_HARNESS` | `cppagent/task.py:38-39` | only defined |
| `output.get("current_performance")` | `cppagent/validation/harness.py` (`_dispatch`, PERFORMANCE branch) | no code writes that key |
| `ContextCollectedEvent.num_symbols`, `.num_code_pieces`, `.num_chars` | `cppagent/trace/events.py:99-101` | check the emitter and `trace/viewer.html`; drop the fields neither sets nor shows |
| `AnyEvent` | `cppagent/trace/events.py:380` | defined, never referenced |
| `openspec/` (`config.yaml`, two `.gitkeep`) | repo root | referenced by nothing |

**B. Used by tests only: delete with their tests**

| What | Where | Tests to delete or adjust |
|------|-------|---------------------------|
| `inputs.gold_output_path` and `_quick_validate_correctness` | `cppagent/modules/optimize_code.py:53-63` | 2 uses in `tests/unit/test_optimize_code_module.py`; replaced by Phase 4 |
| `register_custom_comparator` and `ComparisonMode.CUSTOM` | `cppagent/validation/compare.py:61` | 2 test uses; no caller registers a comparator, and `run_task.py` hides `custom` from `--compare` |
| `TaskType.FIND_SYMBOL`, `TaskType.INSPECT_CODE` | `cppagent/task.py:27-28` | 3 test uses; no handler, selector or planner rule names them. Keep only if the planner's JSON schema must offer them (`PLANNABLE_TASK_TYPES`); decide by running the planner tests |

**C. Reachable only through a path nothing takes: confirm, then delete**

| What | Where | How to confirm |
|------|-------|----------------|
| `target_ms` / `compare_to` branches of `evaluate_performance`, the non-speedup PERFORMANCE branch of `_dispatch`, their planner guidance lines, the `has_performance_target` signal and the `performance_target_reminder` prompt | `validation/performance.py`, `validation/harness.py`, `runtime/planner.py`, `prompts/selector.py`, `prompts/prompts.json` | no `task.json`, use case or agent sets `target_ms`; only a planner-written spec could. After Phase 3 `min_speedup` + `metric` covers it. If a fixed time limit is wanted, keep `target_ms` alone and drop `compare_to` |
| `ComparisonMode.GOLD_FILE` | `validation/compare.py`, `runtime/planner.py` | `expected` already accepts a file path; hidden from `--compare` |
| `TaskType.MEASURE_PERFORMANCE`, `APPLY_PATCH`, `COMPILE`, `RUN`, `TEST`, `COMPARE_OUTPUT` | `cppagent/task.py` | they exist only so `planner.py::VERIFICATION_TASK_TYPES` can reject them. Replace by rejecting any type outside `PLANNABLE_TASK_TYPES`, then delete the ones nothing else names (`MEASURE_PERFORMANCE`, `APPLY_PATCH` are named only in `planner.py`) |
| Last two fallbacks of `_resolve_text` (rerun of an earlier `run` tool call; a child's stdout) | `validation/harness.py:263-269` | run `tests/unit/test_harness_run_output.py` with them removed; keep whichever a real agent path still needs |

**D. Legacy readers: ask the user first**

| What | Where | Why ask |
|------|-------|---------|
| `LEGACY_PROGRESS`, `LEGACY_NOTES`, `Progress._read_legacy` | `usecase/run_task.py` | `projects/.usecase/worka/recursive/` still holds `.run_task_stage` and `.run_task_notes` |
| `ProgramStore.import_legacy`, `LEGACY_LAST_GOOD` | `cppagent/runtime/programs.py`, called in `agent_base.py::_run` | reads `.cppagent/status/last_good` of old run folders; 2 test uses |

**E. Files that are reference material, not code: ask the user first**

| What | Referenced by |
|------|---------------|
| `code_gen_prompts/` (6 files, ~350 lines) | only docstrings in `toolagent/prompts.py`, `toolagent/subagents.py` and `cppagent/ToolAgentPlan.md`; `toolagent/templates/` is what the code loads |
| `cppagent/RecursiveAlg.png` | only `cppagent/Questions.md` |
| `docs/algorithms.html`, `docs/cppagent.json` | nothing; check whether they are still current before keeping |

**F. Removed because this plan replaces it** (listed under "Replaced by this plan" above):
the config functions of `run_task.py`, the `"setup_args" in description` branch, the
hand-kept key list in its docstring, `missing_expected`, use-case stages 5, 6 and
`stage_encodings_check.md`, `BASELINE_COMPUTE_MS` and the self-printed speedup line in the
stage text.

**Checked and needed (do not remove):** `_Handler.do_GET` / `do_POST` / `log_message` in
`trace/web.py` (called by `http.server`), `toolagent/templates/instructions.md` and `memory.md`
(loaded by name at run time), `Task.metadata["num_candidates"]` (read by `generate_code.py`).

Not to remove: any of the six agents, the trace viewer, the answer cache, `forge` planning
documents (`Plan.md`, `Questions.md`).

Report at the end: lines removed and added per phase (`git diff --stat`), and every candidate
that was kept, with the reason.

## Order and size

Phases 1-2 fix the contract and are independent of the agents. Phase 3 makes the speed goal
real. Phase 4 touches only the recursive agent's optimize handler plus shared hints. Each phase
is one commit and leaves old configs working.

## Verification

- Unit tests (no model, `FakeLM`): `tests/unit/test_taskspec.py` (front matter, sections,
  placeholders, unknown keys, old `task.json` gives the same `Task` as before);
  `test_harness_cases.py` (two cases, one failing, carried cases); extend
  `test_exec_runner.py`/`test_optimize_measurements.py` (warm-up, min, stderr metric, noise
  margin, missing metric line), `test_optimize_code_module.py` (fastest of three correct
  candidates; a faster wrong one is rejected), `test_fix_loop.py` (Hints clipped before
  Constraints), `test_programs.py` (ledger).
- `uv run pytest tests/unit` passes, including the `requires_cmake` tests on `tiny_cpp_project`.
- `uv run python usecase/run_task.py --config ../.usecase/task.json --check` prints the resolved
  contract for every stage.
- Live: rerun the FastLanes optimize stage with `deepseek/deepseek-chat` from a passed stage-3
  program. Expected: the stage fails when the harness-measured speedup is below 5x (it passes
  today), the trace shows per-case comparisons and the metric samples, and a program that
  breaks the small data is rejected inside the optimize stage.
