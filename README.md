# cppagent

A recursive, LLM-driven framework for C++ code generation, repair, and optimization — built on [cpplib](https://github.com/khalefa-ow/cpplib) for C++ understanding and [LiteLLM](https://github.com/BerriAI/litellm) as the model interface.

The core abstraction is a recursive `Task`: given to a planner, which decides whether it can run directly (usually a single tool call) or needs decomposition into subtasks. Plans contain only the code work (`generate_code`, `fix_code`, `optimize_code`, inspection); code tasks run their handler directly, without another planning call. Verification is never planned. Each task declares its acceptance criteria as `ValidationSpec`s, and after the work is done the framework builds the project, runs the target named by `inputs.target_name` and compares its output by itself. Subtasks run in dependency order and may themselves recurse. Failures (compile errors, output mismatches, missed performance targets) spawn new tasks, `fix_code` or `optimize_code`, through the *same* recursive engine, never a separate repair pipeline. Those tasks are verified the same way. This is a loop. While the checks fail and `max_attempts` isn't used up (the first try counts as attempt 1), the failing task gets another repair. Each repair is a sibling (`1.2`, `1.3`, …) and carries the original task, the latest failure in full (compiler errors or the output diff) and a one-line summary of every earlier failed attempt. The loop stops at the first repair that passes.

A compile error names a file and line, so `fix_code` knows which function to change. A wrong output does not. For a small project, `fix_code` then first runs a *debug probe*: the model writes a temporary copy of one source file with extra stderr prints (`PROBE ...`, e.g. a round trip of the encoded data and the row range of one failing query), the agent builds and runs it on the failing input, and puts the file back. The failure analysis then reads the whole source and the probe's output before it names the likely functions, and its reasoning goes to the fixer with them. When an attempt leaves the output exactly as it was, the next one is told which functions that attempt aimed at (`ruled_out_symbols`), as a hint, not as a ranking.

Tasks judged on speed (a `PERFORMANCE` check, `inputs.iterations` or `inputs.metric`, or `optimize_code`) get a measured baseline before any work: `run_task` builds and times the program as it is, once per run, and adds the measurement to the task and every subtask under it, so the model never has to invent a baseline. A measurement is one warm-up run and then the fastest of several timed runs; it is either the wall time or a number the program prints on stderr (`metric`), and differences within the noise (3%, or twice the spread) do not count as faster.

Every agent keeps every program it produced in `<project>/.cppagent/programs/` (`runtime/programs.py`). One record is saved per attempt: the first try and every fix round of a run, passed or failed, with the task, the stage, the checks, what changed, what failed and the measured times (`index.json`, readable as `programs.md`; the code files are in `files/<hash>/`, identical programs stored once). A short summary goes into the next run's task. A failed run after a passed one is put back to the latest passed program, so a failed stage never leaves broken code behind (`agent.revert_failed_runs = False` keeps the failed files instead). A task judged on speed starts from the fastest correct program among those its own stage and the stage before it produced: the agent builds, checks and times them when there is more than one. A stage with a speed goal (`"speedup": 5` in the task file) is timed by the agent before the stage and after every attempt: a correct but too slow attempt does not pass, and each further attempt optimizes the fastest correct program so far (an attempt that breaks the program or is no faster is put back to it) until the goal is reached or `max_attempts` is used up. If the goal is missed the stage fails, and a rerun continues from the fastest correct program against the same baseline. Only code files are handled: C++ sources and headers, CMake files and Python, never data or build trees.

## Install

```bash
uv sync --extra dev
```

Requires `cmake` and a C++ compiler on `PATH` for anything that compiles/runs C++ (most tests, and the example).

## Usage

```bash
uv sync --extra dev                      # install (add --extra rlm for the rlm and dspy agents)
export DEEPSEEK_API_KEY=...              # or put it in a .env at the repo root; other LiteLLM providers work too

# your own project and task (see "Running your own task")
uv run python usecase/run_task.py --output-dir ~/work/myproj --task "Fix the crash in parse()" \
    --target my_app --expected expected.txt --model deepseek/deepseek-chat --agent recursive|rlm|dspy|tool|evolve|skydiscover|all

# demos (the end-to-end use cases live in a separate repository, cppagent-usecases, that isn't public yet)
uv run python ../cppagent-usecases/e2e_generate_and_fix.py --model deepseek/deepseek-chat
uv run python ../cppagent-usecases/e2e_create_cmake_project.py --keep --web    # --web: live step-through viewer

# look at a run afterwards
python -m cppagent.trace.web <project_root> --open                # or open .cppagent/traces/run_NNNNNN.html

uv run pytest tests/unit -m "not requires_cmake"                  # tests (no model calls)
```

From Python, see Quick start. Every run writes its trace under `<project>/.cppagent/traces/`.

**Plan check.** After planning, the recursive agent checks the plan (tools exist and are allowed, no verification steps, valid dependencies) and asks the planner once more if it fails. A planner that finds a leaf plan simple and certain, one `direct_tool` call, can set `skip_plan_check` on its `Plan` to run it as is. A bad call then fails the leaf instead of being retried. Decomposed plans and verification tools are always checked.

## Quick start

```python
from cppagent import (
    CPPProject, ModelRegistry, LM, Role, DiskCache, PromptRegistry, RecursiveCodeAgent, Task, ValidationSpec,
)
from cppagent.validation.compare import ComparisonMode, ComparisonSpec
from cppagent.validation.harness import ValidationType

project = CPPProject(root_dir="/path/to/your/cpp/project")

models = ModelRegistry()
models.register(Role.PLANNER, LM(model="anthropic/claude-sonnet-4-5"))
models.register("default", LM(model="anthropic/claude-sonnet-4-5"))  # covers coder/repair/optimizer/context

agent = RecursiveCodeAgent(
    project=project,
    models=models,
    prompts=PromptRegistry("cppagent/prompts/prompts.json"),
    cache=DiskCache(".cppagent/cache"),
)

result = agent.run(Task(
    description="Implement HashJoin::probe.",
    inputs={"target_name": "join_app"},  # the program validation builds and runs
    validation=[
        ValidationSpec(type=ValidationType.COMPILE),
        ValidationSpec(type=ValidationType.COMPARE_OUTPUT, config=ComparisonSpec(
            mode=ComparisonMode.EXACT, actual="$run_output", expected="reference_output.txt").model_dump()),
    ],
    max_attempts=2,
))
print(result.success, result.child_results)
```

Traces are written to `<project_root>/.cppagent/traces/run_NNNNNN.jsonl` (full recursive execution tree, one JSON object per line), with a self-contained `run_NNNNNN.html` next to it after every run. That page is the step viewer described below, with the run embedded so it opens straight from disk: the task tree, a timeline of every event, and each step's LLM calls, tool calls, patches, compiles, program output, validations and repairs. To render an existing trace: `python -m cppagent.trace.html path/to/run_NNNNNN.jsonl`.

To step through a run one event at a time, start the local viewer: `python -m cppagent.trace.web <project_root | traces dir | run_NNNNNN.jsonl | dir of projects> [--port 8765] [--open]`. It shows a timeline of every event, the task tree with each task's status at the current step, and the step's full detail: prompts, model output with generated files shown as code, program output, validation diffs and repairs. It follows runs that are still in progress. `../cppagent-usecases/e2e_create_cmake_project.py --web` serves it with a **New run** form. You first choose the model: one of the suggestions for the API keys you have set, or any LiteLLM string under Other. The task description, expected output, temperature and max attempts are under Task settings, and each run is watched live. By default the run then **steps through every LLM call**. It stops before each call is sent, where you can read or edit the messages. It stops again when the response arrives, before the agent uses it. There you read the response, with any code files shown as code, and can edit it. You can continue, continue without further stops, or abort the run. `--no-pause` turns this off by default, and the header switch toggles it mid-run. The trace records what was actually sent and used. Edited calls and responses are marked, and the original response is kept. This works through `LM(gate=InteractiveGate())` (see `cppagent/llm/gate.py`) and a `Launcher` passed to `start_server` (see `cppagent/trace/web.py`).

**Cache and tokens.** `LM(cache=DiskCache(...))` stores every model answer, keyed on the model, its settings, the exact messages sent and the candidate number. An identical request later replays the stored answer instead of calling the provider. The rest of the agent still runs for real: files are written, the project is built and the output is checked. The demo's **Use cache** checkbox (or `--no-cache`) turns this on or off, and its cache lives in `.cppagent/demo/llm_cache/`. Every run records its token usage on the trace's `run.finish` event: tokens spent on provider calls, and tokens saved by cache hits, in total and per role (`RecursiveCodeAgent.last_usage` holds the same numbers). The viewer shows these figures, and the demo prints them at the end of each run. The demo also appends them to `.cppagent/demo/token_usage.jsonl`.

Every LLM HTTP call is traced. `llm.request` / `llm.response` events carry the full prompt messages and raw model output, and each call gets its own events, including schema-repair retries. `llm.error` records a rejected `response_format` hint (recovered), unparseable output, and provider failures such as auth errors (fatal). Prompts contain project source, so pass `LM(..., trace_content=False)` to keep only metadata (hashes, token usage, latency, errors).

## The RLM agent (dspy.RLM)

`RLMCodeAgent` in `cppagent/rlm/` is a second agent with the same interface: `agent.run(task) -> TaskResult`, the same `Task`, the same `ValidationSpec`s and the same fix loop. It uses a different engine. There is no planner and there are no generate/fix modules. A [`dspy.RLM`](https://dspy.ai) (Recursive Language Model) works on the task in a sandboxed Python REPL. At each iteration the model writes Python, which runs, and the model reads its output before the next step. That code calls the project through plain functions: `list_files`, `read_file`, `write_file`, `apply_diff`, `find_symbol`, `extract_function`, `extract_class`, `build`, `run_program` and `check`. `check` runs the task's own acceptance checks. The code can also call `llm_query()` for sub-questions. When the model is done, it `SUBMIT`s a summary.

The framework then verifies the task itself, exactly as for `RecursiveCodeAgent`. While the checks fail and `max_attempts` allows, a repair task (`1.1`, `1.2`, …) carrying the latest failure gets a fresh RLM run. Tool calls go through the `ToolRegistry`, so `allowed_tools` is enforced and they are traced. Model calls go through cppagent's `LM` via a dspy engine (`cppagent/rlm/engine.py`), so the answer cache, the step-through gate, `llm.*` trace events, the viewer and token usage all work unchanged.

```bash
uv sync --extra dev --extra rlm   # dspy; the default sandbox also needs Deno on PATH
```

```python
from cppagent.rlm import RLMCodeAgent

models = ModelRegistry()
models.register(Role.RLM, LM(model="anthropic/claude-sonnet-5"))          # writes the REPL code
models.register(Role.RLM_SUB, LM(model="anthropic/claude-haiku-4-5-20251001"))  # llm_query(); optional
agent = RLMCodeAgent(project=project, models=models, max_iters=30, max_llm_calls=30)
result = agent.run(task)   # same Task as above
```

`max_iters` and `max_llm_calls` bound one RLM run (one attempt). `interpreter_factory=` swaps out dspy's Deno/Pyodide sandbox. `../cppagent-usecases/e2e_create_cmake_project.py --agent rlm` (or the **Agent** field of the `--web` form) runs the CMake example with this agent.

## The DSPy ReAct agent (DSPyCodeAgent)

`DSPyCodeAgent` in `cppagent/dspyagent/` is a dspy agent that does not use RLM. It has the same interface, `Task`, checks and fix loop as the others. A [`dspy.ReAct`](https://dspy.ai) module works on the task one tool call at a time. At each step the model writes a thought, picks one tool and gives its JSON arguments. The tool runs on the host, with no sandbox, and its result goes into the trajectory for the next step. When the model calls `finish`, a ChainOfThought step writes the summary. The tools are the same functions the RLM agent calls from its REPL (`read_file`, `write_file`, `apply_diff`, `build`, `run_program`, `check`, …), so `allowed_tools` is enforced and every call is traced. dspy's adapter puts the tools in the prompt and parses the reply, so, unlike `ToolAgent`, the model does not need native tool calling. Verification, repairs and the `LM` bridge (cache, gate, trace, usage) are shared with `RLMCodeAgent` (`cppagent/rlm/base.py`, on top of `cppagent/runtime/agent_base.py`, which every agent shares).

```bash
uv sync --extra dev --extra rlm   # dspy; no Deno needed
```

```python
from cppagent.dspyagent import DSPyCodeAgent

models.register(Role.DSPY, LM(model="anthropic/claude-sonnet-5"))
agent = DSPyCodeAgent(project=project, models=models, max_iters=30)   # max_iters: tool calls per attempt
result = agent.run(task)
```

`../cppagent-usecases/e2e_create_cmake_project.py --agent dspy` (or the **Agent** field of the `--web` form) runs the CMake example with this agent.

## The tool-calling agent (ToolAgent)

`ToolAgent` in `cppagent/toolagent/` is a fourth agent with the same interface and fix loop. It works the way Claude Code does, and its prompts are written for C++ work in `cppagent/toolagent/templates/`. There is one conversation. The model calls tools natively (through LiteLLM's `tools=`). Each result is sent back, and this repeats until the model replies without a tool call.

The core tools are `Read`, `Edit`, `Write`, `Glob`, `Grep`, `Bash`, `AskUserQuestion`, `EnterPlanMode`/`ExitPlanMode` and `Agent` (subagents: `Explore`, `Plan`, `general-purpose`). The C++ toolkit adds `Build`, `Run`, `Check` and `FindSymbol`. The core does not depend on C++, so `tools=` can swap in another toolkit.

After the model finishes, the task's checks run as for the other agents. A failure is added to the same conversation as a repair message (`1.1`, `1.2`, …), so the model continues with what it already knows. Subagents are traced as child tasks.

```python
from cppagent import AgentConfig, AgentHooks, ToolAgent

models.register(Role.TOOL, LM(model="anthropic/claude-sonnet-5"))                # the conversation
models.register(Role.TOOL_SUB, LM(model="anthropic/claude-haiku-4-5-20251001"))  # subagents; optional
agent = ToolAgent(project=project, models=models, config=AgentConfig(max_turns=40, plan_mode=False))
result = agent.run(task)
```

`AgentConfig` settings:
- `compact_at_tokens` / `keep_recent`: when older messages are replaced by a summary.
- `permission_mode`: `auto` (the default; blocks Bash commands matching `bash_deny`), `ask` or `read_only`.
- `plan_mode`: start read-only until `ExitPlanMode` is approved.
- `memory_dir`: persistent memory indexed by `MEMORY.md`.
- `instruction_files`: `AGENT.md` and `CLAUDE.md` in the project root, if present, are added to the prompt.

`AgentHooks` supplies `ask_user`, `approve_plan` and `confirm`. Without them the agent runs headless: questions are answered with "use your recommendation" and plans are approved.

`task.allowed_tools` is still enforced: a tool is only offered when the registry tools it uses (`apply_patch`, `compile`, `run`, `find_symbol`, `bash`) are allowed. The model must support tool calling. `../cppagent-usecases/e2e_create_cmake_project.py --agent tool` runs the CMake example with this agent. The design is in `cppagent/ToolAgentPlan.md`.

## Architecture

All six agents share `BaseAgent` (`runtime/agent_base.py`), which wraps every run in tracing, token accounting and the code status. They differ only in how one attempt is made. Every model call goes through `LM`, every project change goes through the `ToolRegistry`, and the validation harness alone decides whether an attempt passed.

[docs/architecture.html](docs/architecture.html) draws this in more detail: the layers, one task's path through `run_task`, and the repair loop. Open it in a browser.

```mermaid
flowchart TB
    caller["Caller / usecase<br/>agent.run(Task)"]

    subgraph agents["Agents (same Task, checks and fix loop)"]
        direction LR
        rec["RecursiveCodeAgent<br/>agent.py"]
        rlm["RLMCodeAgent<br/>rlm/agent.py"]
        dsp["DSPyCodeAgent<br/>dspyagent/"]
        tool["ToolAgent<br/>toolagent/"]
        evo["EvolveAgent<br/>evolveagent/"]
        sky["SkyDiscoverAgent<br/>skydiscoveragent/"]
    end

    base["BaseAgent — runtime/agent_base.py<br/>run wrapper: tracer, usage, run.start/finish, HTML report<br/>program store: .cppagent/programs/ (every attempt, revert, choice of the start program)<br/>_solve: attempt → check → repair loop"]
    dbase["DSPyAgentBase — rlm/base.py"]

    subgraph recursive["Recursive engine"]
        runner["runtime/runner.py<br/>run_task: baseline (speed tasks) → plan → execute / recurse → check → repair"]
        planner["runtime/planner.py<br/>plans, repair tasks"]
        modules["modules/<br/>generate / fix (debug probe) / optimize_code"]
        prompts["prompts/<br/>prompts.json, selector, composer"]
    end

    subgraph dspyside["dspy engines"]
        dspymod["dspy.RLM (sandboxed REPL)<br/>dspy.ReAct (one tool per step)"]
        rtools["rlm/tools.py<br/>read_file, write_file, build, check…<br/>(build/run/check via tools/project_ops.py)"]
        engine["rlm/engine.py<br/>dspy LM → cppagent LM"]
    end

    subgraph toolside["Tool-calling loop"]
        loop["toolagent/loop.py<br/>chat until no tool call"]
        atools["toolagent/tools.py + cpp_toolkit.py<br/>Read, Edit, Bash… Build, Run, Check"]
    end

    lm["LM — llm/lm.py<br/>answer cache, step-through gate, llm.* events"]
    litellm[("LiteLLM → model provider")]
    registry["ToolRegistry — tools/<br/>allowed_tools, tool.* events"]
    harness["validation/harness.py<br/>build, run target, compare output"]
    project["CPPProject — project/<br/>cpplib, patches, CMake, exec"]
    tracer["Tracer — trace/<br/>run_NNNNNN.jsonl"]
    viewer["trace/viewer.html<br/>static report (html.py) · live viewer (web.py)"]

    caller --> agents
    rec & rlm & dsp & tool & evo & sky --> base
    rlm & dsp --> dbase
    rec --> runner --> planner & modules
    modules --> prompts
    dbase --> dspymod --> rtools
    dspymod --> engine --> lm
    tool --> loop --> atools
    planner & modules & loop --> lm
    lm --> litellm
    modules & rtools & atools --> registry
    base & runner --> harness
    registry & harness --> project
    base -. "events from every component" .-> tracer
    tracer --> viewer
```

One attempt, checked and repaired the same way by every agent:

```mermaid
flowchart LR
    task["Task + ValidationSpecs"] --> attempt["attempt<br/>(planner + modules, RLM, ReAct or tool loop)"]
    attempt --> check{"harness:<br/>build, run, compare"}
    check -- pass --> done["TaskResult"]
    check -- "fail, attempts left" --> repair["repair task 1.1, 1.2…<br/>latest failure + earlier summaries"]
    repair --> attempt
    check -- "fail, no attempts left" --> done
```

## Choosing how the agent reads your code

Understanding the codebase (symbol lookup, source extraction, dependencies) is pluggable via `CPPProject(code_intel=...)`. Compiling and patching always go through cpplib either way.

```python
# 1. As before — in-process parsing via cpplib (the default)
project = CPPProject(root_dir="/path/to/project")

# 2. Knowledge-graph index served by codebase-memory-mcp
project = CPPProject(root_dir="/path/to/project", code_intel="codebase-memory")

# ...or with a custom binary path / explicit graph project name
from cppagent.intel.codebase_memory import CodebaseMemoryIntelligence
project = CPPProject(
    root_dir="/path/to/project",
    code_intel=CodebaseMemoryIntelligence(
        "/path/to/project", command=["/opt/bin/codebase-memory-mcp"], project="my-graph-project"
    ),
)
```

The backend can also be chosen without touching code. Precedence: the `code_intel=` argument, then the `CPPAGENT_CODE_INTEL` env var, then a config file, then `cpplib`. The config file is `<project root>/cppagent.toml` or `cppagent.json` (or pass `CPPProject(config_path=...)`); unknown keys are rejected:

```toml
[code_intel]
backend = "codebase-memory"                 # or "cpplib" (default)
command = ["/opt/bin/codebase-memory-mcp"]  # optional; default: codebase-memory-mcp on PATH
project = "my-graph-project"                # optional; default: discovered from the server
timeout = 600                               # optional; seconds per MCP call
```

The same as JSON is in [docs/cppagent.json](docs/cppagent.json); the format follows the file extension.

The [codebase-memory-mcp](https://github.com/DeusData/codebase-memory-mcp) binary must be installed and on `PATH` (or passed via `command`). It is spawned lazily over MCP stdio on first use, the repo is indexed via `index_repository`, and it is re-indexed before the next query after any patch is committed. No extra Python dependency: `intel/mcp_client.py` is a small built-in stdio client.

Notes on the MCP backend: symbol names are the graph's (often unqualified) names; line ranges come from `search_graph` results, and where absent, `fix_code` falls back to its LLM failure analysis to pick symbols. The tiny-project tests run against a scripted fake server, not the real binary. `../cppagent-usecases/e2e_generate_and_fix.py --code-intel codebase-memory` is the way to exercise the real one.

## Layout

```
cppagent/
  task.py, plan.py, result.py, state.py    core data models
  agent.py                                  RecursiveCodeAgent facade
  rlm/                                      RLMCodeAgent: dspy.RLM agent, shared dspy agent loop, LM engine bridge, REPL tools
  dspyagent/                                DSPyCodeAgent: dspy.ReAct agent over the same tools
  toolagent/                                ToolAgent: tool-calling loop, tools, subagents, plan mode, compaction
  evolveagent/                              EvolveAgent: evolutionary search over a population of project versions
  skydiscoveragent/                         SkyDiscoverAgent: SkyDiscover synthesize / optimize over bundled sources
  runtime/                                  BaseAgent and the repair loop, the code status, the recursive engine (runner, planner, executor, synthesizer)
  llm/                                      LiteLLM wrapper, model registry, Module/Prediction
  modules/                                  generate_code / fix_code / optimize_code / context selection
  project/                                  CPPProject, the cpplib adapter, context collection, patching
  intel/                                    pluggable code-understanding backends (cpplib | codebase-memory-mcp)
  tools/                                    tool registry + allowed_tools enforcement
  prompts/                                  JSON prompt library + task-based selector
  validation/                               compile/compare/performance evaluation
  cache/, trace/                            caching and structured JSONL tracing
tests/unit/                                 unit tests, run with `uv run pytest tests/unit`
../cppagent-usecases/e2e_generate_and_fix.py             live end-to-end example (needs real LiteLLM credentials)
../cppagent-usecases/e2e_create_cmake_project.py         live example: LLM writes a whole CMake project (CMakeLists.txt + code)
usecase/run_task.py                         run any agent on your own project and task (JSON config and/or flags)
```

## Running the use cases

```bash
export ANTHROPIC_API_KEY=...   # or any provider LiteLLM supports
uv run python ../cppagent-usecases/e2e_generate_and_fix.py --model anthropic/claude-sonnet-4-5 [--agent recursive|rlm|dspy|tool|evolve|skydiscover|all]
```

Builds a tiny synthetic C++ project with a seeded bug, hands the agent a plain-English task, and prints the resulting execution tree. Verified working live against `deepseek/deepseek-chat` with the recursive agent. `--max-attempts` (default 2) sets the first try plus fix rounds.

```bash
uv run python ../cppagent-usecases/e2e_create_cmake_project.py --keep   # reads DEEPSEEK_API_KEY etc. from ./.env
```

Starts from an empty directory holding only `gold_output.txt`. The LLM writes the whole CMake project, including `CMakeLists.txt` (a `stats` static library plus a `stats_app` executable), `include/stats.h`, `src/stats.cpp` and `app/main.cpp`, as a single generate_code candidate. That candidate uses the `write_file` strategy plus `additional_files`, so all the files are applied and compile-checked together. The plan holds only that code step. The root task's validation then builds the project, runs `stats_app` and compares its output with the gold file automatically, and any mismatch becomes a `fix_code` repair. With `--keep`, the generated project remains on disk as an ordinary CMake project. Verified working live against `deepseek/deepseek-chat`. Add `--agent rlm` to run the same task with `RLMCodeAgent`, `--agent dspy` for `DSPyCodeAgent`, or `--agent tool` for `ToolAgent`.

```bash
uv run python usecase/run_task.py --config ../cppagent-usecases/fastlanes/task.json [--agent recursive|rlm|dspy|tool|evolve|skydiscover|all] [--output-dir DIR]
```

Three stages on one project, each checked by building `fl_query` and comparing its output exactly with a gold file. The data and the gold files come from an independent Python reference, not from the agent. Stage 1 creates a columnar scan engine with FastLanes-style storage (1024-value blocks, frame-of-reference plus bit-packing in the transposed layout) that answers `SUM(col) WHERE ...`. Stage 2 makes it faster with the output unchanged. Stage 3 adds a learned index (a piecewise-linear model over the sorted `id` column) and richer queries: `COUNT(*)`, `OR`, and predicates on `id`. A directory that already holds a run is continued: its files are kept and each stage is recorded as passed or failed in `.run_task.json`, and the run starts again at the first stage that did not pass; `setup_args.rows` in `fastlanes/task.json` sets the data size, so keep it the same. Only the output and the build are machine-checked. Whether the code really uses the FastLanes layout, block skipping or the learned index is asked for in the task text, not verified.

The e2e use cases accept `--agent all`: every agent runs in turn on its own copy of the project, and a table at the end compares outcome, attempts and tokens. Agents whose extras are missing (dspy, Deno) are skipped, and one agent crashing (for example on a provider error) does not stop the others. With `--web`, pick one agent in the form instead. Both build their agents through `usecase/common.py`.

## Running your own task

`usecase/run_task.py` runs any agent (or `all`) on your own task, each agent in its own folder `<output_dir>/<agent>/` (created if missing, changed in place), with a task you give in a JSON config, on the command line, or both (flags win):

```bash
uv run python usecase/run_task.py --config usecase/task.example.json
uv run python usecase/run_task.py --output-dir ~/work/myproj --task "Fix the crash in parse()" \
    --target my_app --expected expected.txt --agent tool
```

**Writing a task file: see [docs/task-markdown.md](docs/task-markdown.md)**, the manual for stage markdown (front matter, sections, placeholders, named cases, speed goals). `run_task.py --keys` lists every key and `run_task.py --config ... --check` prints exactly what each stage's agent will be told, without calling a model. Multi-stage runs, seeded folders and setup scripts (as in `fastlanes/task.json`) use the `stages`, `seed`, `setup` and `setup_args` keys. A stage may also set `optional`. An optional stage runs only with `--optional`, and if one fails, the agent's folder is put back as it was before the first optional stage (and its code status records that), so the run's result is that of the required stages. Paths in the file are relative to the file, and an unknown key is an error. Data, gold and query files shared by every agent can sit together in one directory, `data_dir` (or `--data-dir`), independent of the agents' folders. A relative path in `expected` or `args` is looked up in `data_dir`, then in `<output_dir>/`, and only then in the agent's own folder, so a file the agent writes can never replace a shared gold file. In `args` and `expected`, `{output_dir}`, `{agent_dir}` (`<output_dir>/<agent>/`) and `{data_dir}` are replaced by those absolute paths, so the program can be told where to write, e.g. `"--out={agent_dir}/result.csv"`. The build is always checked, and with `target` and `expected` the program's output is checked too. With `exit_code` (top level or per stage; `0` means it exits normally) the program is run and must finish with that code, with or without `expected`. A stage can run a program that is not a CMake target with `command` (e.g. `["python3", "setup.py"]`; nothing is built), and `workdir: "output_dir"` makes it work in `<output_dir>/` itself instead of `<output_dir>/<agent>/`, for example to write data files that the later stages read. The agent changes the output directory itself, and its trace stays in `<output_dir>/.cppagent/traces/`; use a copy or a git checkout to keep the original. [usecase/task.example.json](usecase/task.example.json) runs on the test fixture with its seeded bug.

## Notable cpplib findings

While building the `project/cpplib_adapter.py` layer, a few real cpplib behaviors were discovered empirically (documented in that module's docstring) and designed around rather than patched:

- `get_all_classes()`/`get_symbol()` misclassify a class with out-of-line member definitions (e.g. `Point::Point(...)` defined in a `.cpp` file) as a plain function, because the constructor's name collides with the class's own registration. `extract_class()`/`extract_function()` are unaffected and remain the reliable lookup path.
- `CodePiece.__str__()` is a label, not source code — `cpplib_adapter.code_piece_to_source()` reconstructs real text from `signature`/`body`.
- `validate()` returns only `(bool, str)` — there's no structured diagnostics anywhere in cpplib; `validation/compile.py` regex-parses GCC/Clang output itself.
- cpplib has no run/execute or diff/patch capability at all — `project/exec_runner.py` and `project/patch.py` are new capabilities, not reimplementations.

A one-line bug in cpplib itself (`cpp_parser.py` missing `from tree_sitter import Node`, which broke `import cpplib` entirely) was fixed upstream.
