# SkyDiscover and cppagent: how each works, how they compare

SkyDiscover (UC Berkeley, `../skydiscover`, upstream `skydiscover-ai/skydiscover`) has two
independent halves. cppagent uses both, through `SkyDiscoverAgent` (`cppagent/skydiscoveragent/`).

## SkyDiscover-Optimize: evolutionary search against a score

A library (`skydiscover/optimize/`). One loop, `search/default_discovery_controller.py`:

    sample -> prompt -> generate -> evaluate -> add

1. **Sample** (`search/<algo>/database.py`): a *program database* picks a parent and a few context
   programs. The algorithms differ only here (and in the controller for the adaptive ones):
   `topk`, `best_of_n`, `beam_search`, `openevolve` (MAP-Elites islands), `gepa`, and the two
   SkyDiscover algorithms:
   - **AdaEvolve**: islands scheduled by a UCB bandit; each island's explore/exploit intensity is
     set from its recent improvement signal (like Adam for gradient-free search); when the whole
     search stagnates the LLM writes "paradigm breakthroughs", new high-level directions that are
     injected into prompts.
   - **EvoX**: the search strategy itself evolves; on stagnation the LLM writes a new
     `ProgramDatabase` class (Python), which is validated and hot-swapped.
2. **Prompt** (`context_builder/`): the task text (system message), the parent's code and score,
   context programs, earlier failures, and **human feedback** (`context_builder/human_feedback.py`:
   a markdown file, edited by hand or from the dashboard, read every iteration and appended to or
   replacing the system message).
3. **Generate** (`llm/`): one LLM call returns a whole program or a diff. Any OpenAI-compatible
   model; `agentic_generator.py` can also give the model tools.
4. **Evaluate**: the user's `evaluator.py` returns `combined_score` plus metadata (logs,
   feedback, artifacts). Higher is better; that is all the search knows.
5. **Add**: the scored program goes into the database; checkpoints and a live dashboard
   (`extras/monitor/`).

It runs many iterations (typically 50-100+), often in parallel; most candidates are discarded.

## SkyDiscover-Synthesize (SkySynth): a team of coding agents builds a system

Not a Python loop but a **skill** (`synthesize/workflow/SKILL.md`, role agents in
`workflow/agents/`) run *by* a coding agent (Claude Code, Codex, Cursor, pi): `/skysynth build me ...`.
Roles: Spec Builder (prompt -> requirements, workload, optional formal spec), then a loop of
Planner -> Coding Agent -> Evaluator -> Critic, plus an **Auditor** that looks for *reward hacks*
(changes that raise the score while breaking what was meant) and turns each into a new test. Tests
and decisions persist in `~/.skydiscover/<domain>/` for the next run. The Python in
`synthesize/spec/` is bookkeeping (checkpoints, findings, kept tests); it makes no LLM call.

## cppagent

Six agents behind one interface (`agent.run(Task) -> TaskResult`) and one contract: the task file
(`taskspec.py`) whose keys become checks the harness runs itself (`validation/harness.py`):
build, exact output per case, required stderr lines, a speedup measured against the run's own
baseline. Every attempt is recorded in the program store; a failed run is put back.

| | recursive | rlm / dspy | tool | evolve | skydiscover |
|---|---|---|---|---|---|
| what proposes code | plan -> leaf handlers (generate/fix/optimize_code) | a dspy RLM (Python REPL) / ReAct over project tools | a native tool-calling loop (Read/Edit/Bash/Build/Run) | one LLM call per candidate, whole files | SkyDiscover's own search (Optimize) or a coding agent (Synthesize) |
| candidates per attempt | best-of-N patches | 1 | 1 (many edits) | a population, many iterations | many (SkyDiscover iterations) |
| feedback | failure analysis, debug probe, measurements, profile | tool results | tool results, build/run output | check results + measured time | `combined_score` from cppagent's checks |

`SkyDiscoverAgent` bundles the project's source files into one program (`==== FILE: ... ====`),
gives SkyDiscover the task text as its system prompt and an `evaluate()` that unbundles a
candidate and scores it with `EvolveAgent._evaluate` (score < 1 while checks fail, 1 when
correct, + baseline_ms/runtime_ms for speed). Every LLM call goes through cppagent's `LM`.

## Compared

| | SkyDiscover-Optimize | SkySynth | cppagent |
|---|---|---|---|
| unit of work | one program (or a bundle), scored | a whole system, from a prompt | a C++ CMake project, stage by stage |
| correctness | whatever the evaluator scores | tests that grow (Auditor) or proofs | fixed checks from the task file: exact output per case, required stderr lines |
| speed | part of the score | part of the Evaluator | its own measurement: warm-up + fastest of N, noise margin, stderr metric, baseline per stage |
| search | population, adaptive (AdaEvolve/EvoX) | plan-implement-critique rounds | per agent: repair loop (all), population (evolve), SkyDiscover's (skydiscover) |
| reward hacking | not addressed (the evaluator is trusted) | the Auditor turns each hack into a test | only what the checks see: required stderr lines (`stderr` key) catch dropped work; storage format was not checked, and evolve dropped FastLanes for 31x/118x |
| human in the loop | a feedback file read every iteration | answers to the Spec Builder's questions | step-through gate on every LLM call (web viewer) and, new, **steering sessions** (below) |
| memory across runs | checkpoints | `~/.skydiscover/<domain>/` | program store (every attempt, summaries in the next prompt), stage baselines |
| cost (FastLanes stage 4) | - | Claude Code subscription | $0.05 (evolve) to $3.59 (tool); SkyDiscover $0.65 with no passing candidate |

What the FastLanes trials show (`../cppagent-fastlanes-results`): a small number of guided,
well-measured attempts (evolve, tool, rlm: 3-8 attempts) beat SkyDiscover-Optimize's 19
candidates that never passed the exact-output checks; but evolutionary search is also the one most
likely to find the reward hack (evolve dropped the encoding twice), which is exactly what SkySynth's
Auditor exists for.

## Taken from SkyDiscover

- **Human direction** (its feedback file) -> cppagent's steering session (`cppagent/steer.py`,
  `usecase/steer.py`): instead of text appended to every iteration, each direction is one idea
  that an agent implements, the session measures and keeps or reverts, with the history of ideas
  in every next prompt. See [steer.md](steer.md).
- Possible next steps: an Auditor-like pass after a speed stage (does the program still do what
  the task requires: storage format, index in use?), turned into a `stderr` check; AdaEvolve's
  stagnation-triggered "paradigm" prompts for EvolveAgent.
