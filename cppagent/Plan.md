# Plan: `forge` — an alternative recursive agent

Status: plan only, nothing implemented yet.

## 1. Goal

A second agent, `ForgeAgent` in `cppagent/forge/`, next to the existing `RecursiveCodeAgent`.
It follows Algorithm 1 (Recursive Language Model, see [Questions.md](Questions.md) section 2):
the LLM writes Python that runs in a REPL, and can call itself recursively from that code.
Four behaviours are added on top, each can be switched on or off in `config.json`:

1. **Scoped variables** — named values that are passed down into a recursive call (only the
   variables, or parts of variables, the call is given; nothing is shared) and back up
   through explicit exports.
2. **Pushed context** — code (the LLM's or the framework's) can push extra context into the
   *next* LLM call: the next turn of the same loop, a sub-call, or the parent.
3. **Triggers** — rules that react to outputs as soon as they appear, e.g. patch written →
   compile → LLM fix if it fails → run → compare → LLM fix if needed.
4. **Phases (state machine)** — the work moves through phases (plan → generate → verify →
   fix → optimize → review the plan → …), with transitions declared in `config.json` and
   decided by the framework (section 7). This is the agent's **state management**: in this
   plan, "state" always means the machine's state (current phase, plan, counters, history),
   never the variables of behaviour 1.

With all four off, the agent is plain Algorithm 1, which makes it easy to measure what each
behaviour adds.

The existing agent is not modified. As much existing code as possible is reused: `LM` (cache,
gate, usage, tracing), `ToolRegistry` and the default tools, `CPPProject`, `Patch`, the
validation harness, `ContextCollector`, the composer's budget logic, the tracer and the web
viewer.

## 2. Architecture

Two layers. The **machine** (section 7) decides which phase runs next; each LLM phase is one
**call** of the turn loop below. With the machine off, the root task is a single call.

```
ForgeAgent.run(task)                                     forge/agent.py
   └─► machine.run(task)                                 forge/machine.py
         phase = start
         while phase not in (done, failed):
           result = verify(step)             if phase == verify  (no LLM)
                  | forge_call(phase prompt, frame(phase vars + inbox), state)
           event  = event_of(result)         plan.ready / patch.applied / verify.failed / ...
           phase  = first matching transition(phase, event)  → do / push, trace phase.enter

forge_call(prompt, frame, state)                        forge/loop.py   ◄──────────────┐
         frame = Frame(selected vars, pushed-context inbox)                            │
         while turns < max_turns:                                                      │
           messages = render(frame)    ◄─ vars summary + inbox + short history         │
           reply = LM.complete(messages)           (reused: cache, gate, trace)        │
           code = fenced ```python block of reply                                      │
           stdout = REPL.exec(code, api)           forge/repl.py                       │
              api: read_file, grep, find_symbol, write_file, compile, run, compare,    │
                   vars.get/set/export, push(...), sub_call(...) ──────────────────────┘
           triggers.process(events)                forge/triggers.py
           frame.history += summary(code, stdout)  (bounded to the last k turns)
           if FINAL set: machine on  → return (the verify phase checks it)
                         machine off → verify (reused harness) → accept, or push failure, continue
         return FinalResult(value, exports)
```

**What the LLM writes each turn:** plain Python in one fenced ```` ```python ```` block, as in
Algorithm 1. Text outside the block is kept in the trace as the LLM's reasoning but not run.
A reply with no block counts as a turn with the stdout "no code block found". The `plan` and
`review` phases are the exception: they are single structured calls that return JSON
(`Plan`, `ReviewDecision`) through the existing structured-output parsing in `LM`.

**Sandbox (v1):** the REPL runs in-process with `exec`, restricted builtins (no `open`,
`__import__` limited to an allow-list such as `re`, `json`, `math`), a per-turn time limit,
and project access only through the API functions. This is **not a security boundary**: v1
is for trusted models only, and the docs and `config.json` say so. `"sandbox": "subprocess"`
is reserved for a later version (a worker process that calls the API over a pipe).

`ExecutionState` ([state.py](state.py)) is reused unchanged and stays run-wide (project,
tools, tracer, models, recursion depth, task ids); it is the `state` argument in the sketch
above, as in the existing code. The per-call `Frame` is passed next to it.
No subclassing, because `ExecutionState` uses `slots=True`.

### Algorithms (in the style of Algorithm 1)

Lines marked `▶` are new compared with Algorithm 1; `[b]` marks lines that exist only when
behaviour *b* is enabled (1 vars, 2 push, 3 triggers, 4 machine).

```
Algorithm 2: ForgeCall — one recursive call, around LLM M
Input:  prompt P, selected variables V, inbox I, inherited items D, phase φ
Output: response Y, exports E, items pushed up U

  state ← InitREPL(prompt=P, vars=V)                        ▶ [1] only the selected vars
  C ← D;  U ← ∅                                             ▶ [2] C: items for my children
  state ← AddFunction(state, sub_call_M)                    ▶ see sub_call below
  state ← AddFunction(state, tools, vars.*, push)           ▶ tools via ToolRegistry; [1] vars.*; [2] push
  hist  ← [Metadata(state)]
  for turn = 1 … max_turns do
      msg ← Render(P, Metadata(state.vars), Deliver(I), last_k(hist))   ▶ [1] summary, [2] inbox
      code ← LLM_M(msg)
      (state, stdout, events) ← REPL(state, code)           ▶ sub_calls made by this code run here
      I ← I ∪ state.pushed(to ∈ {next, all})                ▶ [2] my next turn
      C ← C ∪ state.pushed(to ∈ {children, all})            ▶ [2] children spawned from now on
      U ← U ∪ state.pushed(to = parent)                     ▶ [2] my caller's next turn
      for e in events do                                    ▶ [3] patch.applied, compile.failed, …
          (state, I) ← FireRules(e, φ, state, I)            ▶     tool | subcall | push | stop
      hist ← hist ∥ code ∥ Metadata(stdout)
      if state[Final] is set then
          if not [4] and verify_on_final then               ▶ no machine: check here
              r ← Verify()
              if not r.ok then
                  I ← I ∪ {r.diagnostics};  unset state[Final];  continue
          return (state[Final], state.exports, U)           ▶ [1] exports, [2] pushes go up
  return (fail, ∅, U ∪ {failure summary})                   ▶ [2] the caller learns why

sub_call(P', sel, ctx):                                     ▶ also used by trigger subcall actions
  (Y', E', U') ← ForgeCall(P', Select(state.vars, sel),     ▶ [1] only the selected vars
                           ctx ∪ C,                         ▶ [2] explicit ctx + items for children
                           {i with ttl−1 : i ∈ C, i.ttl > 1}, –)   ▶ [2] passed further down while ttl lasts
  state.vars ← state.vars ∪ E'                              ▶ [1] under <child_id>/k or `into`
  I ← I ∪ U'                                                ▶ [2] child's pushes reach my next turn
  return Y'
```

Pushed context moves through recursion in three ways:

| Direction | How | Lifetime |
|---|---|---|
| Down, to one child | `sub_call(..., context=[...])` → `ctx` | That child only |
| Down, to all later children | `push(x, to="children", ttl=n)` → `C` | Every child spawned after the push, and `n` levels deep (`ttl=1`: direct children only) |
| Up, to the caller | `push(x, to="parent")` → `U`; a failed call adds its failure summary | The caller's next turn |

Variables (behaviour 1) never move this way; they move only through `Select` (down) and
exports (up).

```
Algorithm 3: ForgeMachine — phases (state management), [4]
Input:  task T
Output: response Y

  ms ← {phase: start, plan: ∅, step: 0, counters: 0, history: [], lessons: ∅, best: ∅, inbox: {}, vars: {}, pending: ∅}
  while ms.phase ∉ {done, failed} do
      if limits exceeded(ms) then return OnLimit(ms)        ▶ best_or_failed
      if ms.phase = verify then                             ▶ no LLM
          r ← Verify(checks(ms.plan[ms.step]));  ms.vars[last/verify] ← r
          if r.ok and r.full then ms.best ← Snapshot()
          event ← r.ok ? verify.ok : verify.failed
      else if ms.phase ∈ {plan, review} then                ▶ one structured LLM call
          (out, event) ← LLM_M(Render(phase, Select(ms, vars(phase)), ms.inbox[phase]))
      else                                                  ▶ generate | fix | optimize
          (Y, E, U, event) ← ForgeCall(prompt(phase), Select(ms, vars(phase)), ms.inbox[phase], ∅, phase)
          ms.vars ← ms.vars ∪ E                              ▶ [1] exports feed later phases
          ms.pending ← U                                    ▶ [2] a phase's pushes up go to the next phase
      t ← first transition with t.from = ms.phase, t.on = event, t.if holds
      ms ← Do(t.do, ms)                                     ▶ next_step, save/restore snapshot, …
      ms.inbox[t.to] ← Select(ms, t.push) ∪ ms.pending;  ms.pending ← ∅   ▶ [2] handoff to the next phase
      ms.history ← ms.history ∥ (ms.phase → t.to, event)
      ms.phase ← t.to
  return ms.phase = done ? Result(ms) : fail
```

With the machine off, `ForgeAgent.run(T)` is just `ForgeCall(T, ∅, ∅, ∅, –)`; with all four
behaviours off, Algorithm 2 reduces to Algorithm 1.

## 3. Configuration: `forge/config.json`

Loaded into a Pydantic `ForgeConfig`. `forge/config.json` holds the defaults;
`ForgeAgent(config="path/to/config.json")` overrides them.

```json
{
  "loop":     { "max_turns": 12, "max_depth": 4, "history_turns": 3, "stdout_chars": 2000 },
  "vars":     { "enabled": true, "summary_preview_chars": 120 },
  "push":     { "enabled": true, "default_ttl": 1, "max_items": 20, "max_chars": 4000 },
  "triggers": { "enabled": true, "max_chain": 10, "rules": [] },
  "machine":  { "enabled": true, "start": "plan", "phases": {}, "transitions": [], "limits": {} },
  "verify_on_final": true,
  "sandbox": "inprocess",
  "repl":     { "turn_timeout_s": 30, "allowed_imports": ["re", "json", "math", "itertools", "collections"] }
}
```

`"sandbox"` accepts only `"inprocess"` in v1 (trusted models only, see section 2).

| Turned off | Effect |
|---|---|
| `vars` | No `vars.*` functions and no vars summary. A sub-call gets only its prompt string (plain Algorithm 1). |
| `push` | No `push()`. Framework feedback (errors) appears only as stdout in the history. |
| `triggers` | Nothing fires automatically; only the `FINAL` check runs (if `verify_on_final`). |
| `machine` | No phases: one free loop per call, as in sections 4–6 alone. |

A disabled behaviour's functions are **left out** of the REPL namespace and of the API
documentation in the system prompt (not stubbed), so the LLM never tries to use them.

## 4. Behaviour 1: scoped variables

Variables are the data a call works on (file contents, diagnostics, results). They are
**not shared**: every call has its own, receives only what its caller selects, and returns
only what it exports. (The agent's *state* — which phase it is in — is the state machine,
section 7.)

### Data model (`forge/frame.py`)

One `Frame` per call:
- `local: dict` — this call's values.
- `exports: dict` — values returned to the parent.
- `inbox: list[ContextItem]` — pushed context waiting for delivery (section 5).
- `meta` — depth, task id (from the existing `next_child_id`), turn count, budget left.

Values must be JSON-serializable, so frames can be traced and cached.

### A sub-call gets only the variables it needs

A child **starts empty**. There is no inherited view of the parent's variables. A sub-call lists
exactly which variables, or parts of them, it receives:

```python
sub_call("fix the median bug",
         vars=["diagnostics",                         # whole value
               "files/src/stats.cpp[40:75]",          # lines 40-75 of a text value
               "run_log[-30:]",                       # last 30 lines / items
               "symbols/stats::*",                    # glob over keys
               {"key": "gold", "as": "expected"}])    # rename for the child
```

- Ranges depend on the value's type: a string is sliced by lines, a list by items, a dict by
  keys (`cfg[{"a","b"}]` or a glob).
- The selection is **copied** into the child's frame. The parent's variables are never
  visible to the child and never changed by it.
- Paths are variable names, not files on disk. `read_file(path)` stores the file under
  `files/<path>`, so `files/src/stats.cpp[40:75]` works once the file has been read.
- One parser, `forge/select.py`: `select(vars, specs) -> dict`. Triggers and phases use the
  same syntax.

### Operations

| Operation | Meaning |
|---|---|
| `vars.get(k)` | Read from `local` |
| `vars.set(k, v)` | Write to `local` |
| `vars.export(k, v)` | Write to `exports`; merged into the parent on return |
| `sub_call(prompt, vars=[...], into=None)` | Run a child call with only the selected vars. Exports are merged into the parent under `<child_id>/k`, or under `into` if given. Returns the child's `FINAL` value. |

### What the LLM sees

The LLM never sees raw values. `forge/render.py` shows a compact **vars summary**: name, type,
size and a short preview of each value (Algorithm 1's `Metadata(state)`). To read a full
value, the LLM calls `print(vars.get(k))`, and stdout is truncated to `stdout_chars`. Large
values such as whole files or long logs stay in the REPL and never enter the prompt whole.

## 5. Behaviour 2: pushed context

`ContextItem{text, source, target, ttl, priority}` is placed in a frame's inbox.

```python
push("CMakeLists uses target stats_app; keep it", to="next")      # my own next turn
push(vars.get("files/CMakeLists.txt"), to="children", ttl=2)     # children spawned after this, 2 levels deep
sub_call("fix src/stats.cpp", context=["..."])                    # straight into one child
```

| `to=` | Delivered to |
|---|---|
| `"next"` | This frame's next LLM turn, then removed |
| `"children"` | Each child spawned **after** the push; `ttl` = how many levels down it passes |
| `"parent"` | The parent's next turn, after this child returns (the upward counterpart to `export`) |
| `"all"` | `"next"` + `"children"` |

**The framework pushes too**, with the same mechanism:
- When `FINAL` fails verification, the build / run / compare diagnostics are pushed to
  `"next"`. This replaces the existing agent's repair task.
- When a child fails, its failure summary is pushed to the parent (`"parent"`).
- Trigger results (section 6) are pushed to `"next"`.

**Rendering:** the inbox becomes a prioritized section of the messages, using the composer's
budget logic ([composer.py](prompts/composer.py) `_allocate_budget`, made public as
`allocate_budget`). Pushed items rank below the task and diagnostics and above the history.
Each delivery emits a `context.consume` trace event and decrements `ttl`.

**Difference from history:** history is the automatic log of code and stdout, bounded to the
last `history_turns` turns. Pushed context is deliberate and addressed, and can reach a call
that shares no history with its sender. Variables plus pushed context keep the history short,
which fixes Algorithm 1's ever-growing `hist`.

## 6. Behaviour 3: triggers

### Events

REPL functions and the loop emit events. Each event's result is stored as a variable (e.g. under
`last/compile`) so it can be selected with `vars`:

| Event | Emitted by |
|---|---|
| `patch.applied` | `write_file` / `apply_patch` |
| `compile.ok` / `compile.failed` | `compile()` |
| `run.done` / `run.failed` | `run()` |
| `compare.ok` / `compare.failed` | `compare()` |
| `subcall.done` / `subcall.failed` | `sub_call` |
| `final.requested`, `turn.end` | the loop |

### Rules

`on` an event, optional `if` condition, `do` an action. The patch → compile → fix → run →
validate → fix chain:

```json
"rules": [
  { "on": "patch.applied",   "do": { "tool": "compile" } },
  { "on": "compile.failed",  "do": { "subcall": "fix",
                                     "prompt": "Fix the build errors.",
                                     "vars": ["last/compile.errors", "files/{touched}"] },
    "max_fires": 3 },
  { "on": "compile.ok",      "do": { "tool": "run" } },
  { "on": "run.done",        "do": { "tool": "compare" } },
  { "on": "compare.failed",  "do": { "subcall": "fix",
                                     "prompt": "Output differs from expected.",
                                     "vars": ["last/compare.diff", "files/{touched}"] },
    "max_fires": 3 },
  { "on": "compare.failed",  "if": "fires >= 3", "do": { "push": "last/compare.diff", "to": "next" } }
]
```

Actions:
- `tool` — calls a tool through `ToolRegistry`, so permission checks and tracing apply. The
  existing `compile`, `run` and `compare_output` tools are reused; no validation code is
  copied.
- `subcall` — an LLM sub-call that receives only the listed `vars`. `{touched}` expands to
  the files the patch changed. By default (`"mode": "single"`) it is **one** code-writing LLM
  call that returns a patch, like today's `fix_code` (reusing `CodeGenerator` and
  `apply_candidates_and_select` from [generate_code.py](modules/generate_code.py)): cheap, and
  it cannot start triggers of its own, so chains cannot run away. `"mode": "loop"` on the
  rule makes it a full sub-call with its own REPL turns (its patches still fire rules, within
  `max_fires` and `max_chain`).
- `push` — pushes context (needs `push.enabled`).
- `stop` / `accept` — ends the call.

A `fix` sub-call writes a patch, which fires `patch.applied` again, so the chain loops:
patch → compile → fix → patch → … → compare. This is the existing agent's fix loop, written
as rules instead of hard-coded in the runner.

Limits: `max_fires` per rule, `max_chain` per turn, and the recursion depth. Every firing is
traced as `trigger.fired {rule, event, action}`.

Rules fire after each REPL step, before the next LLM turn. Their results reach the LLM as
pushed context, or as a history line if push is off.

Engine: `forge/triggers.py`, about 150 lines — an event bus, rule matching and a small
evaluator for `if` (comparisons over `fires`, `event.*`, variables and machine state only;
no `eval`).

Rules may also carry `"in": ["generate", "fix"]` to fire only in those phases (section 7).

**Rule scope (v1):** rules are global, from `config.json` only. A `sub_call` cannot add or
override rules. Per-call rules can be added later as `sub_call(..., triggers=[...])` if needed.

## 7. Behaviour 4: phases (state machine)

### Why

Real work is not one loop. It has phases with different goals, prompts, models and tools:
first decide the plan, then write code for each step, check it, fix it, and only when it is
correct make it faster. Sometimes the right move is to stop fixing and **go back and revise
the plan**. The existing agent has an implicit, hard-coded version of this (plan → execute →
validate → repair in [runner.py](runtime/runner.py)), with no optimize-after-correct and no
way to revisit the plan. Here the machine is explicit and declared in `config.json`.

### Phases

| Phase | LLM | Goal | Output / event |
|---|---|---|---|
| `plan` | single call (planner) | Split the task into ordered steps | `plan.ready` |
| `generate` | loop (coder) | Write the code for the current step | `patch.applied` |
| `verify` | **none** | Build, run, compare, measure (existing harness/tools) | `verify.ok` / `verify.failed` |
| `fix` | loop (repair) | Repair the latest verify failure | `patch.applied` |
| `optimize` | loop (optimizer) | Speed up code that already passes | `patch.applied` / `phase.stalled` |
| `review` | single call (planner) | Revisit the plan in light of what happened | `decision.continue` / `.replan` / `.accept` / `.give_up` |
| `done` / `failed` | — | Final states | — |

### Transitions

```
  PLAN ──► GENERATE ──► VERIFY ──────────────────────────► DONE
   ▲          ▲          │  │  │
   │          └─ next ───┘  │  └── correct, perf target missed ──► OPTIMIZE ──► VERIFY
   │             step       ▼                                         │
   │                       FIX ──► VERIFY                             │ stalled
   │                        │ fixes used up / same failure twice      │
   └── replan ── REVIEW ◄───┴─────────────────────────────────────────┘
                   ├──► GENERATE (continue with the current plan)
                   ├──► DONE     (accept the best result so far)
                   └──► FAILED   (give up)
```

Declared in `config.json`. **The first matching transition wins**, so order matters:

```json
"machine": {
  "enabled": true,
  "start": "plan",
  "phases": {
    "plan":     { "llm": "single", "role": "planner",   "prompt": "forge.plan",
                  "vars": ["task", "lessons"],                        "output": "plan" },
    "generate": { "llm": "loop",   "role": "coder",     "prompt": "forge.generate",
                  "vars": ["plan.current", "files/{step.files}"],      "max_turns": 6 },
    "verify":   { "llm": "none",   "run": ["compile", "run", "compare", "performance"] },
    "fix":      { "llm": "loop",   "role": "repair",    "prompt": "forge.fix",
                  "vars": ["last/verify", "files/{touched}"],          "max_turns": 4 },
    "optimize": { "llm": "loop",   "role": "optimizer", "prompt": "forge.optimize",
                  "vars": ["last/perf", "files/{touched}"],            "snapshot": true },
    "review":   { "llm": "single", "role": "planner",   "prompt": "forge.review",
                  "vars": ["plan", "phase_history", "failures"],       "output": "decision" }
  },
  "transitions": [
    { "from": "plan",     "on": "plan.ready",        "to": "generate" },
    { "from": "generate", "on": "patch.applied",     "to": "verify" },
    { "from": "generate", "on": "goto.review",       "to": "review" },

    { "from": "verify",   "on": "verify.failed", "if": "prev == 'optimize'",
                                                     "to": "optimize", "do": "restore_snapshot" },
    { "from": "verify",   "on": "verify.failed", "if": "fixes(step) < 3 and not repeated_failure",
                                                     "to": "fix", "push": "last/verify" },
    { "from": "verify",   "on": "verify.failed",     "to": "review" },

    { "from": "verify",   "on": "verify.ok",     "if": "steps_left > 0",
                                                     "to": "generate", "do": "next_step" },
    { "from": "verify",   "on": "verify.ok",     "if": "perf_target and not perf_met and optimize_rounds < 3",
                                                     "to": "optimize", "do": "save_snapshot" },
    { "from": "verify",   "on": "verify.ok",         "to": "done" },

    { "from": "fix",      "on": "patch.applied",     "to": "verify" },
    { "from": "fix",      "on": "goto.review",       "to": "review" },
    { "from": "optimize", "on": "patch.applied",     "to": "verify" },
    { "from": "optimize", "on": "phase.stalled",     "to": "review" },

    { "from": "review",   "on": "decision.replan",   "to": "plan",     "push": "lessons" },
    { "from": "review",   "on": "decision.continue", "to": "generate" },
    { "from": "review",   "on": "decision.accept",   "to": "done",     "do": "restore_best" },
    { "from": "review",   "on": "decision.give_up",  "to": "failed" }
  ],
  "limits": { "max_transitions": 40, "max_replans": 2, "on_limit": "best_or_failed" }
}
```

### Who decides a transition

- **The framework always decides.** A transition happens only when an event matches a row
  of the table. `verify` has no LLM at all, so "is it correct?" is never the LLM's call.
- **The LLM can request** a transition from inside its REPL code with
  `goto("review", reason="CMake target name in the plan is wrong")`. This emits the event
  `goto.review`; it only has an effect if the table has a matching row for the current
  phase (above: from `generate` and `fix`). The reason is pushed to the next phase.
- **Limits** (`max_transitions`, `max_replans`, per-step fix counts, optimize rounds) end the
  machine according to `on_limit`. The default, `"best_or_failed"`, restores `best` (the
  files at the last full `verify.ok`) and ends in `done`, marked `limit_reached`, if such a
  result exists; otherwise it ends in `failed`. `"failed"` always ends in `failed`.

### Verification per step

`verify` runs after **every plan step**, not once at the end, so errors are caught next to
the step that caused them. Each step in the plan (a `SubtaskSpec`) may carry its own list of
checks, because an early step often cannot run yet (e.g. a library with no `main`):

```json
{ "local_key": "lib", "type": "generate_code", "description": "stats library",
  "verify": ["compile"] }
```

- A step's `verify` is a subset of the phase's `run` list; without it, the full list runs.
- The **last** step always runs the task's full validation (compile, run, compare, and
  performance if a target is set), so the end result is always fully checked.
- `best` is updated only after a full validation passes, never after a compile-only check.

This needs one new optional field, `verify: list[str] | None`, on `SubtaskSpec` in
[plan.py](plan.py). It defaults to `None`, so the existing agent is unaffected.

### Machine state

Owned by the machine (`forge/machine.py`), not by any call's variables. A phase's call sees
parts of it only when the phase's `vars` list selects them (e.g. `plan.current`), as a copy.

| Key | Contents |
|---|---|
| `phase`, `prev` | Current and previous phase |
| `plan` | The steps, reusing the existing `Plan` / `SubtaskSpec` models ([plan.py](plan.py)), each with a status: pending / done / failed |
| `step` | Index of the current step; `plan.current` selects it |
| `counters` | Fixes per step, optimize rounds, replans, transitions |
| `phase_history` | One line per transition: `from → to, event, reason` |
| `failures` | One-line summaries of each failed verify (reusing `failure_summary` from [planner.py](runtime/planner.py)); `repeated_failure` is true when the latest equals the previous one |
| `lessons` | What `review` learned, pushed into the next `plan` |
| `best` | Snapshot of the files at the last `verify.ok` (for `accept` and `restore_best`) |
| `snapshot` | Snapshot taken before `optimize`, restored if optimizing broke correctness |

Snapshots reuse the snapshot/restore pattern already in
[generate_code.py](modules/generate_code.py) (`_snapshot` / `_restore`), made public.

### What happens on a transition

A transition is where behaviours 1 and 2 are applied:

1. `phase.exit` / `phase.enter` trace events are emitted (`from`, `to`, event, reason).
2. The row's `do` action runs (`next_step`, `save_snapshot`, `restore_snapshot`,
   `restore_best`).
3. The row's `push` items are placed in the new phase's inbox.
4. The new phase starts a **fresh call** that receives only its phase's `vars` (section 4)
   and its inbox. Nothing else of the previous phase's conversation is carried over.

So each phase has a small, focused prompt, and everything that moves between phases is
visible in `config.json` and in the trace.

### Revisiting the plan (`review`)

`review` is entered when fixing stops making progress (fix budget used up, or the same
failure twice), when optimizing stalls, or when the LLM requests it. It sees the plan with
step statuses, `phase_history` and `failures`, and returns a structured
`ReviewDecision{action, plan_changes, lessons}`:
- `continue` — keep the plan, maybe with edited remaining steps, and go back to `generate`.
- `replan` — go to `plan` with `lessons` pushed in. Steps already `done` are kept unless the
  decision marks them invalid.
- `accept` — stop with the best verified result so far.
- `give_up` — stop as failed.

### Phases and recursion

The machine runs at the task level (the root call). Inside a phase, the LLM can still use
`sub_call` for a part of the work. A sub-call runs **without** a machine by default (a plain
loop), or with a named smaller machine: `sub_call(..., machine="fix_only")`, where
`"machines": {"main": {...}, "fix_only": {...}}` in the config.

### Phases and triggers

The machine is built on the trigger engine (section 6): a transition is a rule with a `from`
filter and a `to` action. When the machine is on, the `verify` phase replaces the
compile → run → compare trigger chain; triggers stay useful for reactions **inside** a phase
(e.g. a quick compile after every patch during `generate`, fed back to the LLM), using the
`in` filter.

## 8. Verification on `FINAL`

When the LLM calls `FINAL(value)` and `verify_on_final` is on, the loop runs
`validate_task_result(task, result, state)` from the existing harness
([validation/harness.py](validation/harness.py)): build → run → compare.
- Pass: return the result.
- Fail: push the diagnostics to `"next"` and keep looping until `max_turns` or the budget
  runs out.

The LLM cannot declare success without the checks passing. When the machine is on, the
`verify` phase does this job and `FINAL` inside a phase just ends that phase's call.

## 9. Package layout

```
cppagent/forge/
  agent.py      ForgeAgent (same constructor as RecursiveCodeAgent + config)
  config.py     ForgeConfig (Pydantic) + loader
  config.json   defaults
  frame.py      Frame, local/exports, inbox, ContextItem
  select.py     vars selection + ranges parser
  triggers.py   event bus, rules, actions
  machine.py    phases, transition table, machine state, snapshots, ReviewDecision
  loop.py       the turn loop (render → LM → REPL → triggers → FINAL check)
  repl.py       namespace, stdout capture/truncation, timeout, FINAL
  api.py        REPL functions → ToolRegistry wrappers; vars/push/sub_call only if enabled
  render.py     prompt assembly (uses the composer's budget logic)
  events.py     forge.turn, forge.exec, vars.*, context.*, trigger.fired, phase.enter/exit
  prompts.json  system prompt + per-behaviour API docs (included only when enabled)
```

## 10. Reuse and changes to shared code

| Reused unchanged | Small change to shared code |
|---|---|
| `LM`, `ModelRegistry`, `InteractiveGate`, `DiskCache` | `composer._allocate_budget` → public `allocate_budget` |
| `Plan`, `SubtaskSpec`, `dependency_order`, `validate_plan`, `failure_summary` (for the `plan` and `review` phases) | `generate_code._snapshot` / `_restore` → public (for `optimize` and `best` snapshots) |
| `CodeGenerator`, `apply_candidates_and_select` (for `"mode": "single"` fix sub-calls) | [plan.py](plan.py): optional `SubtaskSpec.verify: list[str] \| None = None` (per-step checks) |
| `ToolRegistry`, [tools/runtime.py](tools/runtime.py), `policy` | [trace/events.py](trace/events.py): register the new event types |
| `CPPProject`, `Patch`, `apply_candidates_and_select` | [trace/html.py](trace/html.py), [trace/web.py](trace/web.py): render the new events (later; unknown events should still show generically) |
| Validation harness, `ContextCollector` (exposed as `collect_context(symbols)`) | [\_\_init\_\_.py](__init__.py): export `ForgeAgent` |
| `JsonlTracer`, `UsageTally`, `PromptRegistry` | |

## 11. Steps

1. `ForgeConfig` + `config.json`; tests for defaults, overrides and on/off switches.
2. `select.py` (variable selection and ranges), with thorough unit tests.
3. Frame, variables, export and inbox; tests for isolation, export merge and TTL delivery.
4. REPL + API, with functions included or left out according to the config.
5. Trigger engine, tested without an LLM: scripted events → expected actions; limits stop
   chains.
6. Loop + render, using the fake LM from [tests/fakes.py](../tests/fakes.py); one test per
   on/off combination (all off = plain Algorithm 1).
7. Machine, tested without an LLM: scripted events → expected phase sequence, including
   fix → review → replan, optimize → verify.failed → restore, per-step `verify` lists, and
   every limit ending the run (`best_or_failed` with and without a `best`).
8. `ForgeAgent` + `../cppagent-usecases/e2e_forge_cmake_project.py`, to compare tokens and success with
   `RecursiveCodeAgent` on the same CMake task.
9. Trace viewer support for the new events, including a phase timeline.

## 12. Decisions

All six earlier open decisions are settled as follows (each is described where it applies):

| # | Decision | Chosen | Where |
|---|---|---|---|
| 1 | Sandbox | In-process `exec` with restricted builtins, **trusted models only**; subprocess worker later | Section 2, `"sandbox"` in section 3 |
| 2 | What the LLM writes each turn | Plain Python in a fenced block; `plan` / `review` return JSON | Section 2 |
| 3 | Trigger `fix` sub-calls | `"mode": "single"` (one code-writing call) by default; `"mode": "loop"` opt-in | Section 6, Actions |
| 4 | Rule scope | Global rules from `config.json` only in v1 | Section 6 |
| 5 | When to verify | After every plan step; a step may limit its checks with `verify`; the last step always runs full validation | Section 7, Verification per step |
| 6 | When a limit ends the machine | `on_limit: "best_or_failed"`: `done` with `best` if it exists, otherwise `failed` | Section 7, Who decides a transition |
