
# Questions and answers

## 1. Give a diagram structure for the code base

```
../cppagent-usecases/e2e_*.py ──► RecursiveCodeAgent.run(task)            agent.py
                           │  builds ExecutionState (state.py): project, models, prompts,
                           │  tools, cache, tracer, handlers
                           ▼
            ┌──────── run_task(task, state) ◄──────────────────┐   runtime/runner.py
            │  1. task cache lookup (cache/keys.py)            │
            │  2. has handler? (generate/fix/optimize_code)    │
            │     ├─ yes ──► modules/*_code.py handler         │
            │     └─ no ───► Planner (runtime/planner.py)      │
            │                 LLM → Plan{is_leaf, subtasks}    │
            │         leaf ──► executor.py → 1 tool call       │
            │         else ──► for each subtask: run_task() ───┤ RECURSION #1
            │                  then synthesizer.py (LLM summary)
            │  3. validate (validation/harness.py:             │
            │     compile.py → exec_runner → compare.py)       │
            │  4. failed? repair_loop (agent_base.py):         │
            │     make fix_code task ──► run_task() ───────────┘ RECURSION #2
            │  5. cache store, trace
            ▼
  Code handler (modules/generate_code.py, fix_code.py, optimize_code.py)
     ContextCollector (project/context.py) ─► bounded snippets via cpplib_adapter
     PromptSelector + composer (prompts/) ─► messages
     LM.complete (llm/lm.py) ─► gate.py ─► LLM cache ─► litellm
     n candidates ─► Patch (project/patch.py) ─► apply ─► quick compile ─► keep first that passes

  Cross-cutting: trace/ (events → jsonl → html/web viewer), tools/ (registry + policy)
```

### Q1.1 Do recursion 1 and 2 start a new conversation?

**Yes. Every LLM call starts a new conversation.** No chat history is carried from the parent
to a child, from one sibling to another, or from a failed attempt to its repair. Each call is
built from scratch as `[system, user]` by `compose()` ([composer.py](prompts/composer.py)).
Information passes between calls only as text that Python puts into the new prompt:

| What the new call sees | Recursion #1 (child subtask) | Recursion #2 (repair) |
|---|---|---|
| Task text | The `description` the planner wrote for the subtask | Original task description (clipped to 1,500 chars) ([planner.py:317-326](runtime/planner.py#L317-L326)) |
| Earlier results | Siblings with the same `parent_id`, each summarized to 500 chars (`previous_results`) | The same, plus a one-line summary of each earlier failed attempt (last 6) |
| Errors | — | The latest failure's diagnostics (clipped to 4,000 chars) |
| Code | Bounded symbol snippets from `ContextCollector` | The same, focused on the symbols named in the errors |
| **Not** seen | The parent's plan, its `rationale`, the parent's prompt | The previous attempt's prompt, **its generated code**, and the model's reasoning |

There are only two places where a call continues an existing conversation:
- **Schema repair** ([lm.py:166-216](llm/lm.py#L166-L216)). When the JSON does not parse,
  the bad reply is appended as an `assistant` message and the model is asked again.
- **Planner retry** ([runner.py:178-199](runtime/runner.py#L178-L199)). The list of problems
  with the plan is appended, but the rejected plan itself is not.

Practical consequence: a repair call does not see the code that failed. It sees only the
error text and whatever symbol snippets the collector finds, so it cannot see, for example,
a generated `CMakeLists.txt` (see section 5).


## 2. Is the recursion right? i.e., does it follow Algorithm 1? Does the LLM generate code?

![algorithm 1 ](RecursiveAlg.png)

**No.** cppagent does **recursive task decomposition**: the planner splits a task into a tree
of subtasks and repairs failures in a loop. That is a different design from the Recursive
Language Model in Algorithm 1.

| Algorithm 1 (RLM) | cppagent |
|---|---|
| The prompt `P` is stored as a **variable in a REPL**. The LLM sees only metadata about it. | Prompt text is composed in Python and sent **directly in the messages** ([composer.py](prompts/composer.py)). |
| The LLM writes **code that controls the process**, and the REPL runs it. | The LLM returns **structured JSON**: a `Plan` or a `CodePatchPrediction`. Python decides what to do with it. |
| Recursion happens **from inside the LLM's code**, by calling `sub_RLM(...)`. | Recursion happens **in Python**. The runner calls `run_task` ([runner.py:100](runtime/runner.py#L100), [runner.py:161](runtime/runner.py#L161)). The LLM can only propose subtasks. |
| A loop keeps a `hist` of code and stdout that grows each step, until `Final` is set. | There is no conversation loop. Every LLM call starts with fresh messages. The only feedback loop is the repair loop, which passes the latest diagnostics plus a one-line history. |
| The LLM decides when it is finished (`Final`). | The validation harness decides when it is finished (build → run → compare). |

**Does the LLM generate code?** It writes the **C++ product code**: whole files or diffs,
applied by `Patch`. It does **not** write the controller code that Algorithm 1 is about.

The trace of the one cached run shows how shallow the recursion gets in practice:
- Task 1 is planned into one subtask, `1.1 generate_code`.
- The handler for 1.1 is a leaf.
- The planner is called again for the synthesizer, which is 1 LLM call.

That is depth 2 with no repairs. To match Algorithm 1 you would need four things:
1. A Python REPL environment that holds the project and the task as variables.
2. A `sub_rlm(prompt)` function exposed inside that environment.
3. A loop that feeds truncated stdout back to the LLM.
4. A `FINAL(...)` sentinel the LLM sets when it is done.


### Compare: which one is better?

Neither is better at everything. Each is better at a different part of the job.

| | cppagent (task decomposition) | RLM (Algorithm 1) |
|---|---|---|
| Who controls the process | Python code, fixed and predictable | The LLM, through the code it writes |
| Large inputs (big codebases, long logs) | Weak: a fixed 12k-char snippet budget; the LLM can't ask for more | Strong: the data stays in the REPL; the LLM reads only the slices it needs |
| Finding the relevant code | Rule-based (symbol names, `file:line`) | The LLM searches for it (grep, slicing, sub-calls) |
| Checking correctness | Strong: build, run and compare are enforced after every change | Nothing is built in; the LLM has to decide to check |
| Cost | Low and bounded (5 calls in the example run) | Higher and variable: many turns, and the history grows each turn |
| Safety | High: the LLM output is only JSON and patches | Lower: it runs LLM-written code, so it needs a sandbox |
| Testing, caching, tracing | Easy: every call is a single deterministic step | Harder: long runs with many turns that depend on each other |
| Easy for the LLM to go wrong | Rarely: the planner can only choose from a fixed menu | More often: loops, never setting `Final`, wasted sub-calls |

**Recommendation: a hybrid.** Keep cppagent's outer loop, because enforced build → run →
compare checking and bounded repairs are its real strength. Replace the single-shot
code-writing call with an **RLM-style inner loop**: the coder and repair roles get a
REPL or tool loop where they can read files, grep, call `sub_agent(...)` and compile
before they return a patch. This fixes cppagent's main weakness (it can't see files and
can't pull context) without losing its guarantees. For small, well-specified tasks like
the CMake example, the current design is already cheaper and good enough. RLM pays off
when the project is too large to fit into 12k characters.

## 3. Caching does not save anything. How does it work and how is it implemented?

There are **two separate caches**.

**A. LLM answer cache** ([lm.py:218-253](llm/lm.py#L218-L253)): this one is actually used.
- The key is sha256 of the model, temperature, max_tokens, extra params, the **exact
  messages** (after gate edits), the output schema, the candidate index and the attempt.
- Entries are stored by `DiskCache` ([cache/disk.py](cache/disk.py)) as JSON under
  `.cppagent/demo/llm_cache/llm/<hash>.json`.
- On a hit, the stored text is replayed with 0 tokens spent. Everything else (patching,
  building, running) still runs for real.

**Why no savings were seen:** `.cppagent/demo/token_usage.jsonl` holds only **one** run. The
trace shows 5 `cache.miss` events followed by 5 `cache.store` events, which is correct for a
first run: the cache was empty. It can only pay off on a **second run with byte-identical
requests** (not yet verified by a second run). Reasons a second run would still miss:
- A different model or temperature.
- Changed task description, gold output or `prompts.json`.
- Editing a prompt in the step-through viewer.
- Any repair call. Repair messages contain fresh compiler or diff output, so they are
  practically never identical, and within a single run the cache does nothing.

**B. Task-result cache** (`state.cache`, [runner.py:72-84](runtime/runner.py#L72-L84)): in
the example this never hits.
- The key is the task, the planning context and `project.source_hash()`
  ([cache/keys.py](cache/keys.py)).
- The example puts it at `root/.cppagent/cache`, and `root` is a **fresh temp directory on
  every run**, so this cache starts empty every time.
- There is also a problem if it ever did hit: it returns a stored `TaskResult` **without
  re-applying the patches**. A root task would then report success on an empty directory.
  Keep that in mind before sharing this cache directory between runs.

**Other token waste visible in the trace:**
- `n=3` coder candidates are **all requested up front**, but only the first is used when it
  compiles. That wasted about 2/3 of the 5,788 coder tokens. At temperature 0, the three
  candidates are also probably near-identical.
- There is one `llm.error` because DeepSeek rejected `response_format`. That is an extra
  request, made once per LM instance.
- The synthesizer spends a planner call only to summarize the result, because the root task
  has an `expected_output`.
- Validation (build, run, compare) ran twice, on 1.1 and again on 1. This is because the
  planner copied the validation onto the subtask.

## 4. How recursion works in code

There are two recursion points, both in `run_task`:

1. **Decomposition**, [runner.py:96-101](runtime/runner.py#L96-L101):
   - `_plan_with_retry` calls the LLM and gets back a `Plan`.
   - `validate_plan` checks for cycles, disallowed tools, verification steps, and a single
     child that just repeats its parent.
   - Up to 2 tries.
   - `dependency_order` does a topological sort, then each `SubtaskSpec` becomes a child
     `Task` with id `1.1`, `1.2`, and so on, and `run_task` is called on it.
   - Afterwards, `synthesize` combines the children's results.
2. **Repair**, [runner.py:134-168](runtime/runner.py#L134-L168):
   - If validation fails, `maybe_create_repair_task` builds a `fix_code` task
     (`optimize_code` for a performance failure). It carries the original task, the latest
     diagnostics and the earlier failures.
   - The repair task goes through `run_task` like any other task.
   - A repair task has `max_attempts = attempt`, so it never repairs itself. The parent's
     loop owns all retries.

Recursion is bounded by `state.recursion_depth` (max 8) and by `task.max_attempts`. Code task
types never reach the planner; they go straight to their handler. So recursion only happens
above the code tasks, and code tasks are always leaves.

### Idea: add tools as functions that can be called directly and integrated during code generation

This is the key thing Algorithm 1 has that cppagent lacks. Today the only way the LLM can use
a tool is a planner leaf with `direct_tool`: one call, with the result reduced to a
500-character summary for sibling tasks. Two options:
- **Lighter:** give the coder a native tool-calling loop (litellm `tools=`) over
  `read_file`, `find_symbol`, `extract_function`, `grep` and `compile`. It keeps calling
  tools until it returns a patch.
- **Closer to RLM:** a Python REPL where those tools and a `sub_agent(task)` function are
  ordinary functions. The LLM then writes code such as
  `for f in project.files(): if 'stats' in f: sub_agent(f"fix {f}")`, and recursion becomes
  the LLM's decision instead of the planner's JSON.

## 5. Does it access large variables (files) directly, or through tools/functions?

**Neither, as in RLM.** The framework **pushes** bounded snippets into the prompt. The LLM
cannot **pull** anything.

- [ContextCollector.collect](project/context.py#L144) only includes **symbols** (functions
  and classes) named in the task inputs or description, or implicated by `file:line` in
  compiler errors. Limits: at most 6 pieces and 12k characters. Large symbols are cut to an
  excerpt around the error line.
- The composer then applies another 12k-character budget, trimmed by priority.
- The LLM-assisted fallback (`ContextSelector`, [modules/context.py](modules/context.py))
  sees only symbol **names**, never file contents.
- Tools such as `find_symbol`, `extract_function` and `get_dependencies` exist
  ([tools/runtime.py](tools/runtime.py)), but a code handler can't call them in the middle
  of generating.

**One consequence:** files that are not symbols, such as `CMakeLists.txt`, are **never
shown** to `fix_code` ([modules/fix_code.py](modules/fix_code.py)). A CMake error, or a
mismatch in output formatting, gets repaired "blind": the LLM sees the diagnostics but not
the current file. It also can't write a correct `raw_diff` for a file it hasn't seen. That is
a strong argument for the tool-calling or REPL idea in section 4.


## 6. Idea: generate Python code that generates C++ code

This is the RLM idea applied to cppagent: the LLM does not return C++ directly. It writes a
**Python program**. The framework runs that program in a sandbox, and the program produces the
C++ files. There are two different ways to use this idea:

**A. Python as the controller (RLM style).** The Python program orchestrates the work and
calls helper functions that the framework provides:

```python
# written by the LLM, run by the framework in a REPL
src = read_file("src/stats.cpp")                  # pull context on demand
errs = compile()                                  # check while working
for f in failing_files(errs):
    fixed = sub_agent(f"fix {f}", context=read_file(f) + errs)   # recursive LLM call
    write_file(f, fixed)
FINAL(compile().ok and run_and_compare().ok)
```

- The C++ itself is still written by LLM calls (`sub_agent`). Python only decides **what to
  read, what to delegate and when to check**.
- This fixes the problems in section 5: the LLM can read `CMakeLists.txt`, see its own
  failed code and search the project.

**B. Python as the C++ generator (metaprogramming).** The Python program writes the C++
text itself, for example from templates or loops:

```python
for T in ["int", "float", "double"]:
    write_file(f"src/sum_{T}.cpp", f"{T} sum(const std::vector<{T}>& v) {{ ... }}")
```

- Good for repetitive or table-driven code: one kernel for many types, generated
  serializers or enums, SIMD variants, and boilerplate for tests.
- Poor for ordinary logic, where writing the C++ directly is simpler.

**How it fits into the current code:**
- Add a `strategy="python_script"` next to `raw_diff` and `write_file` in
  `CodePatchPrediction` ([generate_code.py:45-53](modules/generate_code.py#L45-L53)).
  The script is run in a sandbox and the files it writes become the patch.
- The rest stays the same: `apply_candidates_and_select` compile-checks the result, and
  validation and repair run as they do now.
- The script must run with no network access and may only write inside the project
  directory, with a time limit. LLM-written code must never run unsandboxed.

**Recommendation:** start with **A** for the `fix_code` role, since that is where the missing
file access hurts most. Offer **B** as an optional strategy that the LLM may choose for
repetitive code.