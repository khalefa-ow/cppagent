# Steering an optimization yourself

`usecase/steer.py` is an interactive session on one speed stage of a `run_task` config: you give
a direction, an agent implements it, the session checks and times the result, keeps it or puts the
program back, and you give the next direction.

```bash
uv run python usecase/steer.py --config ../.usecase3/task.json --stage 4 --agent tool
uv run python usecase/steer.py --config task.json --stage 4 --folder evolve --agent evolve --iterations 3
```

It works in `<output_dir>/<folder>/` (default: the agent's name) on the program already there:
run the earlier stages with `run_task.py` first. The stage gives the checks (output per case,
required stderr lines) and the speed measure (its `metric`, else wall time) of every judgment.

A session looks like this (the shape of the output; the numbers of idea #1 are illustrative):

```
start: correct, metric 93.4 ms (wall 1,005 ms)
steer> replace the learned index with a binary search over the block minimums
idea #1: tool is working on it ...
idea #1: correct, metric 61.0 ms (wall 970 ms)
  93.4 -> 61.0 ms: 1.53x vs before the idea, 1.53x vs the session start
  agent tool: passed its checks, 410 s, 1,200,000 tokens
keep idea #1? (proposed: keep) [Y/n]
steer> /auto 2          # the agent picks the next optimizations itself
steer> /history
```

An idea whose attempts all fail is reported as such (`its attempts failed their checks and its run
put the program back`), retried once with the failure, and leaves the program as it was.

## What happens per idea

1. The agent gets the stage's task plus `## Direction from the user (do this)`, the current
   numbers, the program's own stderr report and one line per earlier idea of the session
   (direction, outcome, kept or reverted), so it neither repeats nor undoes them.
2. It runs as a normal cppagent run with `max_attempts` tries (`--max-attempts`, default 2) and
   a speed goal of `--goal` over the program the idea started from (default 1.0: no slower), so
   a run that breaks the output or makes it slower gets the agent's own repair round. The program
   it starts from is the current one (`start_as_is`: no automatic switch to a faster stored one).
3. The session then judges the code on disk itself: build (from scratch if the build tree is
   stale), the stage's correctness checks, and a measurement (warm-up + fastest of `iterations`).
4. It proposes **keep** when the program is correct and clearly faster than before the idea
   (beyond the noise margin: 3%, or twice the spread of the runs), else **revert**. Enter
   accepts; `y`/`n` overrides; `--auto-decide` skips the question. A reverted idea's program
   is put back from the program store.

## Commands

| command | |
|---|---|
| any text | a direction for the agent |
| `/auto [n]` | the agent chooses the next optimization itself, n times |
| `/agent <name>` | switch agent; the program stays (e.g. ideas with `tool`, polishing with `evolve`) |
| `/measure`, `/report`, `/profile` | judge again; the program's stderr report; perf's hottest functions |
| `/history` | every idea with its numbers, speedup vs before and vs start, kept or not |
| `/goto <n>` | make idea n's program current (0: the session start) |
| `/keep`, `/revert` | override the decision on the latest idea |
| `/diff [n]` | what idea n changed |
| `/quit` | end; prints the history |

## What is kept

- `<folder>/.cppagent/steer/<session>.md` and `.json`: the history table, and every idea with its
  verdicts, the program's report, time and tokens.
- The program store (`.cppagent/programs/`): every idea's program (`steer.<session>.<n>`), so
  `/goto` and later runs can use them; the agent's own trace in `.cppagent/traces/`.

The session logic is `cppagent/steer.py` (`SteerSession`: `start`, `try_idea`, `recommend`,
`decide`, `goto`), usable from Python or another front end; its tests are `tests/unit/test_steer.py`.
Compared with SkyDiscover's human feedback file (text appended to every iteration's prompt), each
direction here is one measured experiment with a recorded outcome; see
[skydiscover-vs-cppagent.md](skydiscover-vs-cppagent.md).
