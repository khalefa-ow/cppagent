# Writing task markdown

This manual is for people who write use cases: a JSON config plus one markdown file per stage,
run with `usecase/run_task.py`. You do not need to read the agents' code to use it.

## 1. What goes where

**The markdown says what the program must do. The keys say what is run, compared and measured,
and the agent writes the text about those checks itself.** A number the task asks for is a
number the harness reads, never a promise the model makes in prose.

| You write in the markdown | You set as keys (front matter or config) | The agent adds to the task text |
|---------------------------|------------------------------------------|----------------------------------|
| the goal, the interface (command line, formats), constraints, hints, what done means | the target, the cases (arguments, expected output), the speed goal and its metric, time limits, attempts | "How this is checked": each case's command line and comparison, the speed goal; the measured baseline; the code status of earlier attempts |

## 2. A minimal stage file

A stage file can be plain text. This one is complete:

```md stage
---
target: tiny_app
expected: gold_output.txt
---
`sum_range(a, b)` should return the sum of the integers from a to b inclusive, but
`tiny_app` prints the wrong total. Fix the bug without changing the function's signature.
```

From it the agent is told the text, followed by:

```
How this is checked (written by the agent from the task's settings):
- The project is configured and built with CMake (target `tiny_app`).
- `tiny_app` is run in the project folder; its stdout must match the file `gold_output.txt` (exact).
```

The same stage growing: two inputs, each checked on its own, and a speed goal on one of them.

```md stage
---
target: fl_query
cases:
  small: {args: [data/column.csv, q1.txt], expected: gold1.txt}
  big:   {args: [data/big.csv, q2.txt], expected: gold2.txt, timeout: 600}
check: [big, small]
time: big
speedup: 5
---
## Goal
Make `fl_query` faster on the big column without changing its output.

## Done
Both cases print their expected answers and the program is 5 times faster.
```

And measured on a number the program prints, rather than on wall time:

```md stage
---
target: fl_query
cases:
  big: {args: [data/big.csv, q2.txt], expected: gold2.txt}
check: [big]
speedup: 5
metric: {stderr: 'compute total ([\d.]+) ms'}
---
## Goal
Speed up encoding, the index build and the queries. Input and output are not counted.

## Interface
Print on stderr, after all queries: `compute total <ms> ms (encode + index + queries, io excluded)`.
```

## 3. Keys

A stage key can be set in three places. The later one wins:
the config's top level → the stage's entry in `stages` → the stage file's front matter → a
command-line flag. Run-wide keys are set only in the config or by a flag.
`run_task.py --keys` prints this table from the code:

<!-- keys:start -->
| key | where | what it does |
|-----|-------|--------------|
| `task` | stage, file, config | what to do, in plain English (or task_file: a markdown file holding it) |
| `task_file` | stage, file, config | a markdown file holding the task; may start with a --- YAML block of stage keys, which override the config |
| `target` | stage, file, config | the CMake executable target to build, run and check; without it only the build is checked |
| `command` | stage, file, config | a program that is not a CMake target, run instead of `target` with args appended, e.g. ["python3", "setup.py"]; nothing is built |
| `workdir` | stage, file, config | where a stage works: "agent" (default, <output_dir>/<agent>/) or "output_dir" (shared by every agent) |
| `args` | stage, file, config | command-line arguments of the program (list); a relative path naming a file in data_dir or output_dir is passed as an absolute path |
| `expected` | stage, file, config | expected stdout: a file (looked up like args) or the literal text; without it the output is not compared |
| `compare` | stage, file, config | comparison mode: exact (default), numeric, float_tolerance, json, csv, table, unordered_table, row_count |
| `tolerance` | stage, file, config | for numeric / float_tolerance |
| `exit_code` | stage, file, config | the exit code the program must finish with; the program is then run even without `expected` |
| `outputs` | stage, file, config | files (relative to the stage's workdir) the program must leave behind; list every file a later stage reads |
| `stderr` | stage, file, config | regexes (a list, or one) that must each match a line of the program's stderr on every run this stage checks, e.g. the summary line of a self-check; the program must also exit 0; they stay checked in later stages on the same target |
| `cases` | stage, file, config | named runs of the program: {name: {args, expected, compare, tolerance, exit_code, stderr, timeout, carry}}; set at the top level, a stage may add or replace some |
| `check` | stage, file, config | the cases this stage checks (list of names); each must print its expected output |
| `time` | stage, file, config | the case the speed goal is measured on (default: the first of `check`) |
| `speedup` | stage, file, config | the goal of an optimize stage: the measured metric must be at least this many times better than before the stage |
| `metric` | stage, file, config | what is timed: "wall" (default: wall time of the whole program) or {"stderr": "<regex with one group>"}, a number in ms the program prints on stderr |
| `iterations` | stage, file, config | timed runs per measurement, after one untimed warm-up run (default 3 for a speed stage); the fastest counts |
| `expected_output` | stage, file, config | a sentence on what success looks like, shown to the agent as it is (optional: the checks are described from the keys) |
| `max_attempts` | stage, file, config | first try plus fix rounds (default 3) |
| `allowed_tools` | stage, file, config | restrict the registry tools the agent may use (list) |
| `timeout` | stage, file, config | seconds one run of the program may take (default 30) |
| `timeout_ratio` | stage, file, config | once the program has run, a run may take this many times as long as that first run (at least 5 s) |
| `optional` | stage, file, config | true: the stage runs only with --optional; if it fails, its code changes are rolled back |
| `output_dir` | config | where the agents work (required): each agent gets its own folder <output_dir>/<agent>/ |
| `data_dir` | config | a directory holding data, gold and query files shared by every agent |
| `stages` | config | the list of stages, run one after another in the same folder |
| `seed` | config | a directory whose files are copied into each agent's folder first (files already there are kept) |
| `setup` | config | a Python file defining setup(root, stage, **setup_args), called before every stage |
| `setup_args` | config | keyword arguments for setup; shown to the agent through {setup_args} or {setup_args.<key>} |
| `agent` | config | recursive (default), rlm, dspy, tool, evolve, skydiscover, or all |
| `model` | config | LiteLLM model string, or a list tried in turn: the first try uses the first, each fix round the next |
| `max_tokens` | config | output-token cap of every model call: a number, "auto" (default) or null |
<!-- keys:end -->

An unknown key, in the config or in front matter, stops the run before any model is called, with
the list of known keys.

## 4. Sections

A stage file may use these `##` headings. Text before the first one belongs to the goal; a file
without them is all goal.

| Section | What belongs there | In a repair |
|---------|--------------------|-------------|
| `## Goal` | what to build or change, and why | kept whole |
| `## Interface` | command line, input and output formats, stderr lines the checks read | kept whole |
| `## Constraints` | what must stay true: layouts, language, no new files, memory | kept whole |
| `## Hints` | advice for weaker models: pitfalls, a suggested order, typical wins | shortened first |
| `## Done` | the observable end state | kept whole |

A repair carries the original task text. When the text is longer than a repair can carry
(6000 characters), the hints are shortened and every other section stays as written. A file
without sections is cut at the end instead, so long specs should use sections.

## 5. Placeholders

| Placeholder | Becomes | Example |
|-------------|---------|---------|
| `{output_dir}`, `{agent_dir}`, `{data_dir}` | that absolute path | `Read the shared data in {data_dir}.` |
| `{setup_args}` | all setup_args as JSON | `The sizes are {setup_args}.` |
| `{setup_args.<key>}` | one value | `SMALL_ROWS = {setup_args.small_rows}` |
| `{case.<name>.command}` | the program and the case's arguments | ``Done means `{case.small.command}` prints the gold answers.`` |
| `{case.<name>.args}`, `{case.<name>.expected}` | the arguments, the expected file | |

A setup_args key or case that does not exist stops the run with the names that do. Other braces
(`{0,4,2,6}` in C++ code) are left alone. A file that mentions `setup_args` without any
placeholder (an older file) is shown all values at its end.

## 6. Cases and carried checks

A **case** is one run of the program: its arguments, expected output, comparison, exit code and
time limit. Define the cases once at the config's top level and let each stage `check` some of
them:

```json
"cases": {
  "small": {"args": ["data/column.csv", "q1.txt"], "expected": "gold1.txt"},
  "big":   {"args": ["data/big.csv", "q2.txt"], "expected": "gold2.txt", "timeout": 600}
}
```

Each checked case is compared on its own, and a failure names the case and its arguments.

**Carried cases.** Once a stage checks a case, every later stage of the same target checks it
too, so a stage that optimizes `big` cannot break `small` unnoticed. The fastest program the
agent keeps is the fastest one that is correct on every checked case. Mark a case
`"carry": false` to check it only where it is named.

`check` and `args`/`expected` cannot be used together in one stage. A stage with neither checks
only that the project builds.

**Required stderr lines.** The output alone cannot show that a program still does what the text
asks: a learned index whose self-check was deleted still prints the right sums. Ask the program
to print a summary of the work on stderr, and require it with `stderr`, a regex (or a list) that
must match a line on every checked case, with exit code 0:

```yaml
---
check: [small]
stderr: 'index verified: \d+ rows, max error (?:[0-9]|[1-5][0-9]|6[0-4])\b'
---
```

Like cases, a stage's `stderr` stays checked in every later stage of the same target, so the
optimize stage cannot drop the check to save time. Put the numbers the check proves in the line
(here, the maximum error must be at most 64), and say in `## Interface` exactly what to print.
A case may have its own `stderr` too.

## 7. Speed goals

```yaml
time: big                                  # the case that is timed (default: the first checked)
speedup: 5                                 # 5 times better than before the stage
metric: {stderr: 'compute total ([\d.]+) ms'}   # optional; default: wall time
iterations: 3                              # optional; default 3
```

How the agent measures:

- **The baseline** is the program as it is when the stage starts, measured before any change.
  A rerun of a stage that missed its goal continues from its fastest correct program and keeps
  the stage's first baseline.
- **Every measurement** is one untimed warm-up run (the first run pays for a cold file cache),
  then `iterations` timed runs. The fastest run counts.
- **Noise.** Two measurements less than 3% apart (or twice their spread, if larger) are the same
  speed. An attempt that is not clearly faster is put back, and the next attempt is told what
  it changed. A result within the noise of the goal is measured a second time.
- **A stderr metric** is a number in milliseconds the program prints on every run; the regex
  has exactly one group. If the unchanged program does not print it yet, the first attempt that
  prints it and is not faster in wall time (so it only added the timers) provides the
  baseline's number. A run that does not print it fails the speed check, naming the regex.
- `speedup: 1` means "no slower than before the stage" (within the 3% noise floor).

## 8. What not to write

| Do not write | Because | Write instead |
|--------------|---------|---------------|
| `../data/column.csv`, `../gold1.txt` | the harness passes shared files as absolute paths | a case, and `{case.small.command}` if the text must name it |
| "stage 5 checks the small data again" | stage numbers change when stages are added | carried cases |
| "each optimization step is shown the measured report" | how the agent works is not the program's spec | nothing: the agent adds its measurements itself |
| `constexpr double BASELINE_COMPUTE_MS = ...` and a printed `speedup ...x` line | the model cannot measure, and a copied baseline can be wrong (one run passed with `speedup 0.001x over baseline 1 ms`) | `speedup` and `metric` keys |
| an `expected_output` that restates the markdown | two copies drift apart | nothing, or one sentence |
| the sizes of setup_args typed into the text | they change in the config | `{setup_args.big_rows}` |

## 9. Checking a file

```bash
uv run python usecase/run_task.py --config path/to/task.json --check
```

prints, for every stage and without calling a model: the program and its arguments, every check
with its configuration, the sections found, and the exact text the agent will be given. It exits
with 1 when a stage cannot be built (unknown key, unknown case or placeholder). Paths stay
relative while the data files do not exist yet.

## 10. Migrating an old config

| Old | New |
|-----|-----|
| a stage with `args` + `expected`, and later stages that only re-check it | `cases` at the top level; `check: [name]` in the stage that first needs it; the re-check stages are deleted |
| `iterations: 1` to mark a speed stage | `speedup`, `time` or `metric` (each marks it; `iterations` defaults to 3) |
| the speed goal in prose ("at least 5x") | `speedup: 5` |
| `BASELINE_COMPUTE_MS` and a printed speedup line | `metric: {stderr: '<regex for the line the program prints>'}` |
| `expected_output` restating the stage | dropped, or one sentence |
| "the setup_args at the end of this task" | `{setup_args.<key>}` |
| `big_from_stage` and other runner notes in setup_args | dropped: setup_args are only for the setup program |

Worked example: the FastLanes use case went from eight stages (data, engine, learned index,
optimize, small re-check, big re-check, optional encodings, optional re-check) to five, in
`.usecase/fastlanes-v2/` next to this repository. The two re-check stages and the optional one
became the carried `small` case. The optimize stage's front matter is now its whole speed contract:

```yaml
check: [big]
time: big
speedup: 5
metric: {stderr: 'compute total ([\d.]+) ms'}
max_attempts: 6
```

Old configs keep working unchanged: a stage file without front matter or sections is read as
before.
