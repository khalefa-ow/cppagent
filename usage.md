# Running the use cases

The shared helpers and `run_task.py` live in `usecase/`; the end-to-end examples are in `../cppagent-usecases/`, next to this repo. Run every command from the
`cppagent` directory so that `uv` picks up its environment. A model API key must be in
`cppagent/.env` or in the environment. The `rlm` and `dspy` agents need `uv sync --extra rlm`,
and `rlm` also needs Deno. The `skydiscover` agent needs a SkyDiscover checkout: installed, named by
`$SKYDISCOVER_PATH`, or at `../skydiscover`. `$SKYDISCOVER_SEARCH` picks its search (default `topk`).

## The bundled use cases

```bash
uv run python ../cppagent-usecases/e2e_generate_and_fix.py --model anthropic/claude-sonnet-4-5 [--agent recursive|rlm|dspy|tool|evolve|skydiscover|all]
uv run python ../cppagent-usecases/e2e_create_cmake_project.py --keep [--agent ...] [--web] [--no-cache] [--no-pause]
uv run python usecase/run_task.py --config ../cppagent-usecases/fastlanes/task.json [--agent ...] [--output-dir DIR]   # 3 stages; a rerun records each stage as passed/failed and runs failed or unfinished stages again
```

## Your own task, from a JSON config

How to write the task files (front matter, sections, named cases, speed goals and what not to
write in prose) is in [docs/task-markdown.md](docs/task-markdown.md). Before a long run, check what
each stage's agent will be told, without calling a model:

```bash
uv run python usecase/run_task.py --config path/to/task.json --check
```

A config can also describe several stages that run one after another in the same folder
(`stages`), copy a starting project into each folder (`seed`), and call a Python `setup` file
before every stage to write data and expected files (see `fastlanes/task.json`). A stage with
`"optional": true` runs only with `--optional`; if one fails, the agent's folder is put back as it
was before the first optional stage, and the run's result is that of the required stages.

```bash
uv run python usecase/run_task.py --config ../cppagent-usecases/spatial/task.json [--agent tool]
```

- A flag overrides the same key in the config. Paths inside the config are relative to the config file.
- Each agent works in its own folder, `<output_dir>/<agent>/`. The folder is created if missing,
  files already in it are kept, and the agent changes it in place.
- `--agent all` runs every agent in turn, each in its own folder.
- For `spatial/task.json`, `output_dir` is `work`, so the agents work in
  `cppagent-usecases/spatial/work/<agent>/`.

### Before running `spatial`

Each agent's folder starts empty. The task passes `q.txt data` as arguments and compares the
output with `gold_output.txt`, so copy `q.txt`, `data/`, `gold_output.txt` and a CMake stub into
`work/<agent>/` first. Also add `"expected": "gold_output.txt"` to `task.json`; without it the
output is not compared.

## Looking at the results

Each agent folder keeps every program it produced in `.cppagent/programs/`: `programs.md` lists
every attempt (the first try and each fix round of every stage, newest first) with its outcome,
what changed and what failed, and `files/<hash>/` holds that attempt's code files. A failed run is
put back to the latest passed program, and a stage judged on speed starts from the fastest correct
program of its own stage and the stage before it. Give an optimize stage a goal with `"speedup": 5`
(and a higher `max_attempts`): the agent times the program itself and keeps optimizing until the
program is that many times faster than before the stage.

```bash
uv run python -m cppagent.trace.html <output_dir>/<agent>/.cppagent/traces/run_NNNNNN.jsonl   # static HTML report
uv run python -m cppagent.trace.web <output_dir>/<agent> --open                               # step-through viewer
```
