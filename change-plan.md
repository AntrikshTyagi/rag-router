# Change plan: P0.4 to P0.10 (repo, services, conventions)

Status: **implemented on `staging` on 2026-11-12**, after approval. The plan was written
2026-11-11 against `staging` at `294ac72`; the sections below are the plan as approved.

## Implementation status

All seven tasks are implemented as planned. The four open decisions were not answered, so
the proposed defaults were used:

1. **Starter kit:** not available, so names and fields follow the task text's description.
   If the kit turns up, compare `ragrouter/logschema.py` and `ragrouter/cost.py` with it.
2. **Manifests and data card:** `build-corpus` writes committed copies to `docs/data/`.
3. **Token rates:** taken from the benchmark at `cost.calibration_parallel` parallel
   requests (8, E4's client count), using separate prompt-heavy and output-heavy loads.
4. **Router model:** `artifacts/models/`.

Differences from the plan as written:
- `ragrouter validate-log` was removed in favour of `python -m ragrouter.logschema <file>`.
- The mock profile became `configs/mock.yaml`; `--profile` and `--config-dir` are gone.
- The skeleton is both a command (`ragrouter skeleton`) and `scripts/walking_skeleton.py`.
- With empty token rates E4 does not stop; it reports dollar costs as null and compares tokens.
- The `gpu-hours` report no longer includes quality runs such as E3 (it had been estimated
  from tokens); it covers indexing and load-test windows.

Verified: 20 offline tests pass (unit tests, fixtures plus walking skeleton, and the full
study with simulated pipelines). Not verified: anything needing Qdrant, LightRAG, vLLM,
dataset downloads or Docker, including the new `prepare` / `build-corpus` split on real data.

This compares the P0.4–P0.10 task text with the current repo and lists what would have to
change. The task text describes a "starter kit" whose file names and conventions differ
from this repo (`logschema.py`, `cost.py`, `start_run`, `artifacts/`, `tests/make_fixtures`,
`configs/toy.yaml`). That kit has not been seen, so where the text names something, the
plan can only match the description, not the kit's exact field names.

## Summary

| Task | Current repo | Change needed | Size |
|---|---|---|---|
| **P0.4** Repo and environment | `.gitignore` ignores `data*/`, `results*/`; no stated branch rules | Ignore `artifacts/`; add the branch and pull-request convention to the README | Small |
| **P0.5** Docker Compose | Plain `docker compose up -d` also starts the query API, which fails before indexes exist | Make the API opt-in so the default starts only vLLM and Qdrant; document the two health checks and the Apptainer fallback | Small |
| **P0.6** Config and run IDs | Layering is implicit (base + all `e*.yaml` + profile); runs go to `results/e3-100MB-<time>/` with `config.yaml` | Support `extends: base.yaml`; move `toy.yaml` to `configs/`; `start_run(cfg, "e3")` writing `results/e3_<time>_<commit>/config.json`; add a dummy-run check | Medium |
| **P0.7** Log schema | Dict schema in `records.py` with flat token fields; file is `records.jsonl`; checked by `ragrouter validate-log` | New `ragrouter/logschema.py` with a `QueryLog` class; LLM calls as a list; file becomes `queries.jsonl`; runnable as `python -m ragrouter.logschema <file>`; three built-in checks | Large |
| **P0.8** Cost model | In `records.py`; converts tokens to estimated GPU-seconds, then dollars | New `ragrouter/cost.py`: query cost = tokens x rate per 1,000; indexing cost = GPU-seconds x hourly price; `rates_from_throughput`; rates empty until the benchmark | Medium |
| **P0.9** Walking skeleton | One `prepare` command; synthetic data is filler text; `smoke` prints answers and F1 but no log line | Split into `prepare`, `build-corpus`, `verify`; add `tests/make_fixtures` with a small answerable corpus; one skeleton script; expose `metrics.f1` | Medium |
| **P0.10** Artefact locations | `data/` (flat), `indexes/`, `models/`, `results/` | Move everything except results under `artifacts/` in the agreed layout | Medium |

## P0.4 Repo and environment

Already in place: one repo, `requirements.txt`, offline tests (`pytest -q`), instructions
to freeze versions into `requirements.lock`.

Changes:
- `.gitignore`: ignore `artifacts/` and `results/` entirely (see decision 2 for manifests).
- `README.md`: state the conventions: work on branches, merge by pull request with one
  reviewer, never commit anything under `artifacts/` or `results/`.

Notes, no code change:
- The text says GitHub; the repo is on UWaterloo GitLab. Merge requests are the equivalent.
- The last two pushes went straight to `main`, which the convention rules out from now on.
- "Done when" (a teammate clones on the GPU node and `pytest -q` passes) is a team step.

## P0.5 Docker Compose

Already in place: `MODEL` and `HF_TOKEN` are read from the environment; vLLM on port 8000,
Qdrant on 6333; a comment on running without Docker.

Changes:
- `docker-compose.yml`: put the `app` service behind a Compose profile, so
  `docker compose up -d` starts vLLM and Qdrant only. Today it also builds and starts the
  query API, which exits because no index exists yet.
- `README.md`: add the health checks (`curl localhost:8000/v1/models`,
  `curl localhost:6333/collections`) and the Apptainer / direct-binary fallback, keeping the
  same two ports.

Left to the team: replacing the `latest` image tags with fixed versions once it works.

## P0.6 Config system and run IDs

Changes:
- `ragrouter/config.py`
  - Support an `extends:` key (a file, or a list of files) resolved relative to the config.
  - Rename `new_run` to `start_run(cfg, name)`; folder becomes
    `results/<name>_<time>_<commit>/`, with the short git commit (or `nogit`).
  - Save the resolved config as `config.json` (today `config.yaml`). `env.json` stays.
  - `latest_run` finds a run by experiment name and by the slice stored inside the run
    folder, since the slice is no longer in the folder name.
- `configs/`: each of `e1.yaml` … `e5.yaml` starts with `extends: base.yaml` and overrides
  only what it varies. `profiles/toy.yaml` moves to `configs/toy.yaml`; the mock profile
  becomes `configs/mock.yaml`.
- `ragrouter/cli.py`: `--config <file>` replaces `--config-dir` / `--profile`; the default
  is `configs/<command>.yaml` when it exists, else `configs/base.yaml`.
- Add a dummy-run check (a test, plus a small script) that creates a results folder
  containing `config.json`.

Knock-on: every experiment, `analysis/plots.py`, `analysis/usage.py`, `judge-export`,
`scripts/reproduce_small.sh`, the README and the tests refer to the old run-folder names
or the `--profile` flag.

## P0.7 Log schema

This is the largest change.

Changes:
- New `ragrouter/logschema.py` defining `QueryLog`, replacing the dict schema in
  `ragrouter/records.py`. Fields: run ID, question ID, question type, policy, route,
  router / retrieval / generation / total time, retrieved IDs, answer, error, timestamp,
  and `llm_calls`.
- `llm_calls` is a list with one entry per call (stage, prompt tokens, completion tokens),
  so the graph route's keyword-extraction call is separate from generation. It replaces
  `prompt_tokens`, `completion_tokens`, `extra_llm_calls`, `extra_prompt_tokens` and
  `extra_completion_tokens`.
- Built-in checks, in addition to today's type and sign checks:
  1. total time is not less than the sum of its parts;
  2. `always_vector` never routes to graph (and `always_graph` never to vector);
  3. a successful query has a generation call.
- Log file name `queries.jsonl` (today `records.jsonl`).
- `python -m ragrouter.logschema results/<run>/queries.jsonl` checks a log. The
  `ragrouter validate-log` command would call the same code or be removed.

Knock-on:
- `ragrouter/serving/service.py` builds a `QueryLog` per request; `serving/app.py` returns it.
- `ragrouter/types.py`, `pipelines/graph/pipeline.py`, `pipelines/mock.py`: retrieval
  returns its LLM calls as a list, not one summed count.
- `experiments/common.py`, `e2.py`–`e5.py`, the integration test, `load/generator.py`,
  `analysis/usage.py`, both test files: read the new fields.

Left to the team: roles D and E read the fields and agree nothing is missing.

## P0.8 Cost model

Changes:
- New `ragrouter/cost.py` with the two formulas:
  1. `query_cost`: prompt tokens and completion tokens, each times a dollar rate per 1,000
     tokens. Wall-clock time is not used.
  2. `indexing_cost`: GPU-seconds times the hourly price.
  Plus `rates_from_throughput(hourly_price, tokens_per_second)`.
- `configs/base.yaml`, `cost:` section: hourly price plus two token rates that stay empty
  until the vLLM benchmark. `prefill_tps` and `decode_tps` are removed.
- `bench-llm` prints the two rates, computed with `rates_from_throughput`.
- With empty rates, cost is reported as missing and tokens are still reported; E4's
  "lower cost per query" check asks for the benchmark to be run first. The mock config
  carries placeholder rates.

Results that change:
- Vector indexing cost becomes $0, because the build uses no GPU. Today it is charged
  wall-clock time. Wall time is still reported next to it.
- The per-query GPU-seconds estimate is dropped, so the `gpu-hours` report loses its
  serving estimate and keeps indexing time and load-test windows.

Left to the team: agree the formulas; pick the hourly price once and cite it.

## P0.9 Walking skeleton

Changes:
- Split the single `prepare` command into three:
  - `prepare`: download, sample and normalise the datasets;
  - `build-corpus`: slices, update sets and workloads;
  - `verify`: nesting, gold documents present, no overlap with update sets, checksums match
    the manifests. These checks exist today inside `prepare`.
- New `tests/make_fixtures.py` (`python -m tests.make_fixtures`): writes a tiny synthetic
  corpus and question set. Today's synthetic data is filler text, which a real model cannot
  answer from, so the fixtures need short real-looking documents whose answers are in the text.
- New skeleton script: builds the toy index on both routes, asks one question on each, and
  prints the answer, the F1 score and a valid `QueryLog` line per route. Today this takes
  three commands (`prepare`, `e1`, `smoke`) and prints no log line.
- Expose `f1` (and `em`) under the name `metrics.f1` that the text uses; the function is
  `f1_score` in `ragrouter/eval/metrics.py` today.

Already in place: top-5 vector retrieval, LightRAG with `only_need_context=True`, one
frozen prompt for both routes.

## P0.10 Artefact locations

Target layout:

```
artifacts/
  raw/                      downloaded samples, with checksums
  normalized/               question sets and documents in the common format
  corpus/<slice>/           documents and manifest for one slice
  corpus/updates/           E5 update sets and their questions
  workloads/                the two E4 workloads
  indexes/<pipeline>/<slice>/
results/<run>/
```

Changes:
- `configs/base.yaml`: one `artifacts_dir` root replaces `data_dir`, `index_dir`, `model_dir`.
- `ragrouter/data/io.py`, `data/prepare.py`, `data/questions.py`, `data/synthetic.py`:
  read and write the new paths. `prepare` saves the raw downloads with checksums, which
  closes the P1.1 gap noted in the last audit.
- `ragrouter/pipelines/__init__.py`: graph indexes at `artifacts/indexes/graph/<slice>`.
- `docker-compose.yml` and `vector.storage_root`: Qdrant storage at
  `artifacts/indexes/vector/`. Qdrant owns its storage layout, so it is one collection per
  slice inside that folder, not a folder per slice.
- `README.md`: the layout, and the instruction to put `artifacts/` on shared disk on the
  GPU node and symlink it into each clone.
- `scripts/reproduce_small.sh`, toy and mock configs, tests: new paths.

## Decisions needed before starting

1. **Starter kit.** If the kit this text refers to exists, share it so names and fields
   match exactly, or so its files are adopted. Otherwise the code is written to the
   description.
2. **Manifests and the data card.** This text says never commit anything under
   `artifacts/`; the implementation plan says manifests and the data card are committed.
   Proposed: write tracked copies to `docs/data/`. Alternative: an exception in `.gitignore`.
3. **Token rates.** `rates_from_throughput` needs one tokens-per-second figure and the
   benchmark gives one per concurrency level. Proposed: the level E4's load test runs at,
   cited in the report. Single-request rates would make every query look more expensive.
4. **Router model location.** Not in the layout. Proposed: `artifacts/models/`.

## Order of work

1. P0.10 and P0.6 (paths and run folders)
2. P0.7 and P0.8 (log schema and cost)
3. P0.9 (commands, fixtures, skeleton script)
4. P0.4 and P0.5 (small)

The offline tests are kept passing after each step. The work goes on a branch and is
merged by pull request, as P0.4 asks.

## Not verified

Nothing in this plan has been implemented or run. The parts of the repo that need Qdrant,
LightRAG, vLLM, dataset downloads or Docker have still never been run.
