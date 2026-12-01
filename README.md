# rag-router

Code for **Cost-Aware Routing Between Vector RAG and GraphRAG at Scale** (ECE 750, Project
Idea #3), structured to follow the end-to-end implementation plan: two retrieval pipelines
behind one query API, a router that picks between them, a harness that measures quality,
cost and latency, and E1–E5 on top.

## v2 on ece-nebula21 (this branch)

Branch `v2-nebula` runs the same study on the course GPU server (RTX PRO 6000 Blackwell,
96 GB) with **Qwen/Qwen3-30B-A3B-Instruct-2507-FP8** and a **32k window**. v1 (branch
`staging`) stays on ecetesla4 with Qwen3-4B and a 16k window. Data, chunking, embedder, prompts,
context budgets and the success rule are identical, so v1 against v2 isolates the model.

GPU work on nebula21 runs only through `gpu-submit`, as the group account, at most 2 hours
per job, one job at a time on the server, one waiting job per user.

```bash
ssh <uwid>@ece-nebula21.eng.uwaterloo.ca          # VPN if off campus
sudo -u group16 -H bash                            # everything below as group16
cd /home/group16
git clone -b v2-nebula https://git.uwaterloo.ca/a22dubey/ece750-proj.git
cd ece750-proj
bash scripts/nebula_setup.sh                       # once, no GPU: envs, weights (~31 GB), Qdrant
# copy v1's data so both versions use the same documents and questions (see CHANGELOG, v2 entry)
gpu-submit bash scripts/nebula_job.sh check        # first job: servers, preflight, skeleton
gpu-submit bash scripts/nebula_job.sh verify vec10 graph10   # 10 MB indexes; chains itself
gpu-submit bash scripts/nebula_job.sh e3           # then e3, routers, integration, e4, e2
```

`scripts/nebula_job.sh` starts Qdrant and vLLM inside the job and always stops them. It sets
`RAGROUTER_DEADLINE`, and a graph build pauses (exit 75) before a batch that would not finish
in time; the job then queues its next part, behind anyone already waiting. Logs:
`gpu_job_<pid>.log` in the repo folder and `~/gpu_reports/`.

## Status

| Part | State |
|---|---|
| Config and run folders, log schema, cost model, fixtures, scoring, judge, routers and training, load generator, experiment logic E1–E5, plots | Tested offline: `pytest -q` runs unit tests, the walking skeleton and the whole study with simulated pipelines |
| Vector pipeline (Qdrant), graph pipeline (LightRAG), dataset downloads, FastAPI app, HTTP load path, Docker Compose, RAGAS, spaCy entity counter | Written against the libraries' documented APIs but **not yet run**: the build environment had no network, GPU or Docker |

Expect small fixes on first contact with the real services. The likeliest are in
`ragrouter/pipelines/graph/pipeline.py`, where version-sensitive lines are marked `# API:`.
The walking skeleton below is the place to find them.

## Team conventions (P0.4)

- Work on branches; merge by pull (merge) request with one reviewer. Nothing goes straight to `main`.
- Never commit anything under `artifacts/` or `results/`; `.gitignore` enforces it.
- One environment: install from `requirements.txt`, and once the walking skeleton runs,
  freeze exact versions with `pip freeze > requirements.lock` and install from that.
- Done when a teammate clones the repo on the GPU node and `pytest -q` passes.

## Layout

The top-level folders of the plan live inside one installable package, `ragrouter/`.

```
configs/            base.yaml (everything held constant); e1..e5.yaml, toy.yaml and mock.yaml extend it
ragrouter/
  config.py         config loading (`extends:`), run folders (`start_run`), artefact paths
  logschema.py      QueryLog: the one record written per query, and its checks
  cost.py           the cost model: token rates for queries, GPU-seconds for indexing
  data/             download, normalise, splits, corpus slices, manifests, fixtures, question generation
  pipelines/
    chunker.py      shared token-based chunker
    embedder.py     shared BGE-small wrapper
    vector/         Qdrant index build, upsert, retrieve
    graph/          LightRAG setup, resumable index build, incremental insert, snapshot, retrieve
  serving/          vLLM launch script and client, shared generator, query service, FastAPI app
  router/           features, labels, policies, training
  eval/             EM/F1/containment, bootstrap CIs, pairwise judge, RAGAS
  load/             closed- and open-loop load generator, GPU and vLLM collectors
  experiments/      e1.py .. e5.py, train_router.py
  analysis/         plots, GPU-hours
scripts/            walking_skeleton.py, dummy_run.py, reproduce_small.sh
tests/              unit tests, the offline end-to-end test, make_fixtures.py
docs/               REPORT_INPUTS.md (templates), data/ (committed manifests and data card)
```

### Artefact locations (P0.10)

Everything large lives under `artifacts/`, which is never committed. On the GPU node, put
it on shared disk and symlink it into each clone (`ln -s /shared/ece750/artifacts artifacts`)
so everyone sees the same files.

```
artifacts/
  raw/                        downloaded samples, with checksums.json
  normalized/                 queries.jsonl, questions_<dataset>.jsonl, required_docs.jsonl
  corpus/<slice>/             docs.jsonl and manifest.json, e.g. corpus/100MB/
  corpus/updates/             update_1pct.jsonl .. update_10pct.jsonl, update_questions.jsonl
  workloads/                  80_15_5.jsonl, 50_30_20.jsonl
  indexes/graph/<slice>/      LightRAG working directory
  indexes/vector/             Qdrant storage (Qdrant keeps one collection per slice inside it)
  models/                     router.joblib, heuristic.json
results/<experiment>_<time>_<commit>/   config.json, env.json, queries.jsonl, summary.json
```

## Setup (Phase 0)

```bash
pip install -e ".[dev]" && python -m spacy download en_core_web_sm
pytest -q                                              # offline; about a minute
MODEL=<model id> HF_TOKEN=<token> docker compose up -d # vLLM and Qdrant (P0.5)
curl localhost:8000/v1/models                          # both should answer
curl localhost:6333/collections
```

No Docker on the cluster? Run `ragrouter/serving/start_vllm.sh` and the Qdrant binary
directly, or use Apptainer, keeping ports 8000 and 6333; see `docker-compose.yml`.

### Setting up ecetesla4 (P0.1)

The project GPU is ecetesla4.uwaterloo.ca: one RTX 3070 with 8 GB, on a shared ECE teaching
server. There is no root or `apt`, and the login shell is tcsh.

- **Connecting.** Off campus without the VPN, go through an ECE gateway (`eceterm1` or
  `eceterm2`.uwaterloo.ca); a `ProxyJump` entry in `~/.ssh/config` makes `ssh ecetesla4` work
  directly. Upload an SSH key to Authman to skip the password and Duo prompts.
- **vLLM** lives in its own environment, separate from this repo's:
  `python3 -m venv ~/vllm-env`, `source ~/vllm-env/bin/activate.csh` (tcsh), `pip install vllm`.
  Tested with vLLM 0.34.0 on the system Python 3.14.4.
- **Storage.** `/home` is a network drive: 15 GiB wrote fine at about 117 MB/s, so large
  indexes and graph stores load slowly from it. `/tmp` is tmpfs, held in RAM and cleared on
  reboot; don't keep anything there.
- **tcsh differences.** `~` is only expanded at the start of a word, so write `$HOME/x` after
  `=`. Send both output streams to a log with `|& tee file`. Run `rehash` after installing
  a command.
- **Long jobs.** An SSH disconnect stops the server. Start it inside `tmux`, or with
  `nohup ragrouter/serving/start_vllm.sh >& vllm.log &`.
- **Before a measurement run,** check `nvidia-smi` and `who`: other users' GPU jobs would add
  noise to latency results.
- **Qdrant** runs without Docker: `bash scripts/start_qdrant.sh` downloads a pinned release
  (v1.20.0) into `~/opt` and keeps its storage in `/tmp/$USER/qdrant_storage`. It can't live in
  `/home`, because Qdrant doesn't work on NFS. `/tmp` is wiped on reboot; rebuild the vector
  index with `ragrouter e1 --pipelines vector`, which takes minutes on CPU.

### GPU sessions

Each session on ecetesla4 is one command and one report:

```tcsh
tmux new -s vllm        # first, in its own window: the LLM server
source ~/vllm-env/bin/activate.csh
bash ragrouter/serving/start_vllm.sh
```

Detach with Ctrl+B, then D. Then, in a normal window:

```tcsh
cd ~/ece750-proj && git pull
bash scripts/gpu_session.sh                  # or name stages: bash scripts/gpu_session.sh skeleton
```

The script installs the project into `~/proj-env` if needed, starts Qdrant if it is down, and
runs these stages in order: `env`, `install`, `tests`, `services`, `preflight`, `extraction`,
`skeleton`, `bench`. Each stage runs even if an earlier one fails. It prints where the report is
(`~/gpu_reports/<time>/report.txt`); paste that file back to review and fix.

**Long runs.** `scripts/run_pipeline.sh` chains everything up to the week 3 scale gate into
one run, stopping at the first phase that fails. Start it in its own tmux session and detach:

```tcsh
tmux new -s run
bash scripts/run_pipeline.sh             # setup, bench, data, global, index10, gate
bash scripts/run_pipeline.sh index10     # or just the phases named
```

The 10 MB graph build takes hours. It checkpoints every batch; if it is interrupted, run
`bash scripts/run_pipeline.sh resume10 gate`. The global questions need your hand review
(P1.10) before `ragrouter freeze-global`; the run tells you when.

`ragrouter preflight` is also useful on its own: before any real run, it checks that vLLM
serves the configured model and window, that Qdrant answers from local disk, that the installed
LightRAG accepts every argument the graph pipeline passes, and that the embedder and spaCy load.

Then settle the lines still marked `DECIDE` in `configs/base.yaml`: judge model, GPU budget,
GPU hourly price. Chunk size (384 tokens, 48 overlap), top-k (5), LightRAG mode (hybrid), the
success definition (F1 ≥ 0.5 or answer contained) and the reference slice (100 MB) were decided
on 2026-11-23 and are marked `DECIDED`.

### Model (P0.2)

`cyankiwi/Qwen3-4B-Instruct-2507-AWQ-4bit`: a 4-bit build of Qwen3-4B-Instruct-2507 (Apache 2.0,
ungated, non-thinking only). It replaced the first choice, Qwen3-8B, which needs about 16 GB in
16-bit and does not leave room for a useful context window even in 4-bit on the 8 GB RTX 3070.

The server runs a **16k-token window**, not the 32k LightRAG's docs suggest. With the flags in
`ragrouter/serving/start_vllm.sh` (each one explained there), ecetesla4 reported:

| Item | Value |
|---|---|
| Weights | 3.28 GiB |
| Context cache | 29,696 tokens (8-bit), 1.81 full-length requests at once |
| CUDA graphs | off (`--enforce-eager`), which frees 0.87 GiB at some decode speed |

The context budgets are sized to fit: answers get at most 40,000 characters of context (about
10k tokens), and LightRAG's query context is capped at 10,000 tokens. A test checks both against
`llm.max_model_len`.

The model name appears in three places that must agree: `llm.model` in `configs/base.yaml`,
`ragrouter/serving/start_vllm.sh` and `docker-compose.yml` (a test checks this). Never change it
after indexing starts: every graph would need rebuilding.

Confirmed on ecetesla4 (2026-11-24): the model loads in vLLM and answers a chat request without
a `<think>` block. Still to confirm: one LightRAG extraction prompt fits and parses.

### Generation settings (P0.3)

Everything is in the `generation` block of `configs/base.yaml`: temperature, top-p, presence
penalty, the per-type output caps, the context cap and the system prompt. Every LLM call goes
through `ragrouter/serving/llm.py`, which sends all of them explicitly.

- **Thinking is off.** Qwen3 starts every reply with a `<think>` block unless told otherwise,
  which would fill the 64-token answer cap and corrupt LightRAG's entity and keyword parsing.
  `generation.chat_template_kwargs: {enable_thinking: false}` is sent with every request,
  including LightRAG's, the judge's and RAGAS's.
- **No server defaults.** vLLM is launched with `--generation-config vllm`, so the model
  repo's own `generation_config.json` never supplies a sampling value.
- **Judge on another server?** `chat_template_kwargs` only means something to vLLM. If the
  judge is served elsewhere, set `judge.chat_template_kwargs: {}`.
- **Deliberate exceptions.** Question generation (`question_gen`, temperature 0.7) is not on
  either answering route. `ragrouter/serving/bench.py` keeps its own token counts because they
  define the benchmark loads. `tests/test_generation_settings.py` fails if any other
  sampling value or system prompt is written into the code.

Still to do on the GPU node: run 20 to 30 questions of each type and a few extraction calls at
temperature 0, check for repetition loops and answers cut off at the cap, and confirm three
repeats give the same answers. Change `presence_penalty` only then, and only before indexing.

### Configs and runs (P0.6)

Every experiment is a YAML file that starts with `extends: base.yaml` and overrides only
what it varies. A command uses `configs/<command>.yaml` when it exists; pass
`--config FILE` to use another, and `--set key=value` for one-off overrides.

Every run writes to its own folder, `results/<experiment>_<time>_<commit>/`, which holds
the resolved config (`config.json`) and the environment (`env.json`). In an experiment
script: `run_dir = start_run(cfg, "e3")`. Try it with `python scripts/dummy_run.py`.

### Log schema (P0.7)

`QueryLog` in `ragrouter/logschema.py` is the one record written for every query: route,
timings, token counts per LLM call, retrieved IDs, answer. LLM calls are a list, so the
graph route's keyword-extraction call is counted separately from generation. Check a log:

```bash
python -m ragrouter.logschema results/<run>/queries.jsonl
```

### Cost model (P0.8)

Two formulas in `ragrouter/cost.py`. Query cost is token based (prompt and completion
tokens times a rate per 1,000). Indexing cost is GPU-seconds times the hourly price. The
token rates stay empty in `configs/base.yaml` until `ragrouter bench-llm` has measured
throughput; it prints the two rates to paste in. Until then dollar costs are null and
experiments compare tokens.

## Walking skeleton (P0.9)

One question in, one scored answer out, on both routes:

```bash
python -m tests.make_fixtures         # synthetic toy corpus under artifacts_toy/
python scripts/walking_skeleton.py    # builds both toy indexes; prints answer, F1 and log line per route
```

To use real data for the toy corpus instead of the fixtures:

```bash
ragrouter --config configs/toy.yaml prepare
ragrouter --config configs/toy.yaml build-corpus
ragrouter --config configs/toy.yaml verify
```

`python scripts/walking_skeleton.py --config configs/mock.yaml` (after
`ragrouter --config configs/mock.yaml prepare`) is the same flow with no services at all.

## The study, in order

```bash
ragrouter prepare                 # download samples to artifacts/raw/, normalise questions and gold documents
ragrouter build-corpus            # nested slices 10/30/100 MB, manifests, update sets, data card
ragrouter verify                  # nesting, gold documents present, no overlap, checksums
ragrouter gen-global              # candidates -> artifacts/normalized/global_candidates.txt; review by hand (P1.10)
ragrouter freeze-global           # add the reviewed questions; workloads are built on first use
ragrouter gen-update-questions    # questions answerable only from the E5 update documents
ragrouter bench-llm               # vLLM throughput; paste the two token rates into cost:

ragrouter e1 --slices 10          # week 3: both indexes at 10 MB (graph built 3 times)
ragrouter scale-gate              # projected hours for 30/100/500 MB against the GPU budget
ragrouter e1 --slices 10,30,100   # grows the graph 10 -> 30 -> 100 MB, cumulative cost per size
                                  # (--resume continues an interrupted graph build)
ragrouter e3                      # both routes, every question, reference slice: H1, H2 and the label table
ragrouter judge-export            # blinded pairs for the hand validation of the judge (P5.5)
ragrouter train-router            # labels; heuristic tuned and learned router selected on validation
ragrouter integration-test        # 50 mixed questions through every policy; all records must be complete (P4.10)
ragrouter e4                      # six policies x two workloads, offline and under load: H3
ragrouter e2                      # 1, 8, 32 clients; three policies
ragrouter e5                      # 10 MB: +1/5/10% incremental against full rebuild
ragrouter plots
ragrouter gpu-hours               # GPU time used so far, for the report appendix (P8.9)
```

`scripts/reproduce_small.sh` reruns all of the above on the 10 MB slice only, in separate
folders: the small-scale target of the reproducibility package (P8.8).

Stretch items are flags or config: `e1 --workers 1,2,4,8`, `e2 --clients 64,128`,
`e2 --open-loop`, `e2 --slice 10`, `e3 --slice 500 --splits test` then `e4 --slice 500`
(the 100 MB router applied to 500 MB), `ragas`. Add 500 to `data.slices_mb` only if the
gate allows. Leave-one-dataset-out results are in every `train-router` summary.

`ragrouter --config configs/mock.yaml <command>` runs any step offline with simulated
pipelines and synthetic fixtures. Mock numbers are invented and only show that the
plumbing works.

## How the plan's rules are enforced

- **One generator for both routes.** LightRAG is called with `only_need_context`; its context
  goes through the same prompt, temperature and output cap as the vector route.
- **Every LLM call is counted.** One client wraps the vLLM endpoint. LightRAG's calls are
  tagged extraction, merge or query-keywords; the query-time keyword call is its own entry
  in each log record's `llm_calls` and is included in latency and cost.
- **One log record per request**, validated against the schema on write, from the API and
  from every experiment.
- **Splits.** Train fits the classifiers. Validation tunes the heuristic, picks and
  calibrates the model and sets the threshold. Test is used for E3's tables, the router's
  final report and E4's workloads.
- **Every reported number has a spread**: mean and standard deviation over repeats for
  performance, 95% bootstrap intervals for quality.
- **E5 never touches the main indexes.** It works in scratch copies restored from a snapshot.

## Choices the plan left open

These are mine; each is worth a line in the methodology, and each is easy to change.

1. **Success definition (P6.2).** Short answers: F1 ≥ 0.5 or the gold answer contained in the
   output. Global: the judge did not prefer the other pipeline's answer.
2. **Learned-router threshold.** `auto` picks, on validation, the cheapest threshold whose
   projected F1 stays within 5% of always-graph — the proposal's first success criterion.
3. **Random control.** In E4 it sends the same share to LightRAG as the learned router does
   on that workload, chosen by a hash of the question.
4. **Global quality in E4** is the share of answers the judge did not rank below LightRAG's,
   reported separately from F1 rather than blended into one score.
5. **E4 offline numbers are replayed from E3**, which is exact at temperature 0. Only the
   online phase needs the GPU.
6. **HotpotQA gold documents are the supporting paragraphs.** Its distractor paragraphs go
   into the filler ahead of Wikipedia, as hard negatives.
7. **NQ and HotpotQA samples shrink automatically** until every gold document fits 90% of the
   smallest slice (P1.7). The MultiHop-RAG news corpus is several MB by itself, so expect
   fewer than 1,000 of each at 10 MB; `data_info.json` reports what was kept.
8. **Output cap by question type** (64 tokens factual, 400 global). The type only selects
   the cap and never reaches the router.
9. **Text features ignore casing and the question mark.** NQ is lowercase with no "?", so
   those would identify the dataset. BGE-small is uncased, so the embedding ignores casing too.
10. **LightRAG caches.** The extraction cache is on for resumability; the query cache is off
    so repeated questions under load are never free. Tokens are counted when a call is made
    and stored per batch, so resumed builds report their full cost. Calls made in a batch
    that was killed mid-way are the exception.
11. **Qdrant thresholds are lowered** so HNSW is built and used on the small slices as well.
12. **Token rates** come from two separate loads in `bench-llm` (prompt-heavy and
    output-heavy) at `cost.calibration_parallel` parallel requests, set to E4's client count.
    Rates measured at one request at a time would make every query look more expensive.
13. **Vector indexing has no GPU cost**, because the embedder runs on CPU. Its wall time is
    reported next to the zero.
14. **Committed data files.** `artifacts/` is never committed, so `build-corpus` writes
    copies of the manifests and the data card to `docs/data/`.
15. **Fixture slices keep their names but are tiny.** `python -m tests.make_fixtures` writes
    a slice called `1MB` that is a few kilobytes, so the skeleton's graph build takes minutes.

## Things to check early

- **Chunk counts.** The vector route counts tokens with BGE's tokenizer and LightRAG with its
  own, so the same size setting gives slightly different chunk counts. Compare after the
  10 MB build (P3.5).
- **Stage tagging** of LightRAG calls is a heuristic on prompt text. Confirm against the
  prompts of the release you pin.
- **spaCy entity counting** takes a few milliseconds, more than the plan's sub-millisecond
  target for features. `router.entity_counter: regex` is faster but sees no entities in
  lowercase questions. Measured routing time is reported in E4 either way.
- **p99 and routing.** When more than about 1% of a workload goes to LightRAG, an unloaded
  system's p99 is LightRAG's latency whatever the policy. A lower p99 for the learned router
  (success criterion 4) has to come from less queueing under load, so pick E4's client count
  where always-graph is near saturation.
- **Load tests over HTTP.** By default the harness calls the query service in-process. Set
  `service.url` to test the FastAPI app; then restart the app yourself between runs.

- **Raw data is a reduced sample.** `prepare` saves what it downloaded under `artifacts/raw/`
  with checksums. NQ pages are stored as the token window around the answer, not the full
  page. Every download is pinned to a Hugging Face commit (`data.revisions` in
  `configs/base.yaml`). On the first real `prepare` they are empty, so `prepare` uses each
  dataset's current commit and prints it: paste the four values into the config, quoted, and
  commit them, so every rerun reads identical upstream data. The commits used are recorded in
  `artifacts/raw/checksums.json`, `data_info.json` and the data card.

## Not in the code

The compute statement, GPU budget, limits statement, published-results table and gap
statement are writing tasks; `docs/REPORT_INPUTS.md` has templates and says which result
files feed them. LightRAG's storage backends at 100 MB (P3.6) are a decision to test:
alternatives go in `graph.init_kwargs`. Microsoft GraphRAG and the 1 GB slice are dropped,
as in the plan.
