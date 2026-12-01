# Changelog and task tracker

One entry per push, newest first. Every entry says which plan tasks it touches, which
problems it fixes, what was verified and what is still open. The tracker below is updated in
the same push, so it always shows where the project stands against the implementation plan.

**How to add an entry**

1. Copy the template at the bottom to the top of "Pushes".
2. Fill it in before committing. Write "pending" for the commit until you push, then
   replace it with the short hash (`git log -1 --format=%h`) in the next push.
3. Update the tracker rows the push changes.

Status words in the tracker:

- **Done**: the plan's "done when" check has passed.
- **Code ready**: written and passing offline tests, but not yet run on the real services
  (GPU, vLLM, Qdrant, LightRAG, datasets).
- **Partial**: some of the task exists.
- **Not started**

## Tracker

### Phase 0

| Task | Status | What is left |
|---|---|---|
| P0.1 GPU | Partial | ecetesla4, RTX 3070 8 GB, recorded in `compute:` and the README. GPU-hours available still to fill |
| P0.2 Model | Done | Qwen3-4B-Instruct-2507 (4-bit AWQ) on ecetesla4. Loads, answers, and passes the extraction check (2026-11-24) |
| P0.3 Generation settings | Code ready | Team agrees the `generation` block; temperature-0 check on the GPU (README, P0.3) |
| P0.4 Repo and environment | Done | Fresh install and tests pass on ecetesla4 (2026-11-25); `pip_freeze.txt` saved by the session; commit it as `requirements.lock` |
| P0.5 Services | Done | vLLM and Qdrant without Docker, localhost only |
| P0.6 Config system | Done | — |
| P0.7 Log schema | Done | — |
| P0.8 Cost model | Code ready | GPU hourly price; token rates from `ragrouter bench-llm` |
| P0.9 Walking skeleton | Done | Passed on ecetesla4, 2026-11-25 |
| P0.10 Artefact locations | Code ready | Shared disk and symlink on the GPU node |
| P0.11 Compute statement | Partial | Drafted in `docs/REPORT_INPUTS.md`; GPU-hours still missing |
| P0.12 GPU-hour budget | Not started | Template in `docs/REPORT_INPUTS.md` |
| P0.13 Scale gate | Done | Reference slice 10 MB (2026-11-27): the 10 MB graph took about 42 h; deadline 2026-12-03. 30 MB build for E1 only, as far as it gets |
| P0.14 Limits statement | Not started | Template in `docs/REPORT_INPUTS.md` |
| P0.15 Published results table | Partial | Table in `docs/REPORT_INPUTS.md`, every number checked twice. Add page numbers for [4] and [7] |
| P0.16 Gap statement | Partial | Draft in `docs/REPORT_INPUTS.md`; team to edit. Newer routing papers found (EA-GraphRAG, RAGRouter-Bench): read in full and decide whether to cite |

### Phases 1 to 8

| Phase | Status | Notes |
|---|---|---|
| P1 Corpus and questions | Code ready (run: `run_pipeline.sh data global`) | `prepare`, `build-corpus`, `verify`, `gen-global`, `freeze-global`; never run on real downloads. Dataset commits pinned through `data.revisions`: fill them in on the first real `prepare` |
| P2 Vector pipeline | Code ready | Never run against Qdrant |
| P3 LightRAG pipeline | Code ready | Never run; version-sensitive lines are marked `# API:`. P3.6 storage decision open |
| P4 Serving and API | Code ready | P4.2 `bench-llm` and P4.10 `integration-test` need the GPU |
| P5 Evaluation and load | Code ready | RAGAS never run; judge validation (P5.5) is hand work |
| P6 Routers | Code ready | Needs labels from E3 |
| P7 Experiments E1 to E5 | Code ready | Mock runs only |
| P8 Report and package | Partial | `reproduce_small.sh` and `gpu-hours` exist; writing tasks not started |

### Week 1 decisions

| Decision | Status |
|---|---|
| GPU and hours | **Decided 2026-11-24:** ecetesla4 (RTX 3070, 8 GB). Hours still open |
| Model | **Revised 2026-11-24:** `cyankiwi/Qwen3-4B-Instruct-2507-AWQ-4bit`, 16k window (Qwen3-8B does not fit 8 GB) |
| Chunk size and overlap | **Decided 2026-11-23:** 384 tokens, 48 overlap |
| Top-k and LightRAG query mode | **Decided 2026-11-23:** top-k 5, hybrid mode |
| Definition of success (P6.2) | **Decided 2026-11-23:** F1 ≥ 0.5 or gold answer contained; global: the judge did not prefer the other route |
| Judge model | Open (default: reuse the generator, which means it judges its own answers) |
| Reference slice | **Revised 2026-11-27:** 10 MB, because of the deadline |

## Pushes

### pending — E2 and E4 resume across 2-hour jobs

- **Date:** 2026-11-30
- **Branch:** `staging` (same code on both branches)
- **Plan tasks:** E2, E4

**Problem.** v1's E4 started at 00:17 UTC on Dec 1 and was stopped at the 2-hour limit with nothing
saved. Its online part is 2 workloads x 4 deployable policies (+ random) x 3 repeats of a load run
of about 5 minutes (60 s warm-up, 180 s measured, restart), and E2 is 27 such runs: neither fits in
one job, so both would have restarted from zero every turn.

**Fix.** `LoadCheckpoint` (in `experiments/common.py`) saves each finished load run's result to
`results/partial_<e2|e4>_<slice>_<key>/runs.jsonl`; a rerun with the same settings continues in the
same run folder and measures only what is missing. Before each run it checks `RAGROUTER_DEADLINE`
and pauses (exit 75) if 1.3x the longest run so far would not fit. The key covers every setting
that affects the measurements (policies, clients, repeats, warm-up, duration, and for E4 the E3 run),
so changed settings start a fresh checkpoint. E4's offline part (replay from E3) is recomputed each
time: seconds, deterministic. The service is built only when a load run is still to do. Each load
run restarts the service as before, so repeats stay independent.

| File | Change |
|---|---|
| `ragrouter/experiments/common.py` | `LoadCheckpoint` |
| `ragrouter/experiments/e2.py` | load runs checkpointed, deadline check |
| `ragrouter/experiments/e4.py` | online load runs checkpointed, deadline check |
| `tests/test_load_resume.py` | new: E2 and E4 pause and resume without measuring anything twice |

**Verified:** 57 tests pass offline on v2.

### a884955 — Fix: `e3-judge` failed with KeyError 'experiments'

- **Date:** 2026-11-30
- **Branch:** `staging` (same code on both branches)
- **Plan tasks:** E3

**Problem.** The first judge jobs on nebula21 (22:51 and 22:52 UTC) judged all 78 global questions,
then failed while recomputing the tables: `ragrouter e3-judge` loaded `configs/base.yaml`, which has no
`experiments` block (that lives in `configs/e3.yaml`). The offline test passed because its config
carried that block. No verdict was lost: all 78 per run are in `verdicts.jsonl` and are reused.

**Fix.** `e3-judge` uses E3's config file. `judge_pending` recomputes each run's tables with the
settings stored in that run's own `config.json`, and no longer needs `experiments` at all. The test now
runs `judge_pending` on a config without `experiments`, and a CLI dry run confirmed `e3-judge` gets
`experiments.e3` (concurrency 16, bootstrap 1000).

| File | Change |
|---|---|
| `ragrouter/cli.py` | `e3-judge` reads `configs/e3.yaml` |
| `ragrouter/experiments/e3.py` | tables from the run's stored config; safe concurrency fallback |
| `tests/test_e3_judge.py` | judges with a config that has no `experiments` block |

**Verified:** 54 tests pass offline on v2. **Open:** rerun the two `judge` lines.

### 66d1c68 — Local judge: gpt-oss-20b in its own job, after E3

- **Date:** 2026-11-30
- **Branch:** `staging` (same code on both branches; the job scripts are on `v2-nebula`)
- **Plan tasks:** P5.3, E3, P6.1, E4

**Why.** The free Gemini key gave 404 for 2.5 Flash (closed to new keys) and 503 for 3.8 Flash, and a
paid key was not an option. The judge is now `openai/gpt-oss-20b`, a different model family from the
Qwen generators, served by vLLM on nebula21. v1 and v2 are judged by the same model with the same
settings, with no rate limits and no outside service.

**How.** The GPU holds one model at a time, so judging moved out of the E3 job:
- With `judge.deferred: true`, E3 answers every question and writes its tables, but marks the run
  `"judge": "pending"` and leaves the global questions unjudged.
- `ragrouter e3-judge` (phase `judge`) judges every pending E3 run, all slices, then rewrites
  `answers.jsonl`, `judge_pairs.jsonl` and `summary.json`. Verdicts are saved one by one in
  `verdicts.jsonl`, so a stopped job loses nothing. It checks that the server really serves the judge
  model, and exits 75 (stays in the job list) while an E3 run is still answering.
- `nebula_job.sh`: a job with only `judge`/`judgecheck` phases starts `start_vllm.sh` with `JUDGE=1`,
  which serves gpt-oss-20b (this branch's script, also for v1 jobs).
- `train-router` and E4 exit 75 while their slice's E3 is still answering or not yet judged, instead
  of failing or building labels without verdicts, so their job-list line waits its turn.
- `e3 --rescore` keeps the run's judge marker. Without `judge.deferred` (or in mock mode) E3 still
  judges inline, as before; the Gemini settings (key file, dropped parameters) remain available.

| File | Change |
|---|---|
| `ragrouter/experiments/e3.py` | deferred judging, `judge_pending`, shared `judge_items` |
| `ragrouter/experiments/common.py` | `load_e3_answers` refuses an unjudged run (exit 75) |
| `ragrouter/cli.py` | `e3-judge` |
| `configs/base.yaml` | `judge`: gpt-oss-20b on localhost, `deferred`, `reasoning_effort: low`, concurrency 32 |
| `ragrouter/serving/start_vllm.sh` (v2) | `JUDGE=1` mode |
| `scripts/nebula_job.sh` (v2) | judge jobs serve the judge model |
| `scripts/run_pipeline.sh` | phases `judge`, `judgecheck` |
| `scripts/judge_check.py` | local servers: shows what is served, fails if it is not the judge |
| `tests/test_e3_judge.py` | new: deferred flow, waiting for a paused E3, wrong model, inline judging |

**Verified:** full test suite passes offline (54 tests on v2; staging's suite plus the new tests).
**Open:** download gpt-oss-20b on nebula21; a `judgecheck` job.

### d940302, c59133b — Gemini as the external judge for E3 (replaced by the next entry)

- **Date:** 2026-11-30
- **Branch:** `staging` (same code on both branches)
- **Plan tasks:** P5.3, E3

**Why.** With an empty `judge` block the generator (Qwen3) would judge its own answers. The judge is
now Gemini through Google's OpenAI-compatible endpoint, so both versions are judged by the same
external model and their win rates can be compared.

**What changed.**
- `llm_kwargs` reads the key from `judge.api_key_file` (`~/.judge_api_key`, mode 600, never in the
  repo), leaves out the settings in `judge.drop_params` (`seed`, `presence_penalty`), passes
  `judge.extra_body` (`reasoning_effort: none`, so hidden thinking does not use up `max_tokens`) and
  sets the client's `max_retries`. A setting set to `None` is no longer sent.
- E3 judges with its own semaphore (`judge.concurrency`, 4) instead of the answering concurrency,
  retries a failed judge call after 30, 60, 120, 240 and 480 s on top of the client's retries, and
  saves each verdict to `verdicts.jsonl` in the checkpoint folder. A pause or an API outage during
  judging loses nothing: the next run judges only the questions that are left.
- RAGAS faithfulness uses the same judge settings (dropped parameters, extra body, retries).
- `scripts/judge_check.py`: shows the endpoint and model, whether the key is set (never the key), lists
  the available Gemini models with `--list`, and runs one real `judge_pair` on a weak and a detailed
  answer. Exit 0 when the detailed answer wins.

| File | Change |
|---|---|
| `ragrouter/serving/llm.py` | `api_key_file`, `drop_params`, `extra_body`, `max_retries`; `None` settings not sent |
| `ragrouter/experiments/e3.py` | judge semaphore, retries, verdict checkpoint |
| `ragrouter/eval/ragas_eval.py` | judge settings passed through |
| `configs/base.yaml` | `judge` block for `gemini-3.8-flash` (2.5 Flash returns 404 for new keys), `reasoning_effort: low`, `max_tokens` 4096 |
| `scripts/judge_check.py` | new |
| `tests/test_generation_settings.py` | key file and dropped parameters |

**Verified:** the two judge tests run by hand (pytest is not on the Mac VM); the full suite runs on
nebula21 with `python -m pytest -q`.
**Verified on nebula21:** the key works and lists the models; `gemini-2.5-flash` answers 404 (closed to new
keys), hence 3.8 Flash. `judge_check.py --model/--effort` tries other settings without editing the config.
An empty or missing key file now stops with a clear message.
**Open:** a passing `judge_check.py` run; Gemini's free tier has low daily limits
(E3 makes 6 calls per global test question), so a billed key is safer.

### 5cccb75 — Cost rates from a benchmark on the same GPU; setup and serving results

- **Date:** 2026-11-30
- **Branch:** `staging` (same code on both branches)
- **Plan tasks:** P0.8, P4.2, E1

**Cost rates.** The benchmark from Nov 25 (v1, RTX 3070) gave $0.000066 per 1,000 prompt tokens and
$0.000715 per 1,000 completion tokens at 8 parallel requests and $1 per GPU-hour, but the rates were
never copied into the config, so E3 and E4 would have reported tokens only. Both versions' experiments
now run on nebula21, so the 3070 rates don't apply. `calibrate()` (called by E3 and E4) fills empty
rates from the newest `bench-llm` run for the same model on the same GPU, and never from other
hardware. Each version runs `bench` on nebula21 before its E3.

**Results added to `docs/results/README.md`:** the data card per slice; the vector index against the
graph at 10 MB (vector 361 to 403 s on ecetesla4 and 204 to 219 s on nebula21, against 33.4 h and
6.6 h for the graph: about 110x to 310x); v1's throughput table (prefill flat at about 4,200 tokens/s,
generation 51 -> 1,310 tokens/s from 1 to 64 requests); a pointer to `REPORT_INPUTS.md` for the
literature comparison.

| File | Change |
|---|---|
| `ragrouter/experiments/common.py` | `calibrate()` |
| `tests/test_calibrate.py` | New: same model and GPU only |
| `docs/results/README.md` | Setup and serving section |
| `CHANGELOG.md` | This entry |

### pending — Results folder: build cost and analysis per corpus size

- **Date:** 2026-11-30
- **Branch:** `staging` (same files on both branches)

`docs/results/` holds one page per version: v1 (Qwen3-4B, built on ecetesla4) and v2 (Qwen3-30B-A3B,
nebula21). Each has the build cost per size step (text, GPU hours, h per MB, tokens, calls, tokens per
KB), graph sizes, an analysis, and every change with its measured effect. `README.md` compares both.
Numbers come from `scripts/results_summary.py`, which reads the build records (`progress.jsonl` and
the copies kept in `results/`) and assigns each batch to the smallest slice containing its documents.
Headlines: v1 to 50 MB took 97.2 GPU-hours and 442.2 M tokens, graph 406,274 nodes and 445,198 edges;
v2 at 10 MB took 6.6 GPU-hours and 98.2 M tokens, with 25% more nodes and 51% more edges than v1.

| File | Change |
|---|---|
| `docs/results/README.md`, `v1_ecetesla4.md`, `v2_nebula21.md` | New |
| `.gitignore` | `!docs/results/`: `results*/` hid the folder |
| `scripts/results_summary.py` | New (copied from `v2-nebula`) |
| `CHANGELOG.md` | This entry |

### pending — 100 MB within the quota: extraction cache off for index100; guard margin grows with the graph

- **Date:** 2026-11-30
- **Branch:** `staging`

**v1's 100 MB plan within the 20 GB quota** (sizes measured 12:20 Nov 30): the 50 MB graph folder
holds the extraction cache (1.9 GB, its largest file), the relation and entity vector files
(1.5 and 1.4 GB), the graph (0.43 GB) and about 0.4 GB more; the disk compresses them to about 3.5 GB.
At 100 MB the folder would be about 7 GB with the cache, about 4 to 4.5 GB without it.

- `index100` deletes the extraction cache once it has moved the 50 MB graph, and builds with
  `graph.extract_cache=false`. With crash-safe saves a crash costs at most one batch, so the cache
  isn't needed.
- `graph.min_free_gb` 4 -> 1. The guard now adds room for one more copy of the graph's largest file,
  which a crash-safe save briefly writes, so the margin grows with the graph.
- Before `index100`: copy the 10 and 50 MB graphs to nebula21 (group16), so the 50 MB graph survives
  being grown in place and the local 10 MB graph can go after v1's 10 MB experiments.

| File | Change |
|---|---|
| `ragrouter/pipelines/graph/pipeline.py` | `largest_file_gb`; guard margin; `graph.extract_cache` |
| `configs/base.yaml` | `min_free_gb: 1`, `extract_cache: true` |
| `scripts/run_pipeline.sh` | `index100`: cache deleted, built with it off |
| `tests/test_graph_persist.py` | Guard keeps room for a 2.5 GB temporary copy |
| `CHANGELOG.md` | Hash for fca028a; this entry |

### fca028a — Crash-safe saves; shared guards and E3 checkpoints; 100 MB phase

- **Date:** 2026-11-30
- **Branch:** `staging` (v1). The same code is on `v2-nebula`.
- **Plan tasks:** P3.9, E1, E3

**Why.** Two graphs were corrupted by saves cut short: v1's 40 MB graph when the disk quota filled
(Nov 29), and v2's 30 MB graph when a job hit the 2-hour limit (Nov 30). LightRAG overwrites each
store in place, so an interrupted write leaves a truncated or empty file. Plan from here (team,
Nov 30): both versions to 50 MB with all experiments, then v1 to 100 MB and v2 to 70 MB (100 if
time allows), so every remaining build must survive interruptions.

**Crash-safe saves.** `make_saves_atomic()` wraps LightRAG's JSON stores (`json_kv_impl`,
`json_doc_status_impl`), the NetworkX graph and nano-vectordb so each writes `<file>.tmp` and then
renames it over the old file. A save cut short leaves the previous complete file. `ragrouter
preflight` has a new `saves` check that fails if the installed LightRAG doesn't take the patch.

**Document-status record saved last.** LightRAG's record of processed documents is held back for
the whole batch, then written after every other store. If the batch fails or a save is cut short,
the record is still the old one, so the batch's documents are processed again on resume rather
than marked done while missing from the graph.

**Both guards in both branches.** The disk guard (v1) and the time budget (v2) are now in one
`pipeline.py`, used by both: v1 sets no deadline, v2 sets `graph.home_quota_gb: 100` and
`min_free_gb: 10`. E3's checkpoints (v2) are in v1 too, so a crash during E3 loses at most one chunk.

**v1 only.** `min_free_gb` 3 -> 4, because a crash-safe save briefly needs room for one more copy of
the largest store (about 1.6 GB at 50 MB). New phase `index100` grows the 50 MB graph to 100 MB in
place, keeping its record in `results/graph50_progress.jsonl`. Run it only after E3 at 50 MB.

| File | Change |
|---|---|
| `ragrouter/pipelines/graph/pipeline.py` | Crash-safe saves, status saved last, deadline, disk guard |
| `ragrouter/preflight.py` | `saves` check |
| `ragrouter/experiments/e3.py` | Checkpoints and resume |
| `configs/base.yaml` | `min_free_gb: 4` |
| `scripts/run_pipeline.sh` | `index100` |
| `tests/test_graph_persist.py`, `tests/test_e3_resume.py` | Atomic write, save order, failed batch, quota, E3 resume |
| `CHANGELOG.md` | Hash for e277d82; this entry |

**Verified offline:** 20 tests across the graph build, E3 resume, preflight and generation settings.

### e277d82 — Disk quota filled: 40 MB graph lost and rebuilt; quota guard; 50 MB grows in place

- **Date:** 2026-11-29
- **Branch:** `staging` (v1, ecetesla4)
- **Plan tasks:** P3.9, E1

**What happened.** The 30 MB graph finished at about 14:22 Nov 28 (215 batches, 1,527 min for the
`index30` phase). The 40 MB step, started from a copy of it, ran at about 72 minutes per batch of
about 900 KB (1.3 h per MB, the same as at 30 MB). At about 03:13 Nov 29, 9 of its 11 batches done,
the 20 GB home quota filled: `OSError: [Errno 122] Disk quota exceeded` while recording batch 225.

| Use of the 20 GB quota | Size |
|---|---|
| vLLM environment | 6.4 GB |
| Hugging Face cache (incl. an unused Qwen3-0.6B, 1.5 GB) | 5.5 GB |
| Graphs: 10 / 30 / 40 MB | 0.7 / 2.2 / 2.9 GB |
| Project environment | 1.5 GB |

**Damage.** The save before it had been cut short: `graph_chunk_entity_relation.graphml` in the 40 MB
folder ended mid-file (XML parse error at line 2,023,036). The 11 JSON stores were intact. The plan
was to keep the 1.6 GB extraction cache and replay the 9 batches from it. But the quota was so full
that creating the folder to hold it failed, the next command deleted the broken folder, and the
cache and the 40 MB cost record were lost with it. About 11 hours of GPU work are redone.

**Recovery (09:35 Nov 29).** The intact 30 MB graph (256,531 nodes) was moved to become the 40 MB
starting point, and its record saved as `results/graph30_progress.jsonl` (E1's 30 MB point is also
in the `index30` results folder). The unused Qwen3-0.6B and `~/v2-data.tar.gz` were deleted: 16 of
20 GB used. Slice checksums checked unchanged. `index40` restarted: all 11 batches, about 14 hours,
due about 23:30 Nov 29. E1's 40 MB cost comes from this one complete build.

**Fixes**

- **Quota guard:** before each batch the graph build checks `du ~` against `graph.home_quota_gb`
  (20) and stops cleanly, with exit code 75, if less than `graph.min_free_gb` (3) would be left.
  Finished batches are already saved, so free space and rerun the same phase.
- **`index50` grows in place:** it saves the 40 MB record to `results/graph40_progress.jsonl` and
  moves the finished 40 MB graph to 50 MB rather than copying it, since two copies don't fit. v1's
  E3 then runs at 10 MB and 50 MB.
- **Waiter:** the overnight command that was to start `slice50 index50` matched its own command
  line in `pgrep` and never started. It did no harm. Anchor the pattern so it matches only the run:
  `pgrep -u $USER -f "^bash scripts/run_pipeline.sh"`.

| File | Change |
|---|---|
| `ragrouter/pipelines/graph/pipeline.py` | `check_disk` before each batch |
| `configs/base.yaml` | `graph.home_quota_gb: 20`, `graph.min_free_gb: 3` |
| `scripts/run_pipeline.sh` | `index50` moves the 40 MB graph and keeps its record |
| `tests/test_graph_persist.py` | Quota guard test |
| `CHANGELOG.md` | Hash for 853f579; this entry |

**Verified offline:** the guard stops at 18.5 of 20 GB, continues at 15 GB, and does nothing without
a quota; the persistence tests pass.

### 853f579 — 50 MB step prepared; note on one interrupted batch

- **Date:** 2026-11-27
- **Branch:** `staging`
- **Plan tasks:** P3.7, E1

**Interrupted once (12:55 Nov 27).** The build was stopped by Ctrl+C in the middle of merging
`wiki-1175`. LightRAG saved its stores on shutdown, so on resume it finished the last 5
documents of that batch and went on. `wiki-1175` was partly merged before the stop and merged
again after it, so some of its entity descriptions may appear twice: one document of about
11,000, too small to affect results. To leave a tmux session running, detach with Ctrl+B, then D.

**Added: an optional 50 MB step (team, Nov 27).** With builds at about 1.3 h per MB, 40 MB
should finish around Nov 29 morning, leaving time to grow the graph once more if the team
wants a third size for E3. Three new phases, run after 40 MB finishes:
`bash scripts/run_pipeline.sh slice50 trim30 index50`.

- `slice50` builds the 50 MB slice and stops if the 10, 30 or 40 MB slice file changed. Slices
  are cut from the largest size (100 MB) and the smallest, so adding 50 leaves the rest alone.
- `trim30` deletes the 30 MB graph except `progress.jsonl`, once that graph is finished and E1
  has a results folder. Each graph copy is several GB against the ~20 GB home quota.
- `index50` copies the finished 40 MB graph and grows it to 50 MB (about 13 h).

E3 then runs at 10 MB and the largest graph that finished (40 or 50 MB).

**Files changed**

| File | Change |
|---|---|
| `scripts/run_pipeline.sh` | Phases `slice50`, `trim30`, `index50` |
| `configs/base.yaml` | `data.slices_mb` gains 50 |
| `CHANGELOG.md` | Hash for f4eff3b; this entry |

**Verified:** script syntax; slice code reads only the largest and smallest sizes. Not run yet.

### f4eff3b — Once-per-batch saving measured: builds about 2.6 times faster

- **Date:** 2026-11-27
- **Branch:** `staging`
- **Plan tasks:** E1, P3.9

**Verified on ecetesla4 (Nov 27):** lightrag-hku calls `_insert_done` after each file
(`lightrag.py` line 2181), so the fix applies. Build restarted on the new code at about 11:20.

**Result: about 2.6 times faster.** `nvidia-smi` at 11:54 showed one idle stretch of about 22 s
(the once-per-batch save), then 44 readings in a row at 100%. Batch times after the restart:

| Batch time (min) | Text added (KB) |
|---|---|
| 12.4 | 190 |
| 11.2 | 116 |
| 13.3 | 169 |

Together 475 KB in 36.9 minutes, about **1.3 h per MB** (3.4 h before the fix, 3.3 h for the
10 MB build). Most of the old build time was LightRAG saving the graph, not the LLM. E1 reports
the 10 MB build time as measured, says it included per-document saves, and keeps tokens as the
main scaling measure, since tokens don't depend on how the stores are saved.

**New projected finish:** 30 MB around Nov 28 morning, 40 MB around Nov 29 morning, about two
days earlier than planned.

**Files changed**

| File | Change |
|---|---|
| `CHANGELOG.md` | Hash for 8c38aa3; this entry |

### 8c38aa3 — Graph saved once per batch; first speed measurement on the faster settings

(Pushed in two commits: f4b17d3 for the measurement, 8c38aa3 for the fix.)

- **Date:** 2026-11-27
- **Branch:** `staging`
- **Plan tasks:** E1, P3.9

**What changed on the server.** vLLM was restarted at about 02:08 Nov 27 with CUDA graphs and
prefix caching (`VLLM_CUDAGRAPHS=1 VLLM_PREFIX_CACHING=1`). Context cache is 25,600 tokens
(29,696 in eager mode), which still fits a full 16,384-token request. The 30 MB build resumed
from its last saved batch. An SSH drop at 02:22 did not affect it (it runs in tmux).

**Result (11:09 Nov 27):** 104 batches recorded, 18 of them beyond the 10 MB graph. The last 8
batches:

| Batch time (min) | Text added (KB) |
|---|---|
| 35.3 | 270 |
| 29.1 | 141 |
| 31.3 | 170 |
| 30.9 | 147 |
| 29.4 | 123 |
| 31.2 | 101 |
| 29.4 | 80 |
| 34.6 | 191 |

Together: 1,223 KB in 251 minutes, about **3.4 h per MB**. The 10 MB build was 3.3 h per MB.
So no measurable speed-up per MB. Two things changed at once, so the settings may still help:
the new batches carry about 150 KB each (10 MB averaged about 116 KB), and the graph is larger
(about 110,000 nodes), so merging and saving it take longer after every document. E1 records
this part of the build with its server mode.

**Projected finish at about 3.4 h per MB:** 30 MB around Nov 29 evening, 40 MB around Dec 1
morning. This matches the deadline plan, with about four days left for E3 and the rest.

**Found: the GPU was idle about 45% of the time.** `nvidia-smi` every 2 s for about 2.5 minutes
(11:14 Nov 27): 32 of 71 readings at 0%, in stretches of 15 to 25 s, the rest at 100%. LightRAG
calls `_insert_done` after every document, which rewrites the whole graph (about 110,000 nodes)
and every store to the network drive. That is 50 full saves per batch, each slower as the graph
grows.

**Fixed: stores saved once per batch.** `GraphPipeline._ainsert_batch` makes `_insert_done` a
no-op during `ainsert`, puts the real method back, and calls it once when the batch ends, just
before the batch goes into `progress.jsonl`. The graph is the same; only the time of the write
changes, so P3.7 consistency holds. Side effect: the stores on disk and `progress.jsonl` now move
together, so a batch killed midway is redone whole on resume (at most one batch of LLM calls
repeated). `graph.persist_per_batch: false` brings back LightRAG's own behaviour.

**Files changed**

| File | Change |
|---|---|
| `ragrouter/pipelines/graph/pipeline.py` | `_ainsert_batch`: one save per batch |
| `configs/base.yaml` | `graph.persist_per_batch: true` |
| `tests/test_graph_persist.py` | New: one save per batch, method restored after an error, option off |
| `CHANGELOG.md` | Hash for 1103204; this entry |

**Verified:** the three new tests pass offline.

**Not verified yet (at push):** the speed-up on ecetesla4. Measured in the next entry.

### 1103204 — Indexing speed options; 40 MB slice and 30 MB build started

- **Date:** 2026-11-27
- **Branch:** `staging`
- **Plan tasks:** P1.6, P3.9, E1

**Result: `slice40` passed** on ecetesla4 (Nov 27, 01:51). The 10 and 30 MB slice files are
unchanged, so the 10 MB graph still matches its data.

| Slice | Documents |
|---|---|
| 10 MB | 4,282 |
| 30 MB | 10,731 |
| 40 MB | 11,250 |
| 100 MB | 18,372 |

Questions: 531 single-hop and 2,786 multi-hop. The global questions come later, at
`freeze-global`. `index30` started at 01:51 from a copy of the 10 MB graph and is running
(run `e1_20261127-015208_b7dc041`).

The documents added above 10 MB are mostly long Wikipedia articles, up to 36 chunks each. The
10 MB documents had 1 to 3. Each chunk is full and yields more entities, so the cost per MB may
differ from the 3.3 h measured at 10 MB.

**Added: a second speed option for graph builds.** `VLLM_PREFIX_CACHING=1 bash
ragrouter/serving/start_vllm.sh` lets vLLM reuse the shared start of prompts between calls.
Every LightRAG extraction call begins with the same long instructions, so this saves prefill
work. Use it for builds only: in E2 to E4 it would make repeated questions faster on each repeat.

**Both options keep the graph consistent.** `VLLM_PREFIX_CACHING` and `VLLM_CUDAGRAPHS` change
only how fast the server runs, not what the model extracts. Turning off the gleaning pass would
change the graph, so it stays on.

**Plan:** test both options on the running 30 MB build on Nov 27, after a baseline of batches in
eager mode. Stop the build, restart vLLM with both options, and resume the build, which continues
from its last saved batch. If CUDA graphs don't fit in memory, restart with prefix caching only.
E1 then reports tokens as its main scaling measure, and gives build times with the server mode
for each part of the build.

**Files changed**

| File | Change |
|---|---|
| `ragrouter/serving/start_vllm.sh` | `VLLM_PREFIX_CACHING=1` option; prints the server mode at start |
| `CHANGELOG.md` | Hash for b7dc041; this entry |

**Verified:** all four combinations of the two options produce the right vLLM flags (dry run).

**Not verified:** on ecetesla4, whether CUDA graphs leave a 16k window, and the real speed-up.

### b7dc041 — Deadline plan: 10 MB reference slice; graph grown to 40 MB

- **Date:** 2026-11-27
- **Branch:** `staging`
- **Plan tasks:** P0.13 (scale gate decided), P3.7, P6.1, E1 to E5

**Why.** The project is due 2026-12-05 (moved from 2026-11-30, then 2026-12-03). The first 10 MB
graph build took 33.4 hours of build time on the RTX 3070:

| Measure | Value |
|---|---|
| Slice | 4,282 documents in 86 batches of 50 |
| Time per batch | About 23 minutes on average (28 to 30 minutes for the last batches) |
| Generated tokens | About 73 per second (late batches) |

At that speed, growing the graph to 30 MB takes about 67 more hours (2.8 days). A 30 MB build
from scratch would take about 100 hours, and 100 MB far longer.

**Decisions**

1. **The study runs on the 10 MB slice.** `data.reference_slice_mb` changes from 100 to 10.
   E2, E3, E4 and the router labels all read it.
2. **The extraction settings stay as built.** The proposed `entity_extract_max_gleaning: 0` is
   withdrawn: the 10 MB graph used 1, and there is no time to rebuild.
3. **E1 keeps the graph build cost at 10 MB as measured.** After the GPU experiments, a 30 MB
   graph build runs on top of the 10 MB graph with the same settings, started as early as
   possible, and E3 then runs at 10 and 30 MB. Its
   checkpoints give measured cost per MB even if it doesn't finish. The vector index is built
   at 10, 30 and 100 MB, which is cheap and runs on CPU.
4. **Cut:** E5 (first to cut, per the plan), RAGAS faithfulness, the stretch goals, and graph
   builds above 10 MB.
5. **The judge reuses Qwen3-4B** unless an API key is available. Answers are judged in both
   orders (P5.4), and self-preference bias is stated as a limitation.

**Added.** `scripts/run_pipeline.sh` now has phases for the rest of the study: `e3`, `routers`,
`integration`, `e4`, `e2`, `plots` and `vecscale` (vector index at 30 and 100 MB, run last
because it is CPU-bound). `index30` grows the graph from a copy of the finished 10 MB graph to
30 MB with the same settings. Rerunning it continues after an interrupt, and stopping it early
still leaves the cost per MB measured in `progress.jsonl`. The CUDA-graph option in `start_vllm.sh` (`VLLM_CUDAGRAPHS=1`) stays
opt-in. It is worth testing only if it shortens E3; otherwise keep eager mode for every
measurement.

**Files changed**

| File | Change |
|---|---|
| `configs/base.yaml` | `reference_slice_mb: 10`; gleaning kept at 1 with the reason; `slices_mb` adds 40 |
| `scripts/run_pipeline.sh` | Phases `e3`, `routers`, `integration`, `e4`, `e2`, `plots`, `vecscale`, `index30`, `slice40`, `index40` |
| `.gitignore` | Local report exports |
| `ragrouter/serving/start_vllm.sh` | `VLLM_CUDAGRAPHS=1` option (opt-in) |
| `CHANGELOG.md` | Hash for 70a3cfe; this entry |

**Verified:**
- 14 launcher and preflight tests pass.
- Script syntax.

**40 MB (team decision, 2026-11-27).** The graph grows 10 → 30 → 40 MB with the same settings,
done around Dec 1 at the measured 3.3 h per MB. E3 then runs at 10 and 40 MB, and E1 gets graph
cost at 10, 30 and 40 MB.

- **A 40 MB slice is added** (`data.slices_mb: [10, 30, 40, 100]`). The slices are nested, and
  the filler order depends only on the largest size, so the 10, 30 and 100 MB slices don't change.
- **New phases:**
  - `slice40` builds the 40 MB slice and stops if the 10 or 30 MB file's checksum changed;
  - `index40` copies the finished 30 MB graph and resumes into 40 MB, refusing to start until
    every 30 MB document is indexed;
  - `vecscale` now includes 40 MB.

  The whole chain: `bash scripts/run_pipeline.sh slice40 index30 index40`.
- **Disk:** the 40 MB graph is about 4.8 GB. Delete the 30 MB copy once 40 MB is done, unless
  more space is granted.

**Also in this push:**
- `.gitignore` ignores local exports of the project status report (`*Project_Status_Report*`).
- A PDF copy of the report was saved outside the repo, on the Desktop.

**Result of the first full run** (`~/gpu_reports/run_20261125_152719`, ecetesla4, commit 70a3cfe):

| Phase | Result | Time |
|---|---|---|
| `setup` | PASS: install, tests, services, preflight, extraction, walking skeleton | 9.3 min |
| `bench` | PASS | 9.9 min |
| `data` | PASS: 10/30/100 MB slices built and verified | 1.1 min |
| `global` | PASS: candidates written for review | 2.3 min |
| `index10` | PASS | 33.8 h |
| `gate` | PASS | |

The 10 MB graph in numbers:

| Measure | Value |
|---|---|
| Build time | 120,364 s (33.4 h) |
| LLM tokens | 91,391,367 |
| Graph | 79,975 entities, 84,552 relations, 1,192.8 MB |
| Results | `results/e1_20261125-155003_70a3cfe/` |

Scale gate, with a 66-hour limit:

| Slice | Projected build from scratch | Verdict |
|---|---|---|
| 30 MB | 100.3 h (274M tokens) | Skip |
| 500 MB | 1,672 h | Skip |

Ceiling: 10 MB. Growing the graph to 30 MB instead takes about 2 × 33.4 = 67 h, so it runs as
the E1 and E3 extension above.

**Still open:**
- Freeze the global questions (hand review) before `e3`.
- Paste the dataset commits from `data.log` into `data.revisions`.
- Paste the cost rates from `bench.log` into `cost:`.
- Run `e3 routers integration e4 e2 plots vecscale`.
- The report and presentation.

### 70a3cfe — Fix: session install overflowed the home-directory quota

- **Date:** 2026-11-25
- **Branch:** `staging`
- **Plan tasks:** P0.4

**Problem fixed**

**The install filled the home-directory quota.** The rerun after 69aabec failed with "Disk quota
exceeded" after 321 s; later stages then failed because even their logs couldn't be written.
The install pulled PyTorch with its CUDA libraries, several GB that vLLM's environment already
has, and pip cached every download as well. The embedder runs on CPU, so the stage now installs
CPU-only PyTorch first, from download.pytorch.org/whl/cpu, and sets `PIP_NO_CACHE_DIR=1`.

**Files changed**

| File | Change |
|---|---|
| `scripts/gpu_session.sh` | CPU-only PyTorch; no pip cache |
| `CHANGELOG.md` | Hash for 69aabec; this entry |

**Verified:** syntax only.

**Still open:**
- Free space on ecetesla4: the pip cache, the partial `~/proj-env`, and the 15 GiB test file
  if it is still there.
- Rerun `bash scripts/run_pipeline.sh`.

### 69aabec — Fix: the session's install step skipped the install

- **Date:** 2026-11-25
- **Branch:** `staging`
- **Plan tasks:** P0.4

**Problem fixed**

**The `install` stage never ran pip.** The first real run on ecetesla4 failed at `setup`.
`install` tested `import ragrouter`, which succeeds from the repo root even when nothing is
installed, so it skipped the install. The spaCy step then failed with "No module named spacy".
`tests`, `preflight` and `skeleton` failed in turn, because the `ragrouter` command didn't exist.
The stage now asks pip (`pip show ragrouter`) and also checks that the command exists.

From the same run: `services` (vLLM and Qdrant up) and `extraction` passed.

**Files changed**

| File | Change |
|---|---|
| `scripts/gpu_session.sh` | Install check uses pip; prints progress |
| `CHANGELOG.md` | Hash for 1a10ad0; this entry |

**Verified:** syntax only.

**Still open:** rerun `bash scripts/run_pipeline.sh` on ecetesla4.

### 1a10ad0 — One run from setup to the week 3 scale gate

- **Date:** 2026-11-25
- **Branch:** `staging`
- **Plan tasks:** chains P0.4, P0.5, P0.9, P4.2, P0.8, P1.1 to P1.13, P2.4, P2.5, P3.9 and P0.13

**Added**

`scripts/run_pipeline.sh` runs these phases in order, in one tmux session:

| Phase | What it runs | Rough time |
|---|---|---|
| `setup` | The session checks | 15 min |
| `bench` | Throughput and cost rates | 10 min |
| `data` | Download, slices, verify | |
| `global` | Candidate global questions | |
| `index10` | Both pipelines on the 10 MB slice | Hours |
| `gate` | Scale gate | |

A phase that fails stops the run, so nothing builds on a broken step. A short report collects
every phase's result.

- **`index10`** builds the graph once, not three times, because one build is enough for the
  scale gate. E1's other two repeats can follow later.
- **`resume10`** continues an interrupted graph build from its last checkpoint.
- **`global`** stops after generating candidates, because the review (P1.10) is done by hand.

**Changed:** `scripts/gpu_session.sh` now exits with code 1 when any stage fails, so the runner
can stop on it.

**Files changed**

| File | Change |
|---|---|
| `scripts/run_pipeline.sh` | New |
| `scripts/gpu_session.sh` | Exit code reflects failures |
| `README.md` | "Long runs" paragraph |
| `CHANGELOG.md` | Hash for 23103d8, tracker, this entry |

**Verified:** dry runs with a stand-in `ragrouter`:
- phases run in the order given;
- a failing phase stops the run before the next one;
- an unknown phase is refused (exit code 2);
- the report is written.

**Not verified:** the real phases on ecetesla4. `data` downloads several GB from Hugging Face,
and how long `index10` takes is unknown until it runs.

**Still open:**
- Run it on ecetesla4.
- Paste the dataset commits that `prepare` prints into `data.revisions`.
- Hand-review the global questions, then run `freeze-global`.

### 23103d8 — vLLM and Qdrant reachable from this machine only

- **Date:** 2026-11-25
- **Branch:** `staging`
- **Plan tasks:** P0.5, P4.1

**Problem fixed**

**The LLM server was open to the whole campus network.** `vllm serve` listened on all
interfaces (`0.0.0.0:8000`). Within a day its log showed requests from `129.97.92.183` for
`/HNAP1`, `/evox/about` and `/sdk`, the pattern of an automated vulnerability scanner. The API
has no password, so anything on the network could have used the GPU, adding load and noise to
latency measurements. Qdrant would have been exposed the same way.

Both servers now bind to `127.0.0.1`. Every component already reaches them through
`localhost`, so nothing else changes. The Docker setup publishes its ports on `127.0.0.1` too.

**Files changed**

| File | Change |
|---|---|
| `ragrouter/serving/start_vllm.sh` | `--host 127.0.0.1`, with the reason |
| `scripts/start_qdrant.sh` | `QDRANT__SERVICE__HOST=127.0.0.1` |
| `docker-compose.yml` | Ports for vLLM, Qdrant and the API published on `127.0.0.1` only |
| `CHANGELOG.md` | Hash for 2cd366c; this entry |

**Verified:** syntax only (`bash -n`). The running server must be restarted to pick this up.

**Still open:** restart vLLM on ecetesla4, then confirm `ss -ltn` shows `127.0.0.1:8000`.

### 2cd366c — GPU session runner, preflight check, Qdrant without Docker

- **Date:** 2026-11-25
- **Branch:** `staging`
- **Plan tasks:** P0.4, P0.5, P0.9, P3.1, P4.2 (makes them runnable in one session)

**Why.** Every remaining Phase 0 task needs the GPU server, and each one had been a cycle of
running a command, pasting the output and fixing. This batch turns a session into one command
and one report.

**Added**

1. **`ragrouter preflight`** checks, without building anything:
   - vLLM serves `llm.model` with the configured 16k window;
   - Qdrant answers, and its storage is not on NFS;
   - the installed LightRAG accepts every argument the graph pipeline passes, the `# API:`
     lines that were the most likely first-run failure;
   - the embedder loads with 384 dimensions;
   - spaCy's model is installed;
   - package versions are listed.

   Each check reports PASS, FAIL or INFO, and a failure never hides the rest.
2. **`scripts/gpu_session.sh`** runs these stages in order and writes one short report to
   paste back: `env`, `install`, `tests`, `services`, `preflight`, `extraction`, `skeleton`,
   `bench`. It installs the project into `~/proj-env` if missing, and starts Qdrant if it is
   down.
3. **Qdrant without Docker or root.** `scripts/start_qdrant.sh` downloads Qdrant v1.20.0 once
   into `~/opt`. Docker on ecetesla4 is unconfirmed and likely unavailable.

**Problem fixed**

**Qdrant's storage was going to be on NFS.** It defaulted to `artifacts/indexes/vector`, which
sits under `/home` on ecetesla4, a network drive. Qdrant does not work on network file systems
like NFS. Storage is now `vector.storage_root: /tmp/$USER/qdrant_storage`, on local disk, and
the same path is used by the pipeline, the start script and `docker-compose.yml`. `/tmp` is wiped
on reboot, but the vector index rebuilds in minutes on CPU.

**Files changed**

| File | Change |
|---|---|
| `ragrouter/preflight.py` | New |
| `ragrouter/cli.py` | `preflight` command |
| `scripts/gpu_session.sh`, `scripts/start_qdrant.sh` | New |
| `ragrouter/pipelines/vector/pipeline.py` | `storage_root` expands `$USER` and `~` |
| `configs/base.yaml` | `vector.storage_root`; `embedding.dim` for the preflight check |
| `docker-compose.yml` | Qdrant pinned to v1.20.0, storage at the same local path |
| `tests/test_preflight.py` | New: 7 tests with stand-in LightRAG classes and servers |
| `README.md` | Qdrant note and a "GPU sessions" section |
| `CHANGELOG.md` | Hash for 0f066fb, tracker, this entry |

**Verified:**
- 35 offline tests pass (28 before and 7 new).
- A dry run of `gpu_session.sh` here: stages run in order, failures don't stop later stages,
  unknown stage names are skipped, and the report is written.

**Not verified:**
- The Qdrant download: the release file name
  (`qdrant-x86_64-unknown-linux-musl.tar.gz`) is from earlier releases.
- `ragrouter preflight` against the real LightRAG.
- Everything on ecetesla4.

**Still open:** run `bash scripts/gpu_session.sh` on ecetesla4 and fix what the report shows.

### 0f066fb — P0.2 done: extraction check passed on ecetesla4

- **Date:** 2026-11-24
- **Branch:** `staging`
- **Plan tasks:** P0.2

**Result.** `scripts/check_extraction.py` against vLLM on ecetesla4, with prefix caching off
and a 29,696-token cache. All seven checks passed.

| Item | Value |
|---|---|
| Prompt tokens | 1,670 |
| Completion tokens | 839, normal finish |
| Records | 8 entities, 7 relations, completion delimiter present |
| Worst case in the 16k window | 4,670 tokens for the first pass, about 5,709 for a gleaning pass |

**Quality notes for the week 3 review of the 10 MB graph:**
- Entities and relations were sensible, and the record format matched LightRAG's exactly.
- The model missed some entities: Paris as a location, and the two Nobel Prizes as events.
- Some descriptions used knowledge from outside the text, such as polonium being named
  after Poland.

**Files changed:** `CHANGELOG.md` (hash for 02578b9, tracker, this entry).

**Still open:** P0.3 temperature-0 check (20 to 30 questions per type, three repeats).

### 02578b9 — Extraction check script for P0.2

- **Date:** 2026-11-24
- **Branch:** `staging`
- **Plan tasks:** P0.2 (also P3.7, P3.12)

**Added**

`scripts/check_extraction.py` sends one of LightRAG's own entity-extraction prompts to the
vLLM server, using the frozen settings from `configs/base.yaml`. It then checks seven things:
- no `<think>` block;
- a normal finish, not cut off at `graph.llm_max_tokens`;
- at least 3 entities and 1 relation in LightRAG's record format;
- the completion delimiter;
- the first pass fits the 16k window;
- a gleaning pass fits the window.

It needs only `lightrag-hku`, `openai` and `pyyaml`, so it runs on ecetesla4 without
installing the whole project.

**Files changed**

| File | Change |
|---|---|
| `scripts/check_extraction.py` | New |
| `CHANGELOG.md` | Hash for 9b92d14; this entry |

**Verified:** against a stand-in server with LightRAG-style prompts, all seven checks pass,
and the request carries the frozen settings and `enable_thinking: false`.

**Not verified:** against the real LightRAG prompts and vLLM. The prompt names it reads are
from lightrag-hku 1.4.x and are marked `# API:`.

**Still open:** run it on ecetesla4 and record the result here.

### 9b92d14 — P0.1 ecetesla4, P0.2 model changed to Qwen3-4B for the 8 GB GPU

- **Date:** 2026-11-24
- **Branch:** `staging`
- **Plan tasks:** P0.1, P0.2, P0.11 (also touches P3.7, P3.12, P4.1)

**Problems fixed**

1. **Qwen3-8B does not fit the project GPU.** ecetesla4 has one RTX 3070 with 8 GB. Qwen3-8B
   needs about 16 GB in 16-bit, and even a 4-bit build leaves under 1 GB for the context cache.
   The model is now `cyankiwi/Qwen3-4B-Instruct-2507-AWQ-4bit`: same family and tokenizer,
   Apache 2.0, ungated, and non-thinking only.
2. **32k context does not fit either.** The first launch on ecetesla4 failed: a 32k request
   needs 2.25 GiB of cache, and only 0.77 GiB was left. The server now runs a 16k window with
   an 8-bit cache and CUDA graphs off, which gave 29,696 tokens of cache (1.81 full-length
   requests at once).
3. **Context budgets sized for 32k.** Answer context drops from 60,000 to 40,000 characters,
   and LightRAG's query context from 12,000 to 10,000 tokens, so every prompt fits the window.
   LightRAG's parallel workers drop from 16 to 8, because more would only queue.
4. **Prefix caching would have broken repeated runs.** vLLM had it on by default, which makes
   a repeated prompt faster the second time. It is now off, so the three repeats in E2 and E4
   stay independent.

**Files changed**

| File | Change |
|---|---|
| `configs/base.yaml` | `compute.host` and `compute.gpu`; new model; `llm.max_model_len: 16384`; context budgets; `graph.workers: 8` |
| `ragrouter/serving/start_vllm.sh` | New model and launch flags, each one explained |
| `docker-compose.yml` | Same flags |
| `tests/test_generation_settings.py` | New model name; new test that both launchers match the 16k window and the context budgets fit inside it |
| `README.md` | New "Setting up ecetesla4" section; P0.2 section rewritten |
| `docs/REPORT_INPUTS.md` | Compute statement drafted (P0.11) |
| `CHANGELOG.md` | Tracker updated; this entry |

**Verified:**
- On ecetesla4 (vLLM 0.34.0, Python 3.14.4): the model loads (3.28 GiB) and answers a chat
  request with "Paris", no `<think>` block.
- 28 offline tests pass.

**Not verified:**
- `--no-enable-prefix-caching` and `--max-num-seqs 32` together: the successful launch had
  prefix caching on.
- Docker on ecetesla4 (`docker ps` not run yet).

**Still open:**
- One LightRAG extraction prompt end to end (the rest of P0.2).
- GPU-hours available.
- Pin the model's Hugging Face commit (`--revision`), since it is a community build.
- Try vLLM's suggested `--kv-cache-memory=4025219072`: about 54k tokens of cache, possibly
  enough for a 32k window.

### 217d4cb — Published results, gap statement, dataset pinning, week-1 decisions

- **Date:** 2026-11-23
- **Branch:** `staging`
- **Plan tasks:** P0.15, P0.16, P1.1, week 1 decisions (P2.1, P2.6, P3.10, P6.2)

**Done**

1. **P0.15 published results table.** Added to `docs/REPORT_INPUTS.md`: datasets, metrics,
   headline quality numbers and reported cost for the five cited papers. Every number was
   read from the PDF and checked against a second copy. Page numbers are still needed for
   Han et al. [4] and Jeong et al. [7], whose PDF text gave none.
2. **P0.16 gap statement.** Added a table of what each paper measures (indexing cost,
   latency under load, per-query routing) and a draft gap statement. One finding changes the
   framing: per-query routing between vector RAG and GraphRAG is no longer new. Han et al.
   [4] route with an LLM classifier, and two 2026 papers the proposal does not cite
   (EA-GraphRAG and RAGRouter-Bench) do it too. None of them measures indexing cost against
   corpus size or latency under concurrent load, so the draft places the gap there.
3. **P1.1 dataset pinning.** Every `load_dataset` call now takes a Hugging Face commit from
   the new `data.revisions` in `base.yaml`. While those are empty, `prepare` uses each
   dataset's current commit and prints it for pinning. The commits used are recorded in
   `checksums.json`, `data_info.json` and the data card. If a kept raw file was downloaded at
   a different commit, `prepare` warns.
4. **Week 1 decisions.** Chunk size 384/48, top-k 5, hybrid mode, the success definition and
   the 100 MB reference slice are marked `DECIDED` in `base.yaml` and the README. The values
   are unchanged. The judge model stays open.

**Files changed**

| File | Change |
|---|---|
| `docs/REPORT_INPUTS.md` | P0.15 table, P0.16 coverage table, newer-work table, draft gap statement |
| `ragrouter/data/prepare.py` | `REPOS`, `resolve_revisions()`, `revision=` on every download; commits recorded |
| `configs/base.yaml` | `data.revisions`; week 1 decisions marked `DECIDED` |
| `tests/test_core.py` | Test for pinned and unpinned revisions |
| `README.md` | Raw-data note on pinning; decided values listed |
| `CHANGELOG.md` | Tracker updated; this entry |

**Verified:** 27 offline tests pass (26 before and 1 new).

**Not verified:** `prepare` has not run against the Hugging Face Hub, so the commit lookup
(`HfApi().dataset_info(repo).sha`) is untested.

**Still open:** page numbers for [4] and [7]; the team edits the gap statement; read
EA-GraphRAG and RAGRouter-Bench in full; choose the judge model; paste the dataset commits
into `data.revisions` after the first real download.

### e024872 — P0.2 model and P0.3 generation settings for Qwen3-8B

- **Date:** 2026-11-23
- **Branch:** `staging`
- **Plan tasks:** P0.2, P0.3 (also touches P1.9, P1.11, P5.2, P5.3)

**Problems fixed**

1. **The model was still Qwen2.5 in three places.** `configs/base.yaml`, `start_vllm.sh` and
   `docker-compose.yml` all defaulted to `Qwen/Qwen2.5-7B-Instruct`. All three are now
   `Qwen/Qwen3-8B`, and a test fails if they ever disagree.
2. **Thinking mode was never turned off.** Qwen3 starts every reply with a `<think>` block by
   default. That would have used up the 64-token answer cap, corrupted LightRAG's entity and
   keyword parsing, and cut off the judge's verdicts. Every request now sends
   `chat_template_kwargs: {enable_thinking: false}` from config. RAGAS has its own LangChain
   client, so it gets the same setting explicitly.
3. **vLLM could fill in sampling defaults from the model repo.** Both launch commands now pass
   `--generation-config vllm`, and the client sends `top_p` and `presence_penalty`
   explicitly as well as temperature and seed.
4. **The system prompt lived in code.** It moved from `serving/generator.py` to
   `generation.system_prompt` in `base.yaml`, so it is saved in every run's `config.json`.
   The wording is unchanged.
5. **Hard-coded settings outside the config.** The judge's output cap is now
   `judge.max_tokens`. Question generation's temperature and caps are now in `question_gen`.
   RAGAS takes temperature, top-p and seed from config. The benchmark (`bench.py`) is the one
   documented exception, because its token counts define the benchmark loads.

**Files changed**

| File | Change |
|---|---|
| `configs/base.yaml` | Model; `top_p`, `presence_penalty`, `chat_template_kwargs`, `system_prompt` under `generation`; `judge.max_tokens`; new `question_gen` section |
| `ragrouter/serving/llm.py` | Sends every sampling setting and the thinking switch; new `llm_kwargs()` builds them from config |
| `ragrouter/serving/generator.py` | Reads the system prompt from config |
| `ragrouter/serving/start_vllm.sh`, `docker-compose.yml` | Qwen3-8B; `--generation-config vllm` |
| `ragrouter/eval/judge.py`, `ragrouter/experiments/e3.py` | Judge output cap from `judge.max_tokens` |
| `ragrouter/eval/ragas_eval.py` | Same sampling settings and thinking switch as every other call |
| `ragrouter/data/questions.py` | Temperature and caps from `question_gen` |
| `tests/test_generation_settings.py` | New: 6 tests guarding the above, including P0.3's "no literals" search |
| `tests/test_core.py` | Prompt-cap test passes the system prompt explicitly |
| `README.md` | New P0.2 and P0.3 sections |
| `CHANGELOG.md` | New: this file |

**Verified:** 26 offline tests pass (20 existing and 6 new).

**Not verified:** none of this has run against vLLM. The RAGAS change uses LangChain's
`extra_body` argument and is marked `# API:`.

**Still open:** P0.2 load test and extraction-prompt check; P0.3 team sign-off and the
temperature-0 check (README, P0.3).

### 66f95af — P0.4 to P0.10 conventions

- **Date:** 2026-11-12
- **Branch:** `staging`
- **Plan tasks:** P0.4 to P0.10

Config `extends:`, run folders `results/<name>_<time>_<commit>/`, the `QueryLog` schema
(`logschema.py`), the cost model (`cost.py`), the `artifacts/` layout, `prepare` /
`build-corpus` / `verify`, fixtures and the walking skeleton script; Compose starts vLLM and
Qdrant only. Details are in `change-plan.md`. 20 offline tests passed.

### 465f366 — Change plan for P0.4 to P0.10

- **Date:** 2026-11-11
- **Branch:** `staging`

Added `change-plan.md`.

### 294ac72 — Staging vs main summary

- **Date:** 2026-11-11
- **Branch:** `staging`, fast-forwarded to `main`

Added `docs/STAGING_VS_MAIN.md`.

### 5c6c38d — Gaps from plan audit

- **Date:** 2026-11-11
- **Plan tasks:** P1.1, P1.2, P1.4, P1.6, P1.7, P4.10, P8.8, P8.9

Slice and update-set checks in `prepare`, one question file per dataset, the
`integration-test` and `gpu-hours` commands, `scripts/reproduce_small.sh`, `.gitignore`.

### 643a994 and 2fca8a3 — Baseline code and README

- **Date:** 2026-11-11

The first full code base for all phases, tested offline with simulated pipelines.

## Entry template

```markdown
### <short hash, or "pending"> — <one-line summary>

- **Date:** YYYY-MM-DD
- **Branch:** <branch>
- **Plan tasks:** <IDs>

**Problems fixed**

1. **<Problem>.** <What was wrong, why it mattered, what changed.>

**Files changed**

| File | Change |
|---|---|

**Verified:** <tests run, what was checked on real services>

**Not verified:** <anything not yet run>

**Still open:** <follow-ups>
```
