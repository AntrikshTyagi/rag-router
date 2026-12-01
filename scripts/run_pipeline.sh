#!/usr/bin/env bash
# The study up to the week 3 scale gate, as one long run on ecetesla4. Start it inside tmux:
#
#   tmux new -s run
#   bash scripts/run_pipeline.sh                 # every phase below, in order
#   bash scripts/run_pipeline.sh index10 gate    # only these phases
#
# Detach with Ctrl+B then D; it keeps going. vLLM must already be running (start_vllm.sh).
#
# Phases, in order. A phase that fails stops the run, so later phases never build on a broken
# one; fix it and rerun from that phase.
#   setup    gpu_session.sh checks: install, tests, services, preflight, extraction, skeleton
#                                                                    P0.4, P0.5, P0.9  (~15 min)
#   bench    vLLM throughput and the cost model's token rates        P4.2, P0.8        (~10 min)
#   data     download the samples, build the 10/30/100 MB slices, verify them
#                                                                    P1.1 - P1.8, P1.11 - P1.13
#   global   generate candidate global questions; the hand review (P1.10) is yours  P1.9
#   index10  the 10 MB slice in both pipelines, graph built once     P2.4 - P2.5, P3.9 (hours)
#   gate     project the 30/100 MB graph builds and apply the GPU-budget rule  P0.13
#
# After the gate, the experiments on the reference slice (data.reference_slice_mb), in order:
#   bash scripts/run_pipeline.sh e3 routers integration e4 e2 plots
#   e3           every question through both routes, scored; also the router labels  P6.1 (hours)
#   judge        E3's judge (gpt-oss-20b) for every E3 run marked pending; in a job of its own,
#                after e3 and before routers/e4 (they wait, exit 75, until it has run)
#   judgecheck   one test judgement against the served judge model
#   routers      heuristic thresholds and the learned router, on train/val only    P6.5 - P6.10
#   integration  50 mixed questions through every policy                            P4.10
#   e4           every policy on both workloads, offline then under load            E4
#   e2           latency against client count for three policies                    E2 (~2 h)
#   plots        every figure from the results folders, plus GPU-hours used         P5.14, P8.9
#   vecscale     vector index at 30, 40 and 100 MB, once each, for E1 (CPU; run last)  E1
#   slice40      add the 40 MB slice; fails if the 10 or 30 MB slice changed           P1.6
#   index40      grow the graph from 30 to 40 MB, from a copy of the finished 30 MB graph (~33 h)
#   For the whole 10 -> 30 -> 40 chain in one go:  bash scripts/run_pipeline.sh slice40 index30 index40
#   slice50      add the 50 MB slice; fails if the 10, 30 or 40 MB slice changed (CPU, minutes)
#   trim30       free disk: delete the 30 MB graph except progress.jsonl, once E1 has its 30 MB point
#   index50      grow the graph from 40 to 50 MB, from a copy of the finished 40 MB graph (~13 h)
#   index100     v2 stretch: grow the graph from 50 to 100 MB
#   After 40 MB finishes:  bash scripts/run_pipeline.sh slice50 trim30 index50
#   index30      grow the graph from 10 to 30 MB with the same settings, for E1 (days). Starts
#                from a copy of the finished 10 MB graph; rerun the same phase to continue after
#                an interrupt. Stop it with Ctrl+C whenever needed: every batch is in
#                progress.jsonl, so the cost per MB so far is still measured
#
# v2 on ece-nebula21 (inside gpu-submit jobs, see scripts/nebula_job.sh):
#   verify       check the slices copied from v1: nesting, gold documents, checksums
#   vec10        the 10 MB vector index only (CPU, minutes)
#   vec30, vec50 the 30 / 50 MB vector index (CPU), needed by E3 at that size
#   e3_30, e3_40, e3_50   E3 at a larger slice (test split summary; the reference slice is 10 MB)
#   graph10      the 10 MB graph, resumable; pauses with exit code 75 before the job's time runs out
#
# The 10 MB graph build checkpoints every batch. If it is interrupted, finish it with
#   bash scripts/run_pipeline.sh resume10 gate
# Logs and a short report go to ~/gpu_reports/run_<time>/.
set -uo pipefail

cd "${REPO:-$(dirname "$0")/..}"   # REPO: run in another checkout (v1 on nebula21)
ENV="${PROJ_ENV:-$HOME/proj-env}"
RR="$ENV/bin/ragrouter"
STAMP="$(date +%Y%m%d_%H%M%S)"
OUT="$HOME/gpu_reports/run_$STAMP"
REPORT="$OUT/report.txt"
mkdir -p "$OUT"
PHASES=("$@")
[[ ${#PHASES[@]} -eq 0 ]] && PHASES=(setup bench data global index10 gate)

phase_setup() { PROJ_ENV="$ENV" bash scripts/gpu_session.sh env install tests services preflight extraction skeleton; }
phase_bench() { "$RR" bench-llm; }
phase_data() { "$RR" prepare && "$RR" build-corpus && "$RR" verify; }
phase_global() {
  "$RR" gen-global || return 1
  echo
  echo "NEXT (by hand, P1.10): review artifacts/normalized/global_candidates.txt, delete any question"
  echo "one document can answer, then run: ragrouter freeze-global"
}
# One graph build at 10 MB is enough for the gate; E1's other two repeats can follow later.
phase_index10() { "$RR" --set experiments.e1.graph_repeats=1 e1 --slices 10; }
phase_verify() { "$RR" verify; }   # v2: checks the data copied from v1 (no downloads)
phase_vec10() { "$RR" e1 --slices 10 --pipelines vector; }
phase_graph10() { "$RR" --set experiments.e1.graph_repeats=1 e1 --slices 10 --pipelines graph --resume; }
phase_resume10() { "$RR" e1 --slices 10 --pipelines graph --resume; }
phase_gate() { "$RR" scale-gate; }
# E3 refuses to start without the frozen global questions: they change E3's question list, so
# adding them later would mean running E3 again from the start. ALLOW_NO_GLOBAL=1 overrides.
require_global() {
  local n
  n=$("$ENV/bin/python" -c "from ragrouter.config import load_config; from ragrouter.data.io import load_queries; print(sum(q.qtype == 'global' for q in load_queries(load_config('configs/base.yaml'))))") || return 1
  [[ "$n" -gt 0 || "${ALLOW_NO_GLOBAL:-0}" == "1" ]] || { echo "no global questions yet: run freeze-global first (P1.10)"; return 1; }
  echo "global questions: $n"
}
phase_e3() { require_global && "$RR" e3; }
phase_e3_30() { require_global && "$RR" e3 --slice 30 --splits test; }
phase_e3_40() { require_global && "$RR" e3 --slice 40 --splits test; }
phase_e3_50() { require_global && "$RR" e3 --slice 50 --splits test; }
# v2, Nov 30: 30MB_broken turned out complete (the stopped job's build finished its save after the
# repeat job had failed on it): all stores load and LightRAG's processed-document record matches
# progress.jsonl exactly (8,682 documents). Put it back as the 30 MB graph, keeping the partial rebuild
# aside. Runs inside a job, so no other job can be using the folder. Checks again before moving.
phase_swap30() {
  local G=artifacts/indexes/graph
  [[ -d $G/30MB_broken ]] || { echo "no 30MB_broken: nothing to swap"; return 0; }
  "$ENV/bin/python" - "$G/30MB_broken" <<'PY' || return 1
import glob, json, sys
d = sys.argv[1]
for f in glob.glob(d + "/*.json"):
    json.load(open(f))
import networkx as nx
g = nx.read_graphml(d + "/graph_chunk_entity_relation.graphml")
prog = {i for l in open(d + "/progress.jsonl") for i in json.loads(l)["doc_ids"]}
st = json.load(open(d + "/kv_store_doc_status.json"))
done = {k for k, v in st.items() if str(v.get("status", "")).lower().endswith("processed")}
print(f"30MB_broken: {g.number_of_nodes()} nodes, {len(prog)} documents recorded, {len(done)} processed")
sys.exit(0 if prog == done else 1)
PY
  mv $G/30MB $G/30MB_rebuild_partial && mv $G/30MB_broken $G/30MB && echo "swapped: 30MB is the first attempt again ($(wc -l < $G/30MB/progress.jsonl) batches)"
}
phase_genglobal2() { "$RR" gen-global-topics; }   # round 2 of global question candidates (P1.9)
phase_vec30() { "$RR" --set experiments.e1.vector_repeats=1 e1 --slices 30 --pipelines vector; }
phase_vec50() { "$RR" --set experiments.e1.vector_repeats=1 e1 --slices 50 --pipelines vector; }
phase_judge() { "$RR" e3-judge; }   # needs the judge model served: a job of its own (nebula_job.sh judge)
phase_judgecheck() { "$ENV/bin/python" scripts/judge_check.py; }
phase_routers() { "$RR" train-router; }
phase_integration() { "$RR" integration-test; }
phase_e4() { "$RR" e4; }
phase_e2() { "$RR" e2; }
phase_plots() { "$RR" plots && "$RR" gpu-hours; }
phase_index30() {
  local src=artifacts/indexes/graph/10MB dst=artifacts/indexes/graph/30MB
  if [[ ! -f "$dst/progress.jsonl" ]]; then
    [[ $(wc -l < "$src/progress.jsonl") -ge 86 ]] || { echo "the 10 MB graph is not finished"; return 1; }
    echo "starting 30 MB from a copy of the 10 MB graph ($(du -sh "$src" | cut -f1))"
    rm -rf "$dst" && cp -r "$src" "$dst" || return 1
  fi
  "$RR" e1 --slices 30 --pipelines graph --resume   # skips the 10 MB documents; cost is cumulative
}
# Graph progress against a slice: "<docs indexed> <docs in slice>", read from the files themselves.
graph_progress() {
  "$ENV/bin/python" - "$1" <<'PY'
import json, sys
from pathlib import Path
from ragrouter.config import load_config, slice_name
from ragrouter.data.io import read_docs, slice_file
from ragrouter.pipelines import graph_dir
cfg, mb = load_config("configs/base.yaml"), int(sys.argv[1])
name = slice_name(mb)
prog = Path(graph_dir(cfg, name)) / "progress.jsonl"
done = {i for l in prog.read_text().splitlines() if l.strip() for i in json.loads(l)["doc_ids"]} if prog.exists() else set()
want = {d.doc_id for d in read_docs(slice_file(cfg, name))}
print(len(done & want), len(want))
PY
}
phase_slice40() {
  local before after
  before=$(sha256sum artifacts/corpus/10MB/docs.jsonl artifacts/corpus/30MB/docs.jsonl 2>/dev/null | cut -d' ' -f1)
  "$RR" build-corpus && "$RR" verify || return 1
  after=$(sha256sum artifacts/corpus/10MB/docs.jsonl artifacts/corpus/30MB/docs.jsonl | cut -d' ' -f1)
  if [[ -n "$before" && "$before" != "$after" ]]; then
    echo "STOP: the 10 or 30 MB slice changed, so the built graphs no longer match it"; return 1
  fi
  echo "10 and 30 MB slices unchanged; 40 MB slice: $(grep -m1 documents artifacts/corpus/40MB/manifest.json)"
}
phase_index40() {
  local src=artifacts/indexes/graph/30MB dst=artifacts/indexes/graph/40MB
  if [[ ! -f "$dst/progress.jsonl" ]]; then
    read -r done want <<< "$(graph_progress 30)"
    [[ "$done" -eq "$want" ]] || { echo "the 30 MB graph is not finished ($done of $want documents)"; return 1; }
    echo "starting 40 MB from a copy of the 30 MB graph ($(du -sh "$src" | cut -f1))"
    rm -rf "$dst" && cp -r "$src" "$dst" || return 1
  fi
  "$RR" e1 --slices 40 --pipelines graph --resume   # skips the 30 MB documents; cost is cumulative
}
phase_slice50() {
  local files="artifacts/corpus/10MB/docs.jsonl artifacts/corpus/30MB/docs.jsonl artifacts/corpus/40MB/docs.jsonl"
  local before after
  before=$(sha256sum $files | cut -d' ' -f1) || return 1
  "$RR" build-corpus && "$RR" verify || return 1
  after=$(sha256sum $files | cut -d' ' -f1)
  if [[ "$before" != "$after" ]]; then
    echo "STOP: the 10, 30 or 40 MB slice changed, so the built graphs no longer match it"; return 1
  fi
  echo "10, 30 and 40 MB slices unchanged; 50 MB slice: $(grep -m1 documents artifacts/corpus/50MB/manifest.json)"
}
# The 30 MB graph is only needed for E1's 30 MB point (already in results/ and progress.jsonl).
# Each graph copy is several GB against a ~20 GB home quota, so drop it before copying 40 -> 50.
phase_trim30() {
  local dir=artifacts/indexes/graph/30MB
  [[ -d "$dir" ]] || { echo "no 30 MB graph to trim"; return 0; }
  read -r done want <<< "$(graph_progress 30)"
  [[ "$done" -eq "$want" ]] || { echo "the 30 MB graph is not finished ($done of $want documents)"; return 1; }
  ls -d results/e1_* > /dev/null 2>&1 || { echo "no E1 results folder yet; keeping the 30 MB graph"; return 1; }
  echo "30 MB graph before trim: $(du -sh "$dir" | cut -f1)"
  find "$dir" -mindepth 1 ! -name progress.jsonl -delete || return 1
  echo "kept $dir/progress.jsonl; home now uses $(du -sh "$HOME" 2>/dev/null | cut -f1)"
}
phase_index50() {
  local src=artifacts/indexes/graph/40MB dst=artifacts/indexes/graph/50MB
  if [[ ! -f "$dst/progress.jsonl" ]]; then
    read -r done want <<< "$(graph_progress 40)"
    [[ "$done" -eq "$want" ]] || { echo "the 40 MB graph is not finished ($done of $want documents)"; return 1; }
    echo "starting 50 MB from a copy of the 40 MB graph ($(du -sh "$src" | cut -f1)); home uses $(du -sh "$HOME" 2>/dev/null | cut -f1)"
    rm -rf "$dst" && cp -r "$src" "$dst" || return 1
  fi
  "$RR" e1 --slices 50 --pipelines graph --resume   # skips the 40 MB documents; cost is cumulative
}
# v2 stretch: grow the graph from 50 to 100 MB, from a copy of the finished 50 MB graph.
phase_index100() {
  local src=artifacts/indexes/graph/50MB dst=artifacts/indexes/graph/100MB
  if [[ ! -f "$dst/progress.jsonl" ]]; then
    read -r done want <<< "$(graph_progress 50)"
    [[ "$done" -eq "$want" ]] || { echo "the 50 MB graph is not finished ($done of $want documents)"; return 1; }
    echo "starting 100 MB from a copy of the 50 MB graph ($(du -sh "$src" | cut -f1)); home uses $(du -sh "$HOME" 2>/dev/null | cut -f1)"
    rm -rf "$dst" && cp -r "$src" "$dst" || return 1
  fi
  "$RR" e1 --slices 100 --pipelines graph --resume   # skips the 50 MB documents; cost is cumulative
}
# CPU-bound; run after the GPU phases so it can't disturb their latency measurements.
phase_vecscale() { "$RR" --set experiments.e1.vector_repeats=1 e1 --slices 30,40,100 --pipelines vector; }

echo "pipeline run $STAMP on $(hostname), commit $(git log --oneline -1)" > "$REPORT"
echo "phases: ${PHASES[*]}" >> "$REPORT"
SUMMARY=()
FINAL=0
for i in "${!PHASES[@]}"; do
  p="${PHASES[$i]}"
  if ! declare -F "phase_$p" > /dev/null; then echo "unknown phase: $p" | tee -a "$REPORT"; exit 2; fi
  echo; echo "=== $p: started $(date '+%a %H:%M') ==="
  t0=$SECONDS
  "phase_$p" 2>&1 | tee "$OUT/$p.log"
  rc=${PIPESTATUS[0]}
  dt=$((SECONDS - t0))
  status=$([[ $rc -eq 0 ]] && echo PASS || { [[ $rc -eq 75 ]] && echo PAUSED || echo FAIL; })
  SUMMARY+=("$(printf '%-5s %-9s %6.1f min' "$status" "$p" "$(awk "BEGIN {print $dt / 60}")")")
  { echo; echo "=== $p: $status after $((dt / 60)) min (full log: $OUT/$p.log) ==="; tail -n 40 "$OUT/$p.log"; } >> "$REPORT"
  [[ $rc -eq 0 && -n "${DONE_FILE:-}" ]] && echo "$p" >> "$DONE_FILE"   # for nebula_queue.sh
  if [[ $rc -eq 75 ]]; then
    echo "$p PAUSED for time: rerun the same phase to continue from the last saved batch."
    # The paused phase and every phase after it, for nebula_job.sh to queue next.
    [[ -n "${RESUME_FILE:-}" ]] && printf '%s\n' "${PHASES[@]:$i}" > "$RESUME_FILE"
    FINAL=75; break
  elif [[ $rc -ne 0 ]]; then
    echo "$p FAILED: stopping here. Fix it, then rerun from this phase."
    FINAL=1; break
  fi
done
{ echo; echo "=== summary ==="; printf '%s\n' "${SUMMARY[@]}"; } >> "$REPORT"

echo
printf '%s\n' "${SUMMARY[@]}"
echo
echo "Report: $REPORT"
echo "Paste it back with:  cat $REPORT"
exit "$FINAL"   # 0 all passed, 75 a build paused for time (v2 jobs chain on it), 1 a phase failed
