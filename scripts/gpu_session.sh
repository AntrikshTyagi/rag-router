#!/usr/bin/env bash
# One GPU session on ecetesla4: run the setup checks in order and write one short report.
#
#   bash scripts/gpu_session.sh                    # every stage
#   bash scripts/gpu_session.sh skeleton bench     # just these stages
#
# Start vLLM first (it is not started here, because it should outlive this script):
#   tmux new -s vllm ; source ~/vllm-env/bin/activate.csh ; bash ragrouter/serving/start_vllm.sh
# Qdrant is started in the background if it is not already up.
#
# Stages, and the plan task each one closes:
#   env         host, GPU memory in use, other users, file systems            P0.1
#   install     the project into ~/proj-env (only if missing) and spaCy's model  P0.4
#   tests       the offline test suite                                         P0.4
#   services    vLLM and Qdrant answering                                      P0.5
#   preflight   `ragrouter preflight`: model, window, LightRAG API, embedder    P0.2, P3.1
#   extraction  one LightRAG extraction prompt                                 P0.2
#   skeleton    toy corpus through both routes, answered and scored            P0.9
#   bench       vLLM throughput and the cost model's token rates (longest)     P4.2, P0.8
#
# Every stage runs even if an earlier one fails; the exit code is 1 if any failed.
# Full logs go to ~/gpu_reports/<time>/;
# the report (~/gpu_reports/<time>/report.txt) is short enough to paste back in one go.
set -uo pipefail

cd "$(dirname "$0")/.."
ENV="${PROJ_ENV:-$HOME/proj-env}"
PY="$ENV/bin/python"
RR="$ENV/bin/ragrouter"
STAMP="$(date +%Y%m%d_%H%M%S)"
OUT="$HOME/gpu_reports/$STAMP"
REPORT="$OUT/report.txt"
mkdir -p "$OUT"
STAGES=("$@")
[[ ${#STAGES[@]} -eq 0 ]] && STAGES=(env install tests services preflight extraction skeleton bench)

stage_env() {
  hostname
  git log --oneline -1
  nvidia-smi --query-gpu=name,memory.used,memory.total,utilization.gpu --format=csv,noheader
  nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader
  echo "users logged in: $(who | wc -l)"
  "$PY" --version
  df -hT "$HOME" /tmp | tail -n +2
}

stage_install() {
  if [[ ! -x "$PY" ]]; then
    echo "creating $ENV"; python3 -m venv "$ENV" || return 1
  fi
  # No pip cache: on a home-directory quota it doubles every download.
  export PIP_NO_CACHE_DIR=1
  # Ask pip, not `import`: from the repo root, `import ragrouter` succeeds without an install.
  if ! "$PY" -m pip show -q ragrouter > /dev/null 2>&1 || [[ ! -x "$RR" ]]; then
    echo "installing the project into $ENV (several minutes) ..."
    "$PY" -m pip install -q --upgrade pip || return 1
    # CPU-only PyTorch: the embedder runs on CPU, and the CUDA build is several GB that vLLM's
    # environment already has. Installed first, so sentence-transformers keeps it.
    "$PY" -m pip install torch --index-url https://download.pytorch.org/whl/cpu || return 1
    "$PY" -m pip install -e ".[dev]" || return 1
  fi
  "$PY" -c "import spacy; spacy.load('en_core_web_sm')" 2>/dev/null || "$PY" -m spacy download en_core_web_sm || return 1
  "$PY" -m pip freeze > "$OUT/pip_freeze.txt"
  echo "installed; package list in $OUT/pip_freeze.txt"
}

stage_tests() { "$PY" -m pytest -q; }

stage_services() {
  local ok=0
  if curl -sf localhost:8000/v1/models > /dev/null; then echo "vLLM: up"
  else echo "vLLM: DOWN. Start it in tmux: bash ragrouter/serving/start_vllm.sh"; ok=1; fi
  if ! curl -sf localhost:6333/ > /dev/null; then
    echo "Qdrant: down, starting it in the background (log: ~/qdrant.log)"
    nohup bash scripts/start_qdrant.sh > "$HOME/qdrant.log" 2>&1 &
    for _ in $(seq 1 60); do curl -sf localhost:6333/ > /dev/null && break; sleep 2; done
  fi
  if curl -sf localhost:6333/ > /dev/null; then echo "Qdrant: up $(curl -s localhost:6333/)"
  else echo "Qdrant: DOWN; last lines of ~/qdrant.log:"; tail -n 15 "$HOME/qdrant.log"; ok=1; fi
  return $ok
}

stage_preflight() { "$RR" preflight; }
stage_extraction() { "$PY" scripts/check_extraction.py; }
stage_skeleton() { "$PY" -m tests.make_fixtures && "$RR" --config configs/toy.yaml skeleton; }
stage_bench() { "$RR" bench-llm; }

{
  echo "GPU session $STAMP on $(hostname), commit $(git log --oneline -1)"
  echo "stages: ${STAGES[*]}"
} > "$REPORT"
SUMMARY=()
FAILED=0
for s in "${STAGES[@]}"; do
  if ! declare -F "stage_$s" > /dev/null; then echo "unknown stage: $s"; continue; fi
  echo "=== $s ==="
  t0=$SECONDS
  "stage_$s" > "$OUT/$s.log" 2>&1
  rc=$?
  dt=$((SECONDS - t0))
  status=$([[ $rc -eq 0 ]] && echo PASS || echo FAIL)
  [[ $rc -ne 0 ]] && FAILED=$((FAILED + 1))
  SUMMARY+=("$(printf '%-5s %-11s %5ss' "$status" "$s" "$dt")")
  echo "$status ($dt s)"
  # Short tails for routine stages that pass; the informative ones and every failure in full.
  case "$s:$status" in
    env:*|preflight:*|extraction:*|skeleton:*|bench:*|*:FAIL) n=45 ;;
    *) n=3 ;;
  esac
  { echo; echo "=== $s: $status in ${dt}s (full log: $OUT/$s.log) ==="; tail -n "$n" "$OUT/$s.log"; } >> "$REPORT"
done
{ echo; echo "=== summary ==="; printf '%s\n' "${SUMMARY[@]}"; } >> "$REPORT"

echo
printf '%s\n' "${SUMMARY[@]}"
echo
echo "Report: $REPORT"
echo "Paste it back with:  cat $REPORT"
exit $((FAILED > 0))
