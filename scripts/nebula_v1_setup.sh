#!/usr/bin/env bash
# One-time setup of v1 (branch staging, Qwen3-4B) on ece-nebula21, as group16, without the GPU
# (2026-11-30: ecetesla4 is handed back, so v1's experiments run here):
#
#   sudo -u group16 -H bash
#   bash /home/group16/ece750-proj/scripts/nebula_v1_setup.sh
#
# Creates /home/group16/ece750-proj-v1 with v1's code and config, the same data as v2, v1's
# 10 and 50 MB graphs from ~/v1_backup, v1's results from ecetesla4, and v1's model weights.
# Asks for your GitLab login (clone) and your ecetesla4 password (results). Safe to rerun.
set -euo pipefail
V2=/home/group16/ece750-proj
V1=/home/group16/ece750-proj-v1
export HF_HOME="${HF_HOME:-$HOME/hf-cache}"

[[ "$(whoami)" == "group16" ]] || { echo "run this as group16 (sudo -u group16 -H bash)"; exit 1; }

echo "== v1 code (branch staging) into $V1"
[[ -d "$V1/.git" ]] || git clone -b staging "$(git -C "$V2" remote get-url origin)" "$V1"
git -C "$V1" pull --ff-only
git -C "$V1" log --oneline -1

echo "== data: the same corpus, questions and raw samples as v2"
mkdir -p "$V1/artifacts/indexes/graph"
for d in corpus normalized raw; do
  [[ -d "$V1/artifacts/$d" ]] || cp -r "$V2/artifacts/$d" "$V1/artifacts/$d"
done

echo "== v1 graphs from ~/v1_backup (the backup is kept)"
for s in 10MB 50MB; do
  [[ -d "$V1/artifacts/indexes/graph/$s" ]] || cp -r "$HOME/v1_backup/graph_$s" "$V1/artifacts/indexes/graph/$s"
  echo "  $s: $(wc -l < "$V1/artifacts/indexes/graph/$s/progress.jsonl") batches"
done

echo "== v1 results from ecetesla4 (E1 runs, graph records, the LLM benchmark)"
if [[ ! -d "$V1/results" ]] || [[ -z "$(ls -A "$V1/results" 2>/dev/null)" ]]; then
  scp -r a33tyagi@ecetesla4.uwaterloo.ca:ece750-proj/results "$V1/"
fi
ls "$V1/results" | sed 's/^/  /'

echo "== v1 model weights"
MODEL="$(grep -m1 -oP '^MODEL="\$\{MODEL:-\K[^}]+' "$V1/ragrouter/serving/start_vllm.sh")"
"$HOME/vllm-env/bin/python" -c "import sys; from huggingface_hub import snapshot_download; print(snapshot_download(sys.argv[1]))" "$MODEL"

echo "== check: v1's data and config"
cd "$V1" && PYTHONPATH="$V1" "$HOME/proj-env/bin/ragrouter" verify | tail -n 4
du -sh "$HOME" 2>/dev/null
echo
echo "v1 is ready in $V1. Add its tasks to ~/gpu_queue.txt (see scripts/nebula_queue.sh)."
