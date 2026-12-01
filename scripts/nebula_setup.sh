#!/usr/bin/env bash
# v2: one-time setup on ece-nebula21, as group16, with no GPU (run it outside gpu-submit):
#
#   sudo -u group16 -H bash
#   cd /home/group16/ece750-proj && bash scripts/nebula_setup.sh
#
# Everything goes under /home/group16 (100 GB quota; personal homes are 5 GB):
#   ~/vllm-env      vLLM, in its own environment (it pins its own torch)
#   ~/proj-env      this project, with CPU-only torch (the embedder runs on CPU)
#   ~/hf-cache      model weights (~31 GB), downloaded here so jobs never spend GPU time on it
#   ~/opt/qdrant-*  the Qdrant binary
# Safe to rerun: each step is skipped when already done.
set -euo pipefail
cd "$(dirname "$0")/.."

VLLM_ENV="${VLLM_ENV:-$HOME/vllm-env}"
VLLM_VERSION="${VLLM_VERSION:-0.34.0}"        # the version v1 used on ecetesla4
MODEL="$(grep -m1 -oP '^MODEL="\$\{MODEL:-\K[^}]+' ragrouter/serving/start_vllm.sh)"
export HF_HOME="${HF_HOME:-$HOME/hf-cache}"
export PIP_NO_CACHE_DIR=1
PROJ_ENV_PY="${PROJ_ENV:-$HOME/proj-env}/bin/python"

# Ubuntu's python3 may lack the venv module (package python3.12-venv, which needs root);
# fall back to virtualenv in the user's own site-packages.
make_venv() {
  [[ -x "$1/bin/python" ]] && return 0
  if ! python3 -m venv "$1" 2> /dev/null; then
    rm -rf "$1"
    python3 -m virtualenv --version > /dev/null 2>&1 || pip3 install -q --user --break-system-packages virtualenv
    python3 -m virtualenv -q "$1"
  fi
}

echo "== host $(hostname), user $(whoami), $(python3 --version)"
df -h "$HOME" | tail -n 1

echo "== vLLM $VLLM_VERSION into $VLLM_ENV"
if [[ ! -x "$VLLM_ENV/bin/vllm" ]]; then
  make_venv "$VLLM_ENV"
  "$VLLM_ENV/bin/pip" install -q --upgrade pip
  "$VLLM_ENV/bin/pip" install "vllm==$VLLM_VERSION"
fi
"$VLLM_ENV/bin/python" -c "import vllm, torch; print('vllm', vllm.__version__, '| torch', torch.__version__, '| built for CUDA', torch.version.cuda)"

echo "== project into ~/proj-env (CPU torch, spaCy model) and the offline tests"
make_venv "${PROJ_ENV:-$HOME/proj-env}"
bash scripts/gpu_session.sh install tests

echo "== model weights: $MODEL into $HF_HOME"
"$VLLM_ENV/bin/python" - "$MODEL" <<'PY'
import sys
from huggingface_hub import snapshot_download
print(snapshot_download(sys.argv[1]))
PY

echo "== embedder weights (CPU, used by both routes)"
EMB="$(grep -m1 -oP '^  model: \K\S+' <(sed -n '/^embedding:/,/^[a-z]/p' configs/base.yaml))"
"$PROJ_ENV_PY" -c "import sys; from sentence_transformers import SentenceTransformer; SentenceTransformer(sys.argv[1]); print('ok', sys.argv[1])" "$EMB"

echo "== Qdrant binary"
QDRANT_DOWNLOAD_ONLY=1 bash scripts/start_qdrant.sh

echo
echo "Setup done. Disk now: $(du -sh "$HOME" 2>/dev/null | cut -f1) of 100 GB."
echo "Next, a first GPU job (checks only, ~10 min):  gpu-submit bash scripts/nebula_job.sh check"
