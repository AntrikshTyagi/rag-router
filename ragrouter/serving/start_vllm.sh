#!/usr/bin/env bash
# The one LLM server every component shares (P4.1). Keep these flags fixed for all experiments.
# vLLM pins its own torch, so install it in a separate environment (README, "Setting up ecetesla4").
set -euo pipefail

MODEL="${MODEL:-Qwen/Qwen3-30B-A3B-Instruct-2507-FP8}"   # must match llm.model in configs/base.yaml and docker-compose.yml

# JUDGE=1: serve the E3 judge (judge.model, gpt-oss-20b) instead, in a job of its own
# (scripts/nebula_job.sh judge). Not measured, so plain settings: its own default KV cache
# (gpt-oss's attention sinks are not tested with an fp8 cache here) and prefix caching on, since
# every judge prompt starts with the same instructions. Same port: the GPU holds one model at a time.
if [[ "${JUDGE:-0}" == "1" ]]; then
  JUDGE_MODEL="${JUDGE_MODEL:-openai/gpt-oss-20b}"   # must match judge.model in configs/base.yaml
  echo "vLLM judge: $JUDGE_MODEL"
  exec vllm serve "$JUDGE_MODEL" \
    --host 127.0.0.1 \
    --port 8000 \
    --max-model-len 32768 \
    --max-num-seqs 64 \
    --enable-prefix-caching \
    --gpu-memory-utilization 0.90 \
    --generation-config vllm \
    --seed 0
fi

# v2 (branch v2-nebula): sized for the RTX PRO 6000 Blackwell (96 GB) on ece-nebula21, where it runs
# inside a gpu-submit job (scripts/nebula_job.sh). The v1 notes below are for the RTX 3070 (8 GB):
#   v2 --max-model-len 32768    the window the proposal planned; it fits easily in 96 GB.
#   v2 --max-num-seqs 64        room for graph.workers (32) plus E2's 32 clients.
#   v2 CUDA graphs on           default; VLLM_EAGER=1 turns them off.
# v1, tested on ecetesla4 with vLLM 0.34.0 on 2026-11-24:
#   --max-model-len 16384       32k needs a 2.25 GiB cache; only 0.77 GiB was left with CUDA graphs.
#                               Must match llm.max_model_len in configs/base.yaml.
#   --kv-cache-dtype fp8        halves the context cache; gave 29,696 tokens (1.81 full-length requests).
#   --enforce-eager             no CUDA graphs: frees 0.87 GiB for the cache, at some decode speed.
#   --max-num-seqs 32           the largest required load-test level (E2); less warm-up memory.
#   --no-enable-prefix-caching  repeated prompts would otherwise get faster on each repetition,
#                               making the three repeats in E2 and E4 non-independent (the
#                               default; VLLM_PREFIX_CACHING=1 below turns it on for builds only).
#   --generation-config vllm    ignore the model repo's generation_config.json, so every sampling
#                               setting comes from configs/base.yaml (P0.3).
#   --host 127.0.0.1            this machine only. The API has no password, and on 0.0.0.0 campus
#                               scanners reached it on day one; outside requests would also load
#                               the GPU and add noise to latency measurements.
# The embedder runs on CPU, so the GPU memory share only needs to leave room for other users.
#
# VLLM_CUDAGRAPHS=1 (experimental, 2026-11-27): CUDA graphs with small capture sizes in place of
# --enforce-eager, for faster generation. The first 10 MB graph build generated only about 73
# tokens/s in eager mode. Test before adopting: vLLM must still report a cache of at least
# 16,384 tokens at startup, and `ragrouter bench-llm` should show the gain. If adopted, make it
# the default here, and use it for every build and measurement from then on.
if [[ "${VLLM_EAGER:-0}" == "1" ]]; then   # v2: CUDA graphs by default; plenty of memory
  GRAPH_FLAGS=(--enforce-eager)
else
  GRAPH_FLAGS=()
fi
#
# VLLM_PREFIX_CACHING=1 (indexing only, 2026-11-27): reuse the shared start of prompts between
# calls. Every LightRAG extraction call begins with the same long instructions, so this saves
# prefill work during graph builds. Never use it for E2, E3 or E4: repeated questions would get
# faster on each repeat, and the three repeats would no longer be independent.
if [[ "${VLLM_PREFIX_CACHING:-0}" == "1" ]]; then
  CACHE_FLAGS=(--enable-prefix-caching)
else
  CACHE_FLAGS=(--no-enable-prefix-caching)
fi
echo "vLLM: $MODEL, eager ${VLLM_EAGER:-0}, prefix caching ${VLLM_PREFIX_CACHING:-0}"
exec vllm serve "$MODEL" \
  --host 127.0.0.1 \
  --port 8000 \
  --max-model-len 32768 \
  --kv-cache-dtype fp8 \
  "${GRAPH_FLAGS[@]}" \
  --max-num-seqs 64 \
  "${CACHE_FLAGS[@]}" \
  --gpu-memory-utilization 0.90 \
  --generation-config vllm \
  --seed 0
