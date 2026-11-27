#!/usr/bin/env bash
# The one LLM server every component shares (P4.1). Keep these flags fixed for all experiments.
# vLLM pins its own torch, so install it in a separate environment (README, "Setting up ecetesla4").
set -euo pipefail

MODEL="${MODEL:-cyankiwi/Qwen3-4B-Instruct-2507-AWQ-4bit}"   # must match llm.model in configs/base.yaml and docker-compose.yml

# Sized for one RTX 3070 (8 GB), tested on ecetesla4 with vLLM 0.34.0 on 2026-11-24:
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
if [[ "${VLLM_CUDAGRAPHS:-0}" == "1" ]]; then
  GRAPH_FLAGS=(--compilation-config '{"cudagraph_capture_sizes":[1,2,4,8]}')
else
  GRAPH_FLAGS=(--enforce-eager)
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
echo "vLLM: CUDA graphs ${VLLM_CUDAGRAPHS:-0}, prefix caching ${VLLM_PREFIX_CACHING:-0}"
exec vllm serve "$MODEL" \
  --host 127.0.0.1 \
  --port 8000 \
  --max-model-len 16384 \
  --kv-cache-dtype fp8 \
  "${GRAPH_FLAGS[@]}" \
  --max-num-seqs 32 \
  "${CACHE_FLAGS[@]}" \
  --gpu-memory-utilization 0.92 \
  --generation-config vllm \
  --seed 0
