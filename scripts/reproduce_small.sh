#!/usr/bin/env bash
# Small-scale target (P8.8): reruns every experiment on the 10 MB slice only, from a fresh clone.
# Needs vLLM and Qdrant running (docker compose up -d) and the pinned environment.
# Global questions are generated and frozen without the hand review, so results are a
# reproduction check, not the reported numbers.
set -euo pipefail

S=(--set data.slices_mb=[10] --set data.reference_slice_mb=10 --set data.update_base_mb=10
   --set paths.artifacts_dir=artifacts_small --set paths.results_dir=results_small
   --set paths.tracked_dir= --set vector.collection_prefix=small)
r() { ragrouter "${S[@]}" "$@"; }   # each command picks its own config (configs/<command>.yaml)

r prepare
r build-corpus
r verify
r gen-global
r freeze-global
r gen-update-questions
r e1
r e3
r train-router
r integration-test
r e4
r e2
r e5
r plots
r gpu-hours
