# Results

One page per version. Each page has the build cost per corpus size, an analysis of what drove it, and
every change with its measured effect; experiment results are added as they finish.

| Version | Model | Hardware | Graphs | Page |
|---|---|---|---|---|
| v1 | Qwen3-4B Instruct 2507, 4-bit AWQ, 16k | ecetesla4: RTX 3070 8 GB (builds); nebula21 (experiments) | 10, 30, 40, 50 MB (10 and 50 MB kept) | [v1_ecetesla4.md](v1_ecetesla4.md) |
| v2 | Qwen3-30B-A3B Instruct 2507, FP8, 32k | nebula21: RTX PRO 6000 Blackwell Max-Q 96 GB | 10 MB; 30, 40, 50 MB in progress | [v2_nebula21.md](v2_nebula21.md) |

## At a glance (Nov 30)

| Size | v1 cumulative GPU hours | v1 tokens | v1 graph nodes | v2 cumulative GPU hours | v2 tokens | v2 graph nodes |
|---|---|---|---|---|---|---|
| 10 MB | 33.4 | 91.4 M | 79,975 | 6.6 | 98.2 M | 100,351 |
| 30 MB | 68.8 | 275.5 M | 256,531 | in progress | | |
| 40 MB | 82.4 | 358.6 M | | | | |
| 50 MB | 97.2 | 442.2 M | 406,274 | | | |

Build tokens grow linearly with text in both versions (about 8,300 to 9,800 tokens per KB; v2 higher
above 10 MB). Hours depend on hardware and on fixes made during the builds; tokens are the measure of
build cost that carries over.

## Setup and serving

**Data** (identical for v1 and v2; `ragrouter verify`):

| Slice | Documents | By source |
|---|---|---|
| 10 MB | 4,282 | 531 NQ, 3,142 HotpotQA, 609 MultiHop-RAG |
| 30 MB | 10,731 | adds 5,736 HotpotQA and 713 Wikipedia |
| 40 MB | 11,250 | adds 519 Wikipedia |
| 50 MB | 11,711 | adds 461 Wikipedia |
| 100 MB | 18,372 | adds 6,661 Wikipedia |

Questions: 531 single-hop (NQ), 2,786 multi-hop (HotpotQA and MultiHop-RAG), split 60/20/20; global
questions being reviewed (round 1: 36 of 125 usable; round 2 generated per news category).

**Vector index against graph at 10 MB** (same embedder and chunks for both versions; CPU):

| | v1 (built on ecetesla4) | v2 (nebula21) |
|---|---|---|
| Vector index build | 361 to 403 s (3 repeats) | 204 to 219 s (21 runs) |
| Graph build | 33.4 h (about 13 h after the save fix) | 6.6 h |
| Graph / vector time | about 120x to 310x | about 110x |
| On disk: vector / graph | 416 to 531 MB / 1.19 GB | 416 to 531 MB / 1.49 GB |

The vector index size varies between runs (416 or 531 MB) with Qdrant's background segment
optimisation; report the range. v2's vector index was built 21 times instead of 3 because the queue
re-ran early jobs (see v2's page).

**Serving throughput** (`ragrouter bench-llm`): v1 on the RTX 3070 (Nov 25):

| Parallel requests | Prompt tokens/s | Completion tokens/s |
|---|---|---|
| 1 | 4,162 | 51 |
| 8 | 4,210 | 389 |
| 32 | 4,189 | 1,262 |
| 64 | 4,186 | 1,310 |

Prefill is saturated by a single request; generation scales to about 32 parallel requests. At
$1.00 per GPU-hour and 8 parallel requests (E4's client count): $0.000066 per 1,000 prompt tokens and
$0.000715 per 1,000 completion tokens. Since v1's and v2's experiments both run on nebula21, both are
benchmarked there (phase `bench`) before E3; E3 and E4 take the rates of the newest benchmark for the
same model on the same GPU, and never rates from other hardware.

**Literature comparison and gap statement:** `docs/REPORT_INPUTS.md` (P0.15, P0.16).

## Refreshing the numbers

    cd /home/group16/ece750-proj && PYTHONPATH=$PWD ~/proj-env/bin/python scripts/results_summary.py --graphs
    cd /home/group16/ece750-proj-v1 && PYTHONPATH=$PWD ~/proj-env/bin/python ../ece750-proj/scripts/results_summary.py --graphs
