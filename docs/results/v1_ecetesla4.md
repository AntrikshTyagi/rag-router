# v1: Qwen3-4B on ecetesla4 (RTX 3070, 8 GB)

Branch `staging`. Model `cyankiwi/Qwen3-4B-Instruct-2507-AWQ-4bit` (4-bit, 16k window), vLLM 0.34.0,
LightRAG 1.4, 50-document batches, 8 parallel LLM calls. Graph built from empty at 10 MB and grown
10 -> 30 -> 40 -> 50 MB (each step continues the previous graph; costs are cumulative from empty).
Builds ran on ecetesla4 from Nov 25 to Nov 30; experiments run on nebula21 from Nov 30 (same model).
Numbers from `scripts/results_summary.py` (Nov 30, 19:48 UTC). Status: **builds complete**.

## Graph build per corpus size

| Step | Text | GPU hours | h per MB | KB per min | LLM tokens | Completion tokens | LLM calls | Tokens per KB |
|---|---|---|---|---|---|---|---|---|
| 10 MB (from empty) | 10.0 MB, 4,282 docs | 33.4 | 3.34 | 5.0 | 91.4 M | 13.2 M | 21,281 | 9,139 |
| 10 -> 30 MB | 20.0 MB, 6,449 docs | 35.4 | 1.77 | 9.4 | 184.1 M | 31.7 M | 41,194 | 9,188 |
| 30 -> 40 MB | 10.0 MB, 519 docs | 13.6 | 1.36 | 12.2 | 83.1 M | 16.3 M | 18,237 | 8,335 |
| 40 -> 50 MB | 10.0 MB, 461 docs | 14.8 | 1.48 | 11.2 | 83.6 M | 16.7 M | 18,549 | 8,360 |

| Size (cumulative) | GPU hours | LLM tokens | LLM calls | Graph nodes / edges | On disk |
|---|---|---|---|---|---|
| 10 MB | 33.4 | 91.4 M | 21,281 | 79,975 / 84,552 | 1.19 GB |
| 30 MB | 68.8 | 275.5 M | 62,475 | 256,531 nodes (Nov 29 check) | 2.2 GB |
| 40 MB | 82.4 | 358.6 M | 80,712 | (grown in place into 50 MB) | 2.9 GB |
| 50 MB | 97.2 | 442.2 M | 99,261 | 406,274 / 445,198 | 6.0 GB |

Not in these records: the first 40 MB attempt (9 of 11 batches, about 11 GPU-hours on Nov 29), lost
when the disk quota filled (below). The 40 MB row is the rebuild alone, so it is the cost of building
40 MB once.

## Analysis

**Tokens grow linearly with text.** About 9,100 tokens per KB at 10 and 30 MB, and 8,300 to 8,400 at
40 and 50 MB. LightRAG sends each chunk through the model once, plus a gleaning pass and description
merges, so the work tracks the amount of text. The drop at 40 and 50 MB comes from the documents: the
steps above 30 MB are long Wikipedia articles (about 20 KB each, against about 3 KB below 30 MB), so
chunks are fuller and the fixed prompt per call is spread over more text. Calls per MB fall the same
way: about 2,100 below 30 MB, about 1,850 above. Tokens, not hours, are the hardware-independent
measure of build cost (E1).

**The graph grows a little faster than the text.** 5 times the text (10 -> 50 MB) gives 5.1 times the
nodes and 5.3 times the edges: new documents add entities, and also link to entities already there.

**Hours per MB fell because the build was fixed, not because of scale.** Build speed by day:

| Day | Batches | Text | KB per min | What changed |
|---|---|---|---|---|
| Nov 25 to 26 | 72 | 8.5 MB | 5.1 to 7.2 | first build: LightRAG saved the whole graph after every document |
| Nov 27 | 66 | 9.8 MB | 7.2 | 02:08 CUDA graphs and prefix caching (no gain); 11:20 save once per batch (2.6x) |
| Nov 28 | 77 | 11.8 MB | 10.0 | per-batch saves all day |
| Nov 29 to 30 | 21 | 20.0 MB | 11.2 to 12.9 | long articles: fewer, bigger batches |

## Changes and their measured effect

| Date | Change | Effect |
|---|---|---|
| Nov 24 | Qwen3-4B AWQ, 16k window, 8-bit context cache, eager mode (8 GB card) | Qwen3-8B did not fit; 29,696 tokens of context cache |
| Nov 27, 02:08 | CUDA graphs and prefix caching for builds | No measurable gain: 3.4 h per MB against 3.3 |
| Nov 27, 11:20 | LightRAG stores saved once per batch, not after every document | GPU had been idle about 45% of the time on saves; batches 31 -> 12 min, **2.6x faster** |
| Nov 29, 03:13 | Disk quota (20 GB) filled during a save | 40 MB graph file truncated; 40 MB rebuilt from the intact 30 MB graph; about 11 GPU-hours lost |
| Nov 29 | Quota guard before each batch; 50 MB grown in place | No further disk failures |
| Nov 30 | Crash-safe saves (temporary file, then rename; document record saved last) | Not needed by v1's builds (finished); protects every later step |

## Experiments

Run on nebula21 with v1's model and settings (`/home/group16/ece750-proj-v1`). Planned: E3 at 10 and
50 MB, routers, integration test, E4 and E2 at 10 MB. Results are added here as they finish.
