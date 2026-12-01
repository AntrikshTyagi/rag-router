# v2: Qwen3-30B-A3B on nebula21 (RTX PRO 6000 Blackwell Max-Q, 96 GB)

Branch `v2-nebula`. Model `Qwen/Qwen3-30B-A3B-Instruct-2507-FP8` (3B of 30B parameters active per
token, 32k window), vLLM 0.34.0, LightRAG 1.4. Same data, chunking, embedder, prompts and context
budgets as v1. GPU through the course queue: 2-hour jobs, shared with other groups. Numbers from
`scripts/results_summary.py` (Nov 30, 19:47 UTC). Status: **10 MB built; 30 MB rebuilding**.
Plan: 30, 40 and 50 MB; E3 at 10, 30 and 50 MB.

## Graph build per corpus size

| Step | Text | GPU hours | h per MB | KB per min | LLM tokens | Completion tokens | LLM calls | Tokens per KB |
|---|---|---|---|---|---|---|---|---|
| 10 MB (from empty) | 10.0 MB, 4,282 docs | 6.6 | 0.66 | 25.1 | 98.2 M | 16.1 M | 22,201 | 9,824 |
| 10 -> 30 MB, first attempt (to Nov 30 crash) | 13.8 MB, 4,400 docs | 14.0 | 1.01 | 16.4 | 155.9 M | 34.4 M | 33,352 | 11,317 |
| 10 -> 30 MB, rebuild (in progress, cached) | 1.7 MB so far | 0.9 | 0.52 | 32.2 | 0.9 M | 0.4 M | 325 | (cache) |

| Graph | Nodes | Edges | On disk |
|---|---|---|---|
| 10 MB | 100,351 | 127,475 | 1.49 GB |
| about 24 MB (first attempt, `30MB_broken`) | 248,628 | 322,226 | 3.76 GB |

## v1 against v2 at 10 MB

| | v1 (4B, RTX 3070) | v2 (30B-A3B, RTX PRO 6000) | v2 / v1 |
|---|---|---|---|
| GPU hours | 33.4 (13 after the save fix) | 6.6 | 5.1x faster (2 to 2.6x against v1 fixed) |
| LLM tokens | 91.4 M | 98.2 M | +7% |
| Completion tokens | 13.2 M | 16.1 M | +22% |
| LLM calls | 21,281 | 22,201 | +4% |
| Graph nodes | 79,975 | 100,351 | **+25%** |
| Graph edges | 84,552 | 127,475 | **+51%** |

The larger model writes about a fifth more output from the same chunks and extracts a quarter more
entities and half again as many relations. Prompt tokens are nearly the same (same chunks, same
prompts). From 10 to 30 MB the gap widens: 11,317 tokens per KB against v1's 9,188, and 2.5 M
completion tokens per MB against 1.6 M. Whether the richer graph improves the graph route's answers
is what E3 at 10, 30 and 50 MB measures.

## Analysis

**Speed is limited by LightRAG, not by the GPU.** At 50-document batches vLLM had 5 to 23 requests
running, none waiting, and 2% of its context cache in use. Batches tail off while the longest
documents finish. Raising `max_parallel_insert` 8 -> 16 and batches 50 -> 100 gave about 20%
(13.7 KB per min against about 11 at the same stage). The 30 MB step is slower per MB than 10 MB
(1.01 against 0.66 h per MB) because the graph is larger and each merge touches more entities.

**Elapsed time is about double GPU time.** Jobs alternate with other groups, and each job spends
about 30 s starting vLLM and up to 8 minutes of margin before its 2-hour limit.

## Changes and their measured effect

| Date | Change | Effect |
|---|---|---|
| Nov 28 | First job: FP8 30B model on Blackwell (SM 120), 32k window | Worked; 1,169,408 tokens of context cache (36 full 32k requests) |
| Nov 28 | First build job waited 6.5 h, then failed on a missing 50 MB slice | 50 MB slice built on the CPU outside the queue; data checks moved out of GPU jobs |
| Nov 29 | Queue re-ran every job over 1 hour (Celery `acks_late`, Redis 1-hour visibility timeout) | Each repeat rebuilt the vector index (about 10 min); repeats now exit at once; reported to staff |
| Nov 29 | 16 documents at once, batches of 100, 48 parallel calls | About 20% faster |
| Nov 30 | A 100-document batch started with too little time; job stopped mid-save | 30 MB graph file found empty; rebuild from 10 MB with the saved extraction cache |
| Nov 30 | Per-document pause estimate; stopped jobs end their whole process tree and requeue; crash-safe saves | No interrupted save can corrupt a file any more |
| Nov 30 | Shared job list: v1's experiments and v2's builds take turns | v1 runs on the same GPU as v2, so latency and cost are directly comparable |

## Experiments

Planned: E3 at 10, 30 and 50 MB; routers, integration test, E4 and E2 at 10 MB. Added here as they
finish.
