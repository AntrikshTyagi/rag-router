# Report inputs that are written, not computed

Templates for the plan's writing tasks. Fill them in as the numbers arrive.

## Compute statement (P0.11) and software versions (P8.9)

Every run folder has an `env.json` with the GPU model and VRAM, CPU cores, RAM, free disk,
package versions and git commit. Copy from the first real run.

> All experiments ran on ecetesla4, a shared University of Waterloo ECE teaching server with one
> NVIDIA GeForce RTX 3070 (8 GB), a 12-core AMD Ryzen 9 5900X, about 115 GiB of RAM and a network
> home directory (about 117 MB/s). The GPU served the LLM (Qwen3-4B-Instruct-2507 in a 4-bit AWQ
> build, vLLM 0.34.0, 16k-token window, 8-bit context cache, CUDA graphs off); embedding, Qdrant,
> the graph store, the API and the load generator ran on CPU. We had ⟨H⟩ GPU-hours over ten
> weeks, on a machine shared with other students.

Sources for these figures, so they can be rechecked:

- **GPU, driver, CUDA:** `nvidia-smi`, 2026-11-24.
- **CPU:** the ECE server status page; confirm with `nproc` or `lscpu`.
- **RAM:** vLLM's startup log ("Available RAM: 114.67 GiB").
- **Disk speed:** a 15 GiB `dd` write to `/home`.
- **Still to fill:** GPU-hours, and copy the rest from the first real run's `env.json`.

The model change belongs in the limits statement (P0.14): an 8 GB GPU forced a 4B model in
4-bit and a 16k window, below the 7–8B model and 32k window the proposal planned.

## Cost model (P0.8)

Formulas are in `ragrouter/cost.py`. To fill in and cite:

> Query cost is token based: prompt and completion tokens times a rate per 1,000 tokens.
> The rates are ⟨…⟩ and ⟨…⟩ USD, derived from a GPU price of ⟨…⟩ USD per hour (⟨source⟩) and
> the throughput measured at ⟨N⟩ parallel requests (`bench-llm_*/summary.json`). Indexing cost
> is GPU-seconds times the same hourly price. The vector index is built on CPU and so has
> no GPU cost; its wall time is reported separately.

## GPU-hour budget (P0.12)

| Use | Budget (h) | Used (h) | Source |
|---|---|---|---|
| Graph indexing (10, 30, 100 MB) | | | `e1_*/builds.jsonl`, `gpu_s` |
| Router label generation (E3, all splits) | | | wall time of the `e3_*` run (not in `gpu-hours`) |
| Load tests (E2, E4 online) | | | warm-up + duration × points × repeats |
| Judging and RAGAS | | | |
| E5 | | | `e5_*/updates.jsonl`, `gpu_s` |
| Reserve | | | |

## Scale gate (P0.13)

`ragrouter scale-gate` after the 10 MB build prints projected hours per slice and the verdict under
the rule in `configs/base.yaml` (`compute.gate_fraction`). Record the output and the ceiling decided.
The projection is linear; if E1's measured growth exponent is above 1, the real cost is higher.

## Limits statement (P0.14, P8.12)

| Scalability dimension | Capped by | Evidence |
|---|---|---|
| Corpus size | GPU-hours for graph indexing | E1 tokens and time per MB; scale-gate projection |
| Client count | one GPU's batching and VRAM | E2 throughput plateau and p99 growth; `bench-llm` |
| Distribution | single node | no distributed claims are made |

## Published results and gap (P0.15, P0.16, P8.11)

Read 2026-11-23 from the arXiv versions named in the table. The page references for [4] and
[7] still need filling in before this goes into the report.

Page references:

- [2], [3] and [5]: printed page numbers of the arXiv versions named.
- [4] and [7]: no page numbers came out of the PDF text, so these cite section and table.
  Add the page numbers by hand. [7]'s NAACL proceedings pages are 7036–7050.
- [5]: table numbers differ between the arXiv PDF and HTML versions, so it is cited by page
  and appendix section.

Every number below was read twice, from the PDF and from a second copy (the arXiv HTML
version, or a second PDF read for [4]), and both readings agree.

### P0.15: published results

| Paper (version read) | Datasets | Metric | Headline quality numbers | Cost and efficiency reported |
|---|---|---|---|---|
| [2] Edge et al., GraphRAG ([arXiv 2404.16130 v2](https://arxiv.org/pdf/2404.16130)) | Podcast transcripts, about 1M tokens; news articles (MultiHop-RAG corpus), about 1.7M tokens; 125 generated global questions each (pp. 7–8) | Pairwise LLM judge on comprehensiveness, diversity and empowerment, 5 repeats; claim-based metrics (pp. 7–8, 11) | Win rate against vector RAG: comprehensiveness 72–83% (podcast) and 72–80% (news); diversity 75–82% and 62–71% (p. 9) | Podcast index took 281 min with gpt-4-turbo; indexing tokens not reported (p. 9). Context per query, root level against full-text summarisation: 26,657 vs 1,014,611 tokens (podcast), 39,770 vs 1,707,694 (news) (Table 2, p. 10). No latency reported |
| [3] Guo et al., LightRAG ([arXiv 2410.05779 v2](https://arxiv.org/pdf/2410.05779v2.pdf)) | UltraDomain: Agriculture (2.0M tokens), CS (2.3M), Legal (5.1M), Mix (0.6M) (Table 4, p. 13) | Pairwise LLM judge (GPT-4o-mini) on comprehensiveness, diversity, empowerment and overall, positions alternated (p. 6) | Overall win rate against NaiveRAG: 67.6% (Agriculture), 61.2% (CS), 84.8% (Legal), 60.0% (Mix). Against GraphRAG: 54.8%, 52.0%, 52.8%, 49.6% (Table 1, p. 7) | Retrieval on Legal: under 100 tokens and 1 API call, against GraphRAG's 610 × 1,000 tokens and hundreds of calls. Incremental update: GraphRAG about 1,399 × 2 × 5,000 tokens (p. 9). No latency measured |
| [4] Han et al., RAG vs GraphRAG ([arXiv 2502.11371 v3](https://arxiv.org/pdf/2502.11371v3)) | NQ, HotpotQA, MultiHop-RAG, NovelQA; query-based summarisation sets (§4.1, §5.1) | F1 (NQ, HotpotQA); accuracy (MultiHop-RAG, NovelQA); ROUGE-2, BERTScore and LLM judge for summaries | Llama-3.1-8B: NQ F1 RAG 64.78, Community-GraphRAG local 63.01, global 54.48; HotpotQA F1 60.04, 61.66, 45.16 (§4.2, Table 1). MultiHop-RAG accuracy: RAG 67.02, local 69.01 (Table 2) | On MultiHop-RAG, construction took 135 s for RAG, 5,560 s for Community-GraphRAG and 7,702 s for KG-GraphRAG; storage 127, 165 and 117 MB (§4.6, Table 4). Indexing tokens not reported. Retrieved context 9,770 tokens for GraphRAG vs 3,631 for RAG (appendix, token-matched analysis). Latency not measured under load |
| [5] Xiang et al., When to use graphs ([arXiv 2506.05690 v3](https://arxiv.org/pdf/2506.05690v3), ICLR 2026) | GraphRAG-Bench: novel corpus (Project Gutenberg, 56k to 1.1M tokens) and medical corpus (NCCN guidelines); 4,076 questions in 4 task levels (pp. 4–5, 24, 27) | Accuracy, ROUGE-L, faithfulness, evidence recall and coverage (pp. 6–7) | Novel corpus, GPT-4o-mini. Fact retrieval: RAG with rerank 60.92 vs HippoRAG2 60.14 and MS-GraphRAG 49.29. Complex reasoning: HippoRAG2 53.38 vs RAG 42.93. Summarise: MS-GraphRAG 64.40 vs RAG 51.30 (generation-accuracy table, p. 7) | Prompt tokens per query: vanilla RAG 879, HippoRAG2 1,008, MS-GraphRAG local 38,707, LightRAG 100,832, MS-GraphRAG global 331,375 (p. 9). Indexing one ~56k-token novel: LightRAG 710 s and 474,172 tokens; MS-GraphRAG 292 s and 654,673 tokens (App. G.3, p. 27). No latency measured |
| [7] Jeong et al., Adaptive-RAG ([arXiv 2403.14403 v2](https://arxiv.org/pdf/2403.14403), NAACL 2024) | SQuAD, NQ, TriviaQA (single-hop); MuSiQue, HotpotQA, 2WikiMultiHopQA (multi-hop); 500 test questions each (§4.1, §4.4) | EM, F1, accuracy, retrieval steps, time per query relative to single-step (§4.3) | Average over the 6 datasets, GPT-3.5: Adaptive-RAG F1 50.91 at 1.46× single-step time; single-step 46.99 at 1.00×; multi-step 50.87 at 3.33× (Table 1). Classifier accuracy 54.52% (Table 4) | Time per query by route: no retrieval 0.35 s, single-step 3.08 s, multi-step 27.18 s (Table 3). One run on A100 80 GB GPUs; concurrency not stated (App. A.3). BM25 retriever; indexing cost not reported |

### P0.16: what each paper measures

| Paper | Indexing cost | Latency under load | Per-query routing between vector RAG and GraphRAG |
|---|---|---|---|
| [2] Edge et al. | Partly: one wall time (281 min), no tokens and no scaling | No | No; fixed conditions compared |
| [3] Guo et al. | Partly: token estimates for retrieval and updates, no measured build cost | No | No; one hybrid mode for every query |
| [4] Han et al. | Partly: build time and storage on one corpus, no tokens and no scaling | No | Yes: an LLM classifies each query as fact-based (RAG) or reasoning-based (GraphRAG), +1.1% on MultiHop-RAG with 70B. Router accuracy and cost are not reported (§4.5) |
| [5] Xiang et al. | Yes: time and tokens per method, on one small novel | No | No; guidelines only (App. B) |
| [7] Jeong et al. | No | No; per-query time, concurrency not stated | Routes between no, single-step and multi-step retrieval, not between vector RAG and GraphRAG |

**Newer work the proposal does not cite.** Each of these narrows the gap, so consider adding them to related work:

| Paper | What it does | Indexing cost | Latency under load |
|---|---|---|---|
| EA-GraphRAG, Dong et al. ([arXiv 2602.03578](https://arxiv.org/abs/2602.03578), Feb 2026, under review) | Routes each query between dense RAG and a HippoRAG2-style graph, using an MLP over syntactic features, with fusion for borderline scores. Mixed NQ/PopQA/HotpotQA/2Wiki accuracy: 71.6, against 65.3 always-dense and 68.5 always-graph (Table 1) | No | No; retrieval time per query only (dense 0.08 s, graph 3.23 s, routed 2.19 s; Table 4) |
| RAGRouter-Bench, Wang et al. ([arXiv 2602.00296](https://arxiv.org/abs/2602.00296), v2 Apr 2026) | Benchmark for routing among LLM-only, naive RAG, GraphRAG, hybrid and iterative RAG over 4 corpora, scored on accuracy and tokens. Example: MuSiQue router 35.0% at 7.5k tokens vs hybrid 38.6% at 22k (§4.2) | Discussed, no totals given | No wall-clock latency |
| Bansal and Agarwal ([arXiv 2604.03455](https://arxiv.org/abs/2604.03455), Apr 2026) | Lightweight classifier routers on RAGRouter-Bench | Not checked | Not checked |

### P0.16: gap statement (draft)

> Graph-based RAG beats vector RAG on corpus-wide and multi-hop questions but loses on simple
> factual ones [2], [4], [5], and it costs far more to index and to query: up to 100k prompt
> tokens per LightRAG query against under 1k for vector RAG [5]. Per-query routing between the
> two has begun to appear [4], [EA-GraphRAG], [RAGRouter-Bench], and adaptive retrieval
> routing is established [7]. However, every one of these studies scores routing by quality
> and, at most, tokens or single-query time. None measures how indexing cost grows with corpus
> size alongside the routing decision, or how routing changes tail latency and throughput when
> many clients share one model server. We study routing between vector RAG and LightRAG as a
> systems trade-off on a single GPU, reporting indexing cost against corpus size (E1), latency
> under load (E2, E4) and quality per query type (E3).

The gap statement is a draft for the team to edit. Before relying on its last two sentences,
check the full text of EA-GraphRAG and RAGRouter-Bench: only their main results were read.

Comparison with our E3 (P8.11): our numbers come from `e3_*/summary.json` (test split, 95% bootstrap CI).
