"""Graph route (Phase 3): LightRAG (Guo et al. 2025), used for indexing and retrieval only.

Index time  LightRAG chunks each document and the shared LLM extracts entities
            and relations into a graph, then merges their descriptions.
Query time  one LLM call extracts keywords from the question; graph and vector
            lookups assemble a context. We request the context only
            (only_need_context) and hand it to the shared generator, so both
            routes answer through the same prompt.

Every LLM call goes through a wrapper that counts tokens and tags the stage:
extraction, merge, or query_keywords (P3.3, P3.13).

Indexing is resumable (P3.8): documents go in batches and each finished batch is
appended to <working_dir>/progress.jsonl with its time and tokens. LightRAG's
extraction cache stays on so a restarted batch does not redo finished LLM calls;
its query cache is off so repeated questions are never served for free.
Tokens are counted when the call is made and stored in progress.jsonl, so work
answered from the cache after a restart has already been counted once. (Calls
made in a batch that was killed before finishing are the one thing not counted.)

Written against lightrag-hku 1.4.x and NOT yet run against a live install.
Lines most likely to need a tweak on another release are marked `# API:`.
"""
from __future__ import annotations

import json
import shutil
import time
from pathlib import Path

from ...logschema import LLMCall
from ...types import Retrieval, Usage
from ..base import Pipeline, dir_bytes

STAGES = ("extraction", "merge", "query_keywords")


def stage_of(prompt: str, system_prompt: str | None, kwargs: dict) -> str:
    """Which LightRAG stage issued this LLM call. Heuristic on the prompt text --
    confirm against the prompts of the release you pin."""  # API
    if kwargs.get("keyword_extraction"):
        return "query_keywords"
    head = ((system_prompt or "") + " " + prompt)[:1500].lower()
    return "merge" if "summar" in head and "entity_types" not in head and "entity types" not in head else "extraction"


class GraphPipeline(Pipeline):
    name = "graph"

    def __init__(self, cfg: dict, llm, embedder, working_dir: str):
        self.cfg, self.chunking = cfg["graph"], cfg["chunking"]
        self.llm, self.embedder = llm, embedder
        self.working_dir = Path(working_dir)
        self.rag = None
        self.stage_usage = {s: Usage() for s in STAGES}

    # ---- LLM wrapper (P3.2, P3.3)
    def _model_func(self, query_calls: list | None = None):
        """LightRAG-compatible LLM function. With `query_calls`, the call belongs to one
        query's retrieval and is appended to that list for the query's log record."""
        llm, max_tokens, stages = self.llm, self.cfg.get("llm_max_tokens", 3000), self.stage_usage

        async def model_func(prompt, system_prompt=None, history_messages=None, **kwargs):
            msgs = [{"role": "system", "content": system_prompt}] if system_prompt else []
            msgs += list(history_messages or [])
            msgs.append({"role": "user", "content": prompt})
            call, t0 = Usage(), time.perf_counter()
            text = await llm.chat(msgs, usage=call, max_tokens=max_tokens)
            stage = "query_keywords" if query_calls is not None else stage_of(prompt, system_prompt, kwargs)
            stages[stage].add(call.prompt, call.completion)
            if query_calls is not None:
                query_calls.append(LLMCall("keyword_extraction", call.prompt, call.completion,
                                           time.perf_counter() - t0))
            return text

        return model_func

    async def open(self) -> None:
        if self.rag is not None:
            return
        from lightrag import LightRAG
        from lightrag.utils import EmbeddingFunc

        emb = self.embedder

        async def embed(texts):
            return await emb.aencode(list(texts))

        self.working_dir.mkdir(parents=True, exist_ok=True)
        self.rag = LightRAG(  # API: constructor fields
            working_dir=str(self.working_dir),
            llm_model_func=self._model_func(),
            llm_model_name=self.llm.model,
            llm_model_max_async=self.cfg.get("workers", 16),
            embedding_func=EmbeddingFunc(embedding_dim=emb.dim, max_token_size=emb.max_tokens, func=embed),
            chunk_token_size=self.chunking["chunk_tokens"],  # P3.5: same size and overlap as the vector route
            chunk_overlap_token_size=self.chunking["overlap_tokens"],
            enable_llm_cache_for_entity_extract=True,  # resumability
            enable_llm_cache=False,  # never answer a repeated query from cache
            **self.cfg.get("init_kwargs", {}),
        )
        await self.rag.initialize_storages()
        try:  # API: needed on 1.3 / early 1.4; folded into initialize_storages later
            from lightrag.kg.shared_storage import initialize_pipeline_status

            await initialize_pipeline_status()
        except ImportError:
            pass

    async def close(self) -> None:
        if self.rag is not None:
            await self.rag.finalize_storages()
            self.rag = None

    # ---- indexing (P3.8, P3.9, P3.14)
    @property
    def _progress_file(self) -> Path:
        return self.working_dir / "progress.jsonl"

    def progress(self) -> list[dict]:
        if not self._progress_file.exists():
            return []
        return [json.loads(l) for l in self._progress_file.read_text().splitlines() if l.strip()]

    async def _insert_batches(self, docs) -> list[dict]:
        done = {i for p in self.progress() for i in p["doc_ids"]}
        todo = [d for d in docs if d.doc_id not in done]
        await self.open()
        bs, new = self.cfg.get("insert_batch", 50), []
        for i in range(0, len(todo), bs):
            batch = todo[i : i + bs]
            before = {s: u.copy() for s, u in self.stage_usage.items()}
            t0 = time.perf_counter()
            await self._ainsert_batch([f"{d.title}\n{d.text}" for d in batch], [d.doc_id for d in batch])
            entry = {"doc_ids": [d.doc_id for d in batch], "bytes": sum(d.nbytes for d in batch),
                     "wall_s": time.perf_counter() - t0, "timestamp": time.time(),
                     "tokens": {s: (self.stage_usage[s] - before[s]).to_dict() for s in STAGES}}
            with self._progress_file.open("a") as f:
                f.write(json.dumps(entry) + "\n")
            new.append(entry)
            print(f"    graph: {i + len(batch)}/{len(todo)} docs, batch {entry['wall_s']:.0f} s", flush=True)
        return new

    async def _ainsert_batch(self, texts: list[str], ids: list[str]) -> None:
        """Insert one batch, saving LightRAG's stores once at the end instead of after every document.

        LightRAG calls `_insert_done` after each document, which rewrites the whole graph and
        every store to disk. On ecetesla4 (graph of about 110k nodes on NFS) that left the GPU
        idle about 45% of the time. Saving once per batch writes the same graph; only the time of
        the write changes. On disk, the stores and progress.jsonl now move together, batch by
        batch, so a killed batch is redone whole on resume.
        `graph.persist_per_batch: false` restores LightRAG's own behaviour."""
        rag = self.rag
        orig = getattr(rag, "_insert_done", None)  # API: lightrag-hku 1.4.x
        if not self.cfg.get("persist_per_batch", True) or orig is None:
            await rag.ainsert(texts, ids=ids)  # API
            return

        async def deferred(*args, **kwargs):
            return None

        rag._insert_done = deferred
        try:
            await rag.ainsert(texts, ids=ids)  # API
        finally:
            del rag._insert_done  # back to the class method
        await orig()

    def _stats_from(self, docs, entries: list[dict]):
        stages = {s: {"prompt": 0, "completion": 0, "calls": 0} for s in STAGES}
        for e in entries:
            for s in STAGES:
                for k in stages[s]:
                    stages[s][k] += e["tokens"][s][k]
        usage = Usage(*(sum(stages[s][k] for s in STAGES) for k in ("prompt", "completion", "calls")))
        return self._stats(docs, sum(e["wall_s"] for e in entries), usage, stages, **self.graph_size())

    async def build(self, docs, resume: bool = False):
        """From empty. Reported time and tokens are the sum over all batches recorded in
        progress.jsonl, so a build that was interrupted and resumed still reports its full cost."""
        if not resume:
            await self.close()
            shutil.rmtree(self.working_dir, ignore_errors=True)
        await self._insert_batches(docs)
        return self.total_stats(docs)

    async def insert(self, docs):
        """Incremental insert (E5, and E1's incremental growth). Stats cover this call only."""
        return self._stats_from(docs, await self._insert_batches(docs))

    def total_stats(self, docs):
        """Cumulative cost of everything ever indexed into this working directory."""
        return self._stats_from(docs, self.progress())

    def graph_size(self) -> dict:
        """Entity and relation counts from LightRAG's default GraphML store, if present."""  # API
        files = list(self.working_dir.rglob("*.graphml"))
        if not files:
            return {}
        import networkx as nx

        g = nx.read_graphml(files[0])
        return {"entities": g.number_of_nodes(), "relations": g.number_of_edges()}

    # ---- snapshot / restore (P3.15)
    async def snapshot(self, dst) -> None:
        await self.close()  # flush to disk first
        shutil.rmtree(dst, ignore_errors=True)
        shutil.copytree(self.working_dir, dst)

    async def restore(self, src) -> None:
        await self.close()
        shutil.rmtree(self.working_dir, ignore_errors=True)
        shutil.copytree(src, self.working_dir)

    # ---- retrieve (P3.10 - P3.13)
    async def retrieve(self, question: str, qvec=None) -> Retrieval:
        from lightrag import QueryParam

        await self.open()
        calls: list[LLMCall] = []
        param = QueryParam(  # API: model_func is the per-query LLM override; it records this query's calls
            mode=self.cfg.get("mode", "hybrid"),
            only_need_context=True,
            model_func=self._model_func(calls),
            **self.cfg.get("query_kwargs", {}),
        )
        ctx = await self.rag.aquery(question, param=param)
        return Retrieval([ctx] if isinstance(ctx, str) and ctx else [], [], calls)

    def storage_bytes(self) -> int:
        return dir_bytes(self.working_dir)
