"""The graph pipeline saves LightRAG's stores once per batch, not after every document."""
import asyncio
from types import SimpleNamespace

from ragrouter.pipelines.graph.pipeline import GraphPipeline


class FakeRAG:
    def __init__(self):
        self.saves = 0

    async def _insert_done(self, *args, **kwargs):
        self.saves += 1

    async def ainsert(self, texts, ids=None):
        for _ in texts:  # LightRAG saves after each document
            await self._insert_done()


def make(persist_per_batch=None):
    p = GraphPipeline.__new__(GraphPipeline)
    p.cfg = {} if persist_per_batch is None else {"persist_per_batch": persist_per_batch}
    p.rag = FakeRAG()
    return p


def test_saves_once_per_batch():
    p = make()
    asyncio.run(p._ainsert_batch(["a", "b", "c"], ["1", "2", "3"]))
    assert p.rag.saves == 1
    assert "_insert_done" not in vars(p.rag)  # class method restored


def test_restored_after_error():
    p = make()

    async def boom(texts, ids=None):
        raise RuntimeError("x")

    p.rag.ainsert = boom
    try:
        asyncio.run(p._ainsert_batch(["a"], ["1"]))
    except RuntimeError:
        pass
    assert p.rag.saves == 0  # nothing saved for a failed batch
    asyncio.run(p.rag._insert_done())
    assert p.rag.saves == 1  # the real method is back


def test_option_off_keeps_lightrag_behaviour():
    p = make(persist_per_batch=False)
    asyncio.run(p._ainsert_batch(["a", "b", "c"], ["1", "2", "3"]))
    assert p.rag.saves == 3
