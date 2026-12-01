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


def test_pauses_before_a_batch_that_would_miss_the_deadline(monkeypatch, tmp_path):
    import time
    from ragrouter.pipelines.graph import pipeline as gp

    p = make()
    p.cfg = {"insert_batch": 2}
    p.working_dir = tmp_path
    p.stage_usage = {s: gp.Usage() for s in gp.STAGES}

    async def opened():
        return None

    p.open = opened
    docs = [SimpleNamespace(doc_id=str(i), title="t", text="x", nbytes=1) for i in range(4)]
    # one earlier batch took 10 minutes; only 5 minutes are left
    (tmp_path / "progress.jsonl").write_text('{"doc_ids": ["old"], "bytes": 1, "wall_s": 600, "timestamp": 0, "tokens": {}}\n')
    monkeypatch.setenv("RAGROUTER_DEADLINE", str(time.time() + 300))
    try:
        asyncio.run(p._insert_batches(docs))
        raise AssertionError("should have paused")
    except gp.BuildPaused as e:
        assert e.code == gp.PAUSED_EXIT
    assert p.rag.saves == 0  # nothing started

    monkeypatch.setenv("RAGROUTER_DEADLINE", str(time.time() + 3600))
    asyncio.run(p._insert_batches(docs))
    assert p.rag.saves == 2  # both batches ran, one save each


def test_build_stops_before_the_quota_fills(monkeypatch):
    from ragrouter.pipelines.graph import pipeline as gp

    cfg = {"home_quota_gb": 20, "min_free_gb": 3}
    monkeypatch.setattr(gp, "home_usage_gb", lambda: 18.5)
    try:
        gp.check_disk(cfg)
        raise AssertionError("should have stopped")
    except SystemExit as e:
        assert e.code == gp.DISK_STOP_EXIT
    monkeypatch.setattr(gp, "home_usage_gb", lambda: 15.0)
    gp.check_disk(cfg)  # enough room: carries on
    gp.check_disk({})   # no quota configured: no check


def test_disk_guard_keeps_room_for_a_crash_safe_save(monkeypatch, tmp_path):
    from ragrouter.pipelines.graph import pipeline as gp

    big = tmp_path / "vdb_entities.json"
    with open(big, "wb") as f:
        f.truncate(2_500_000_000)  # 2.5 GB file, sparse: takes no real space
    monkeypatch.setattr(gp, "home_usage_gb", lambda: 16.8)
    cfg = {"home_quota_gb": 20, "min_free_gb": 1}
    gp.check_disk(cfg)  # 3.2 GB free covers the 1 GB minimum alone
    try:
        gp.check_disk(cfg, tmp_path)  # but not 1 GB plus a 2.5 GB temporary copy
        raise AssertionError("should have stopped")
    except SystemExit as e:
        assert e.code == gp.DISK_STOP_EXIT


def test_atomic_write_keeps_the_old_file_when_cut_short(tmp_path):
    from ragrouter.pipelines.graph import pipeline as gp

    f = tmp_path / "graph.graphml"
    f.write_text("old complete file")

    def good(obj, name):
        open(name, "w").write(obj)

    def cut_short(obj, name):
        open(name, "w").write(obj[:3])
        raise KeyboardInterrupt  # killed mid-write

    gp._atomic(good)("new complete file", str(f))
    assert f.read_text() == "new complete file"
    try:
        gp._atomic(cut_short)("newer file", str(f))
    except KeyboardInterrupt:
        pass
    assert f.read_text() == "new complete file"  # untouched by the interrupted save


class StatusRAG(FakeRAG):
    """LightRAG with a document-status store whose saves are recorded in order."""

    def __init__(self, fail=False):
        super().__init__()
        self.order, self.fail = [], fail
        rag = self

        class Status:
            async def index_done_callback(self):
                rag.order.append("status")

        self.doc_status = Status()

    async def _insert_done(self, *args, **kwargs):
        self.order.append("stores")
        await self.doc_status.index_done_callback()  # LightRAG saves the status with the rest

    async def ainsert(self, texts, ids=None):
        for _ in texts:
            await self._insert_done()
            await self.doc_status.index_done_callback()  # and sometimes on its own mid-batch
        if self.fail:
            raise RuntimeError("batch failed")


def test_document_status_is_saved_last_and_once():
    p = make()
    p.rag = StatusRAG()
    asyncio.run(p._ainsert_batch(["a", "b"], ["1", "2"]))
    assert p.rag.order == ["stores", "status"]
    assert "index_done_callback" not in vars(p.rag.doc_status)  # real method restored


def test_failed_batch_saves_nothing_and_restores_the_status_store():
    p = make()
    p.rag = StatusRAG(fail=True)
    try:
        asyncio.run(p._ainsert_batch(["a"], ["1"]))
    except RuntimeError:
        pass
    assert p.rag.order == []  # neither the stores nor the status record were written
    assert "index_done_callback" not in vars(p.rag.doc_status)
