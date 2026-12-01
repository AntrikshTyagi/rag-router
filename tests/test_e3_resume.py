"""E3 answers in checkpointed chunks, pauses before a deadline and resumes in the same run (v2)."""
import asyncio
import json
import time
from types import SimpleNamespace

import pytest

from ragrouter.experiments import e3
from ragrouter.pipelines.graph.pipeline import PAUSED_EXIT, BuildPaused


def setup(monkeypatch, tmp_path, n=10):
    asked = []
    queries = [SimpleNamespace(qid=f"q{i}", question=f"Q{i}?", qtype="single", split="test", answers=["a"],
                               gold_doc_ids=[]) for i in range(n)]

    class Svc:
        async def query(self, question, policy, qid, qtype, with_contexts=False):
            asked.append((qid, policy))
            return SimpleNamespace(answer="a"), ["ctx"]

        async def close(self):
            pass

    async def build_service(*a, **k):
        return Svc()

    runs = []

    def start_run(cfg, name, **meta):
        d = tmp_path / f"e3_run{len(runs)}"
        d.mkdir()
        runs.append(d)
        return d

    finished = {}
    monkeypatch.setattr(e3, "CHUNK", 3)
    monkeypatch.setattr(e3, "load_queries", lambda cfg: queries)
    monkeypatch.setattr(e3, "reference_slice", lambda cfg, mb: "10MB")
    monkeypatch.setattr(e3, "build_service", build_service)
    monkeypatch.setattr(e3, "build_llm", lambda cfg, section=None: None)
    monkeypatch.setattr(e3, "warn_if_uncalibrated", lambda cfg: None)
    monkeypatch.setattr(e3, "start_run", start_run)
    monkeypatch.setattr(e3, "enrich", lambda log, q, cfg: {"qid": q.qid, "qtype": q.qtype, "error": None})
    monkeypatch.setattr(e3, "add_scores", lambda row, q: row)
    monkeypatch.setattr(e3, "summarize", lambda rows, cfg, n: {"rows": len(rows)})
    monkeypatch.setattr(e3, "show", lambda s: None)
    monkeypatch.setattr(e3, "write_jsonl", lambda path, rows: None)
    monkeypatch.setattr(e3, "finish_run", lambda d, s: finished.update(dir=d, summary=s))
    cfg = {"experiments": {"e3": {"concurrency": 4, "bootstrap": 10}}, "paths": {"results_dir": str(tmp_path)},
           "mock": True, "judge": {}}
    return cfg, queries, asked, runs, finished


def test_pauses_then_resumes_in_the_same_run(monkeypatch, tmp_path):
    cfg, queries, asked, runs, finished = setup(monkeypatch, tmp_path)
    # Each chunk "takes" 100 s; only 120 s are left, so the second chunk would not fit.
    clock = [1000.0]
    monkeypatch.setattr(e3.time, "time", lambda: clock[0])
    orig_gather = asyncio.gather

    async def slow_gather(*aws):
        out = await orig_gather(*aws)
        clock[0] += 100
        return out

    monkeypatch.setattr(e3.asyncio, "gather", slow_gather)
    monkeypatch.setenv("RAGROUTER_DEADLINE", str(clock[0] + 120))
    with pytest.raises(BuildPaused) as e:
        asyncio.run(e3.run(cfg))
    assert e.value.code == PAUSED_EXIT
    assert len(asked) == 3 and not finished  # one chunk answered and saved

    monkeypatch.delenv("RAGROUTER_DEADLINE")
    asked.clear()
    asyncio.run(e3.run(cfg))
    assert len(asked) == 2 * len(queries) - 3  # nothing asked twice
    assert len(runs) == 1 and finished["dir"] == runs[0]  # same run folder
    assert finished["summary"]["rows"] == 2 * len(queries)
    assert not list(tmp_path.glob("partial_e3_*"))  # checkpoint removed once finished


def test_other_questions_start_a_new_checkpoint(monkeypatch, tmp_path):
    cfg, queries, asked, runs, finished = setup(monkeypatch, tmp_path)
    a = e3.partial_dir(cfg, "10MB", queries)
    b = e3.partial_dir(cfg, "10MB", queries[:5])
    assert a != b
