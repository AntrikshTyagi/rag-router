"""Deferred judging (v2): E3 answers and marks the run pending; `e3-judge` judges it later with the
judge model; labels and E4 refuse an unjudged run with exit 75, so a job list retries them."""
import asyncio
import json
from types import SimpleNamespace

import pytest

from ragrouter.experiments import common, e3
from ragrouter.pipelines.graph.pipeline import PAUSED_EXIT, BuildPaused


class FakeJudge:
    model = "judge-model"

    def __init__(self, served=("judge-model",)):
        self.calls = 0

        async def models():
            for m in served:
                yield SimpleNamespace(id=m)

        self.client = SimpleNamespace(models=SimpleNamespace(list=models))

    async def chat(self, messages, **kw):
        self.calls += 1
        return '{"winner": 1, "reason": "first"}'   # always the first answer: every criterion a tie


def setup(monkeypatch, tmp_path):
    queries = [SimpleNamespace(qid=f"q{i}", question=f"Q{i}?", qtype="global" if i % 2 else "single",
                               split="test", answers=[] if i % 2 else ["a"], gold_doc_ids=[]) for i in range(4)]

    class Svc:
        async def query(self, question, policy, qid, qtype, with_contexts=False):
            return SimpleNamespace(answer=f"{policy} answer"), ["ctx"]

        async def close(self):
            pass

    async def build_service(*a, **k):
        return Svc()

    def start_run(cfg, name, **meta):
        d = tmp_path / f"e3_run{len(list(tmp_path.glob('e3_run*')))}"
        d.mkdir()
        (d / "config.json").write_text(json.dumps({"run": {"name": name, **meta}}))
        return d

    judge = FakeJudge()
    monkeypatch.setattr(e3, "load_queries", lambda cfg: queries)
    monkeypatch.setattr(e3, "reference_slice", lambda cfg, mb: "10MB")
    monkeypatch.setattr(e3, "build_service", build_service)
    monkeypatch.setattr(e3, "build_llm", lambda cfg, section="llm": judge if section == "judge" else None)
    monkeypatch.setattr(e3, "warn_if_uncalibrated", lambda cfg: None)
    monkeypatch.setattr(e3, "start_run", start_run)
    monkeypatch.setattr(e3, "enrich", lambda log, q, cfg: {"qid": q.qid, "qtype": q.qtype, "split": q.split,
                                                           "error": None})
    monkeypatch.setattr(e3, "add_scores", lambda row, q: row)
    monkeypatch.setattr(e3, "summarize", lambda rows, cfg, n: {"judged": sum("judge" in r for r in rows)})
    monkeypatch.setattr(e3, "show", lambda s: None)
    cfg = {"experiments": {"e3": {"concurrency": 4, "bootstrap": 10}}, "paths": {"results_dir": str(tmp_path)},
           "judge": {"deferred": True, "base_url": "http://localhost:8000/v1", "max_tokens": 50}}
    return cfg, judge


def test_answers_first_then_judge_in_a_later_job(monkeypatch, tmp_path):
    cfg, judge = setup(monkeypatch, tmp_path)
    s = asyncio.run(e3.run(cfg))
    assert s["judge"] == e3.PENDING and s["judged"] == 0 and judge.calls == 0
    with pytest.raises(BuildPaused) as exc:  # train-router and E4 wait for the verdicts
        common.load_e3_answers(cfg, "10MB")
    assert exc.value.code == PAUSED_EXIT

    jcfg = {k: v for k, v in cfg.items() if k != "experiments"}  # as `ragrouter e3-judge` on base.yaml
    assert len(asyncio.run(e3.judge_pending(jcfg))) == 1
    run = tmp_path / "e3_run0"
    summary = json.loads((run / "summary.json").read_text())
    assert summary["judge"] == "judge-model" and summary["judged"] == 4  # 2 global questions x 2 routes
    pairs = [json.loads(l) for l in (run / "judge_pairs.jsonl").read_text().splitlines()]
    assert {p["judge_winner"] for p in pairs} == {"tie"}
    assert len((run / "verdicts.jsonl").read_text().splitlines()) == 2
    answers, _ = common.load_e3_answers(cfg, "10MB")
    assert answers["q1"]["graph"]["judge_winner"] == "tie"
    assert asyncio.run(e3.judge_pending(cfg)) == []  # nothing left


def test_judge_waits_for_a_paused_e3(monkeypatch, tmp_path):
    cfg, _ = setup(monkeypatch, tmp_path)
    run = tmp_path / "e3_run0"
    run.mkdir()
    part = tmp_path / "partial_e3_10MB_abc"
    part.mkdir()
    (part / "run_dir.txt").write_text(str(run))
    with pytest.raises(BuildPaused):
        asyncio.run(e3.judge_pending(cfg))


def test_judge_refuses_the_wrong_model(monkeypatch, tmp_path):
    cfg, _ = setup(monkeypatch, tmp_path)
    asyncio.run(e3.run(cfg))
    monkeypatch.setattr(e3, "build_llm", lambda cfg, section="llm": FakeJudge(served=("Qwen/Qwen3",)))
    with pytest.raises(SystemExit, match="not the judge"):
        asyncio.run(e3.judge_pending(cfg))


def test_inline_judging_without_deferred(monkeypatch, tmp_path):
    cfg, judge = setup(monkeypatch, tmp_path)
    cfg["judge"]["deferred"] = False
    s = asyncio.run(e3.run(cfg))
    assert s["judge"] == "judge-model" and s["judged"] == 4 and judge.calls > 0


def test_labels_wait_while_e3_is_answering(monkeypatch, tmp_path):
    cfg, _ = setup(monkeypatch, tmp_path)
    run = tmp_path / "e3_run0"
    run.mkdir()
    part = tmp_path / "partial_e3_10MB_abc"
    part.mkdir()
    (part / "run_dir.txt").write_text(str(run))
    with pytest.raises(BuildPaused):
        common.load_e3_answers(cfg, "10MB")
    with pytest.raises(SystemExit, match="Run that step first"):
        common.load_e3_answers(cfg, "50MB")  # nothing at all on 50 MB: a real failure
