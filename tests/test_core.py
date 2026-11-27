import asyncio
import json

import numpy as np
import pytest

from ragrouter.eval.judge import agreement, export_for_labelling, judge_pair, overall, win_rate
from ragrouter.eval.metrics import (bootstrap_ci, contains_answer, exact_match, f1_score, gold_recall,
                                    growth_exponent)
from ragrouter.load.generator import closed_loop, max_sustainable, open_loop
from ragrouter.pipelines.chunker import Chunker
from ragrouter import cost, metrics
from ragrouter.config import finish_run, latest_run, load_config, run_meta, start_run
from ragrouter.logschema import LLMCall, QueryLog, QueryLogWriter, main as logschema_main, read_logs
from ragrouter.router import train as T
from ragrouter.router.features import NAMES, EntityCounter, feature_dict, handcrafted
from ragrouter.router.labels import label, succeeded
from ragrouter.router.policies import Heuristic, Learned, Oracle, Random, Static
from ragrouter.serving.generator import build_messages
from ragrouter.types import Query


def log(**over):
    base = dict(run_id="run", qid="q1", qtype="single", policy="learned", route="vector", answer="Paris",
                router_s=0.001, retrieval_s=0.01, generation_s=0.2, total_s=0.22, embed_s=0.005,
                llm_calls=[LLMCall("generation", 1000, 10, 0.2)], retrieved_ids=["d1#0"], context_chars=4000)
    return QueryLog(**{**base, **over})


# ---- config system and run folders (P0.6)
def test_extends_and_start_run(tmp_path):
    (tmp_path / "base.yaml").write_text("seed: 1\npaths: {results_dir: %s}\ndata: {a: 1, b: 2}\n" % (tmp_path / "results"))
    (tmp_path / "x.yaml").write_text("extends: base.yaml\ndata: {b: 3}\nexperiments: {x: {n: 5}}\n")
    (tmp_path / "y.yaml").write_text("extends: base.yaml\nexperiments: {y: {n: 7}}\n")
    (tmp_path / "both.yaml").write_text("extends: [x.yaml, y.yaml]\nseed: 9\n")
    cfg = load_config(tmp_path / "x.yaml")
    assert cfg["data"] == {"a": 1, "b": 3} and cfg["seed"] == 1 and "extends" not in cfg
    both = load_config(tmp_path / "both.yaml", ["data.a=10"])
    # base.yaml is applied once, so x.yaml's override of data.b survives y.yaml extending base again
    assert both["data"] == {"a": 10, "b": 3} and both["seed"] == 9 and set(both["experiments"]) == {"x", "y"}

    run = start_run(cfg, "e3", slice="100MB")  # the dummy experiment: a results folder with config.json
    name, stamp, commit = run.name.split("_")
    assert name == "e3" and len(stamp) == 15 and commit
    saved = json.loads((run / "config.json").read_text())
    assert saved["data"]["b"] == 3 and saved["run"] == {"id": run.name, "name": "e3", "slice": "100MB"}
    assert (run / "env.json").exists()
    assert latest_run(cfg, "e3", required=False) is None  # unfinished runs are ignored
    finish_run(run, {"ok": True})
    other = start_run(cfg, "e3", slice="10MB")
    finish_run(other, {"ok": True})
    assert other != run and latest_run(cfg, "e3", slice="100MB") == run and run_meta(other)["slice"] == "10MB"
    with pytest.raises(SystemExit):
        latest_run(cfg, "e3", slice="500MB")


# ---- log schema (P0.7)
def test_querylog_checks():
    ok = log().validate()
    assert ok.prompt_tokens == 1000 and ok.tokens == 1010 and ok.extra_llm_tokens == 0
    graph = log(route="graph", llm_calls=[LLMCall("keyword_extraction", 500, 40, 0.1), LLMCall("generation", 6000, 12, 0.2)],
                retrieval_s=0.15, total_s=0.4).validate()
    assert graph.tokens == 6552 and graph.extra_llm_tokens == 540
    assert QueryLog.from_dict(json.loads(json.dumps(graph.to_dict()))).validate() == graph

    bad = [
        dict(total_s=0.1),                                    # total less than its parts
        dict(policy="always_vector", route="graph"),          # always-vector must never route to graph
        dict(policy="always_graph", route="vector"),
        dict(llm_calls=[]),                                   # success without a generation call
        dict(llm_calls=[LLMCall("keyword_extraction", 5, 5)]),
        dict(llm_calls=[LLMCall("generation", 1, 1), LLMCall("generation", 1, 1)]),
        dict(llm_calls=[LLMCall("summarise", 1, 1)]),         # unknown stage
        dict(llm_calls=[LLMCall("generation", -1, 1)]),
        dict(route="sideways"), dict(route=None), dict(router_s=-1.0), dict(answer=None), dict(context_chars="4"),
    ]
    for over in bad:
        with pytest.raises(ValueError):
            log(**over).validate()
    # a failed request may have no route and no LLM call
    QueryLog(run_id="r", qid="q", policy="learned", route=None, total_s=1.0, error="timeout").validate()
    for d in ({**ok.to_dict(), "surprise": 1}, {k: v for k, v in ok.to_dict().items() if k != "qid"},
              {**ok.to_dict(), "llm_calls": [{"stage": "generation", "tokens": 3}]}):
        with pytest.raises(ValueError):
            QueryLog.from_dict(d)


def test_log_file_check(tmp_path, capsys):
    path = tmp_path / "queries.jsonl"
    w = QueryLogWriter(path)
    w.write(log())
    w.write(log(qid="q2", route="graph", policy="always_graph"))
    with pytest.raises(ValueError):
        w.write(log(total_s=0.0))  # invalid records are refused on write
    w.close()
    assert len(read_logs(path)) == 2 and logschema_main([str(path)]) == 0
    assert "2 records valid (1 vector, 1 graph" in capsys.readouterr().out
    with path.open("a") as f:
        f.write(json.dumps({**log().to_dict(), "total_s": 0.0}) + "\n")
    assert logschema_main([str(path)]) == 1 and "queries.jsonl:3" in capsys.readouterr().out
    assert logschema_main([]) == 2


# ---- cost model (P0.8)
def test_cost_model():
    rates = cost.rates_from_throughput(3.6, prompt_tokens_per_s=10_000, completion_tokens_per_s=500)
    assert rates == {"usd_per_1k_prompt_tokens": pytest.approx(1e-4), "usd_per_1k_completion_tokens": pytest.approx(2e-3)}
    cfg = {"gpu_usd_per_hour": 3.6, **rates}
    assert cost.query_cost(2000, 100, cfg) == pytest.approx(2 * 1e-4 + 0.1 * 2e-3)
    graph = log(route="graph", retrieval_s=0.15, total_s=0.4,
                llm_calls=[LLMCall("keyword_extraction", 500, 40), LLMCall("generation", 1500, 60)])
    assert cost.log_cost(graph, cfg) == pytest.approx(cost.query_cost(2000, 100, cfg))  # every LLM call counts
    empty = {"gpu_usd_per_hour": 3.6, "usd_per_1k_prompt_tokens": None, "usd_per_1k_completion_tokens": None}
    assert not cost.calibrated(empty) and cost.query_cost(2000, 100, empty) is None  # not calibrated yet
    assert cost.indexing_cost(7200, empty) == pytest.approx(7.2) and cost.indexing_cost(0, empty) == 0


# ---- scoring (P5.1)
def test_em_f1_containment():
    assert exact_match("The Eiffel Tower.", ["eiffel tower"]) == 1.0
    assert f1_score("Barack Obama", ["Obama"]) == pytest.approx(2 / 3)
    assert f1_score("Paris", ["London", "paris"]) == 1.0
    assert f1_score("yes it is", ["yes"]) == 0.0 and f1_score("Yes.", ["yes"]) == 1.0
    assert contains_answer("It was built in 1889 by Gustave Eiffel.", ["Gustave Eiffel"]) == 1.0
    assert contains_answer("unknown", ["no"]) == 0.0  # "no" inside "unknown" must not count
    assert contains_answer("no", ["no"]) == 1.0 and contains_answer("no, it was not", ["no"]) == 0.0
    assert gold_recall(["d1#0", "d1#3", "d7#1"], ["d1", "d2"]) == 0.5 and gold_recall([], []) is None
    assert metrics.f1("Barack Obama", ["Obama"]) == pytest.approx(2 / 3) and metrics.em("Paris", ["paris"]) == 1.0


def test_statistics():
    ci = bootstrap_ci([0.0, 1.0] * 50, 500)
    assert ci["ci_low"] < ci["mean"] == 0.5 < ci["ci_high"] and ci["n"] == 100
    assert bootstrap_ci([])["mean"] is None
    assert growth_exponent([10, 30, 100], [5, 15, 50]) == pytest.approx(1.0)
    assert growth_exponent([10, 100], [1, 100]) == pytest.approx(2.0)


# ---- judge (P5.3 - P5.5)
def test_judge_removes_position_bias(tmp_path):
    class AlwaysFirst:
        async def chat(self, messages, **kw):
            return '{"winner": 1, "reason": "first"}'

    class PrefersGood:
        async def chat(self, messages, **kw):
            text = messages[0]["content"]
            return '{"winner": %d, "reason": "better"}' % (1 if text.index("GOOD") < text.index("BAD") else 2)

    biased = asyncio.run(judge_pair(AlwaysFirst(), "q?", "GOOD", "BAD"))
    assert {v["winner"] for v in biased.values()} == {"tie"} and len(biased) == 3
    fair = asyncio.run(judge_pair(PrefersGood(), "q?", "BAD", "GOOD"))
    assert overall(fair) == "b" and fair["diversity"]["reason"] == "better"
    assert win_rate(["a", "b", "tie", "tie"], "a") == 0.5

    pairs = [{"qid": f"g{i}", "question": "q?", "vector": "V", "graph": "G", "judge_winner": "graph"} for i in range(10)]
    sheet, key = tmp_path / "s.csv", tmp_path / "s.key.json"
    assert export_for_labelling(pairs, sheet, key, n=6) == 6
    lines = sheet.read_text().splitlines()
    assert "judge" not in lines[0]  # blinded
    filled = [lines[0]] + [l + ("X" if ",G,V," in l else "Y") for l in lines[1:]]  # human always picks graph
    sheet.write_text("\n".join(filled))
    assert agreement(sheet, key) == {"n_labelled": 6, "agreement": 1.0}


# ---- chunker and generator prompt
def test_chunker_is_deterministic_and_overlapping():
    c = Chunker(None, chunk_tokens=10, overlap_tokens=2)
    text = " ".join(str(i) for i in range(25))
    chunks = c.split(text)
    assert [ch.split()[0] for ch in chunks] == ["0", "8", "16"] and chunks[-1].split()[-1] == "24"
    assert c.split("") == [] and c.split("a b") == ["a b"]
    doc = type("D", (), {"doc_id": "d1", "title": "T", "text": text})
    assert [cid for cid, _ in c.chunk_doc(doc)] == ["d1#0", "d1#1", "d1#2"] and c.chunk_doc(doc) == c.chunk_doc(doc)
    with pytest.raises(ValueError):
        Chunker(None, 10, 10)


def test_prompt_is_capped():
    messages, used = build_messages("q?", ["a" * 50, "b" * 50, "c" * 50], max_context_chars=70, system="S")
    assert used == 70 and "b" * 20 in messages[1]["content"] and "b" * 21 not in messages[1]["content"]
    assert "c" * 5 not in messages[1]["content"] and messages[1]["content"].endswith("Question: q?\nAnswer:")


# ---- router
def test_features_ignore_casing_and_question_mark():
    a, b = "Who directed the film Inception?", "who directed the film inception"
    assert (handcrafted(a, 1) == handcrafted(b, 1)).all() and len(handcrafted(a, 0)) == len(NAMES)
    f = feature_dict("Which is older, Waterloo or Ottawa?", 2)
    assert f["wh_which"] == 1 and f["n_comparison"] == 1 and f["n_entities"] == 2
    assert feature_dict("what are the main themes across the collection", 0)["n_scope"] >= 2
    assert feature_dict("how many countries are in all of africa", 0)["n_aggregation"] == 2


def test_entity_counter_regex():
    count = EntityCounter("regex")
    assert count("Who founded Microsoft and Apple Computer?") == 2
    assert count("Which river runs through the University of Waterloo?") == 1
    assert count("who sang i ran all the way home") == 0


def test_static_heuristic_oracle_random():
    h = Heuristic(EntityCounter("regex"))
    assert h.route("when was the eiffel tower built") == "vector"
    assert h.route("What are the main themes across the collection?") == "graph"
    assert h.route("Were Scott Derrickson and Ed Wood both of the same nationality?") == "graph"
    assert Static("graph").route("x") == "graph"
    o = Oracle({"a": "graph", "b": None})
    assert (o.route("x", qid="a"), o.route("x", qid="b"), o.route("x", qid="zz")) == ("graph", "vector", "vector")
    r = Random(0.3, seed=1)
    routes = [r.route(f"q{i}", qid=f"q{i}") for i in range(2000)]
    assert 0.25 < routes.count("graph") / 2000 < 0.35
    assert routes == [r.route(f"q{i}", qid=f"q{i}") for i in range(2000)]  # same question, same route


def test_labels_follow_the_proposal():
    assert label(True, True) == "vector" and label(True, False) == "vector"
    assert label(False, True) == "graph" and label(False, False) is None
    short = {"qtype": "single", "route": "vector", "error": None}
    assert succeeded({**short, "f1": 0.6, "contains": 0.0}, 0.5)
    assert succeeded({**short, "f1": 0.2, "contains": 1.0}, 0.5)  # right but verbose
    assert not succeeded({**short, "f1": 0.2, "contains": 0.0}, 0.5)
    assert not succeeded({**short, "f1": 1.0, "contains": 1.0, "error": "timeout"}, 0.5)
    g = {"qtype": "global", "error": None}
    assert succeeded({**g, "route": "vector", "judge_winner": "tie"}, 0.5)
    assert not succeeded({**g, "route": "vector", "judge_winner": "graph"}, 0.5)


def test_learned_router_training_and_threshold():
    rng = np.random.default_rng(0)
    n = 300
    y = np.arange(n) % 3 == 0  # graph is the minority class
    X = rng.normal(size=(n, 12)) + 1.5 * y[:, None] * np.eye(12)[0]
    tr, va = slice(0, 200), slice(200, 300)
    model, kind, report = T.fit_and_select(X[tr], y[tr].astype(int), X[va], y[va].astype(int))
    assert kind in report and report[kind]["val_auc"] > 0.75
    p = model.predict_proba(X[va])[:, 1]
    assert 0.2 < p.mean() < 0.5  # calibrated: mean probability near the 1/3 base rate

    rows = [{"f1_vector": 0.0 if g else 1.0, "f1_graph": 1.0, "tokens_vector": 1000, "tokens_graph": 6000}
            for g in y[va]]
    curve = T.threshold_curve(p, rows, [0.1, 0.3, 0.5, 0.7, 0.9])
    assert curve[0]["pct_graph"] >= curve[-1]["pct_graph"] and curve[0]["f1"] >= curve[-1]["f1"]
    thr = T.choose_threshold(curve, 1.0, tolerance=0.2)
    chosen = next(c for c in curve if c["threshold"] == thr)
    assert chosen["f1"] >= 0.8 and all(c["tokens_per_query"] >= chosen["tokens_per_query"]
                                       for c in curve if c["f1"] >= 0.8)
    assert T.choose_threshold(curve, 5.0, 0.05) == 0.5  # unreachable target falls back

    c = T.classification([1, 1, 0, 0, 0], [1, 0, 1, 0, 0])
    assert c["accuracy"] == 0.6 and c["precision_graph"] == 0.5 and c["recall_graph"] == 0.5
    assert c["confusion"]["true_graph"] == {"pred_vector": 1, "pred_graph": 1}
    with pytest.raises(SystemExit):
        T.fit_and_select(X[tr], np.zeros(200, int), X[va], y[va].astype(int))

    learned = Learned(model, thr, EntityCounter("regex"))
    learned.model = type("M", (), {"predict_proba": lambda self, x: np.array([[0.2, 0.8]])})()
    assert learned.route("q", np.zeros(4)) == "graph" and learned.needs_embedding


# ---- load generator (P5.8 - P5.12)
def q(qid):
    return Query(qid, "question?", ["x"], "single", "test")


def test_closed_loop_excludes_warmup_and_counts_errors():
    calls = []

    async def send(query):
        calls.append(query.qid)
        await asyncio.sleep(0.002)
        if query.qid == "bad":
            raise RuntimeError("boom")
        return {"error": None, "route": "vector"}

    level, samples = asyncio.run(closed_loop(send, [q("a"), q("bad"), q("c")], clients=4, warmup_s=0.1, duration_s=0.3))
    assert 0 < level["n"] < len(calls)  # warm-up requests were sent but not measured
    assert level["n_err"] > 0 and 0.2 < level["error_rate"] < 0.5
    assert level["qps"] > 0 and level["p50"] <= level["p95"] <= level["p99"]
    assert all(s["start_s"] >= 0 for s in samples)


def test_open_loop_measures_from_scheduled_arrival():
    async def slow(query):  # server handles one request at a time, 20 ms each; arrivals every 5 ms
        async with lock:
            await asyncio.sleep(0.02)
        return {"error": None, "route": "graph"}

    async def go():
        global lock
        lock = asyncio.Lock()
        return await open_loop(slow, [q("a")], rate_qps=200, warmup_s=0.0, duration_s=0.2)

    level, samples = asyncio.run(go())
    assert level["n"] == 40 and level["p99"] > 0.3  # queueing delay is visible, unlike in a closed loop
    assert level["pct_graph"] == 100


def test_max_sustainable():
    slo = {"p99_s": 2.0, "max_error_rate": 0.01}
    levels = [{"clients": 1, "qps": 2, "p99": 0.5, "error_rate": 0.0, "n": 9},
              {"clients": 8, "qps": 9, "p99": 1.5, "error_rate": 0.0, "n": 9},
              {"clients": 32, "qps": 12, "p99": 1.8, "error_rate": 0.05, "n": 9},
              {"clients": 64, "qps": 13, "p99": 6.0, "error_rate": 0.0, "n": 9}]
    assert max_sustainable(levels, slo)["clients"] == 8
    assert max_sustainable(levels, {"p99_s": 0.1, "max_error_rate": 0.01}) is None


# ---- corpus slices (P1.6, P1.7)
def test_slice_checks():
    from ragrouter.data.prepare import check_slices
    from ragrouter.types import Doc

    docs = [Doc(f"d{i}", "t", "x") for i in range(6)]
    good = [Query("q", "?", ["a"], "single", "nq", gold_doc_ids=["d0", "d1"])]
    check_slices({10: docs[:3], 30: docs[:5], 100: docs}, good + [Query("g", "?", [], "global", "global")])
    with pytest.raises(SystemExit, match="strict subset"):
        check_slices({10: docs[:3], 30: docs[1:5]}, good)
    with pytest.raises(SystemExit, match="strict subset"):
        check_slices({10: docs[:3], 30: docs[:3]}, good)
    with pytest.raises(SystemExit, match="not in the 10 MB slice"):
        check_slices({10: docs[:3], 30: docs}, [Query("q", "?", ["a"], "multi", "hotpotqa", gold_doc_ids=["d0", "d4"])])
    with pytest.raises(SystemExit, match="no gold documents"):
        check_slices({10: docs[:3], 30: docs}, [Query("q", "?", ["a"], "single", "nq")])


# ---- P1.1: dataset revisions
def test_dataset_revisions_pinned_or_resolved(tmp_path):
    from ragrouter.data.prepare import REPOS, resolve_revisions

    cfg = load_config("configs/base.yaml")
    assert set(cfg["data"]["revisions"]) == set(REPOS)
    cfg["data"]["revisions"] = {**cfg["data"]["revisions"], "nq": "abc123"}
    asked = []
    rev = resolve_revisions(cfg, latest=lambda repo: asked.append(repo) or f"sha-of-{repo}")
    assert rev["nq"] == "abc123" and REPOS["nq"] not in asked
    assert rev["hotpotqa"] == f"sha-of-{REPOS['hotpotqa']}" and len(asked) == len(REPOS) - 1
