"""The whole study offline (configs/mock.yaml): checks the plumbing between every step."""
import json
import os
import subprocess
import sys
from pathlib import Path

from ragrouter.analysis.usage import gpu_hours
from ragrouter.cli import main
from ragrouter.config import load_config
from ragrouter.data.io import read_jsonl
from ragrouter.logschema import read_logs

ROOT = Path(__file__).parent.parent
MOCK = str(ROOT / "configs/mock.yaml")


def test_fixtures_and_walking_skeleton(tmp_path):
    """python -m tests.make_fixtures, then the skeleton: an answer, an F1 and a valid log line per route."""
    os.chdir(tmp_path)
    from tests.make_fixtures import main as make_fixtures

    cfg_file = tmp_path / "toy_mock.yaml"
    cfg_file.write_text(f"extends: {ROOT / 'configs/toy.yaml'}\nmock: true\n")
    make_fixtures(["--config", str(cfg_file)])
    art = tmp_path / "artifacts_toy"
    for sub in ("normalized/queries.jsonl", "corpus/1MB/docs.jsonl", "corpus/1MB/manifest.json",
                "corpus/updates/update_1pct.jsonl", "corpus/updates/update_questions.jsonl", "corpus/DATA_CARD.md"):
        assert (art / sub).exists(), sub
    docs = {d["doc_id"]: d for d in read_jsonl(art / "corpus/1MB/docs.jsonl")}
    for q in read_jsonl(art / "normalized/queries.jsonl"):
        if q["qtype"] == "single":  # the answer really is in the gold document
            assert q["answers"][0].lower() in docs[q["gold_doc_ids"][0]]["text"].lower()

    main(["--config", str(cfg_file), "skeleton"])
    run = next((tmp_path / "results_toy").glob("skeleton_*"))
    logs = read_logs(run / "queries.jsonl")
    assert [l.route for l in logs] == ["vector", "graph"] and all(l.error is None and l.answer for l in logs)
    assert set(json.loads((run / "summary.json").read_text())["f1"]) == {"always_vector", "always_graph"}
    assert (run / "config.json").exists()


def test_full_workflow_in_mock_mode(tmp_path):
    os.chdir(tmp_path)

    def run(*args):
        main(["--config", MOCK, *args])

    def summary(name):
        runs = sorted((d for d in (tmp_path / "results_mock").glob(f"{name}_*") if (d / "summary.json").exists()),
                      key=lambda d: (d / "summary.json").stat().st_mtime_ns)
        return json.loads((runs[-1] / "summary.json").read_text()), runs[-1]

    art = tmp_path / "artifacts_mock"
    run("prepare")
    run("build-corpus")
    run("verify")
    qs = read_jsonl(art / "normalized/queries.jsonl")
    assert len({q["qid"] for q in qs}) == len(qs)  # no question appears twice
    share = {s: sum(q["split"] == s for q in qs) / len(qs) for s in ("train", "val", "test")}
    assert abs(share["train"] - 0.6) < 0.01 and abs(share["val"] - 0.2) < 0.01
    assert not (tmp_path / "data_mock").exists() and not (tmp_path / "indexes_mock").exists()  # one artifacts/ root

    run("e1")
    e1, e1_dir = summary("e1")
    graph = {s["slice"]: s for s in e1["by_slice"] if s["pipeline"] == "graph"}
    vector = {s["slice"]: s for s in e1["by_slice"] if s["pipeline"] == "vector"}
    assert graph["10MB"]["n_builds"] == 3 and graph["10MB"]["mode"] == "from_empty"
    assert graph["100MB"]["mode"] == "incremental"  # cumulative cost of growing 10 -> 30 -> 100
    assert graph["10MB"]["tokens_mean"] < graph["30MB"]["tokens_mean"] < graph["100MB"]["tokens_mean"]
    assert abs(e1["growth_exponent"]["graph"]["tokens"] - 1.0) < 0.1 and graph["100MB"]["entities"] > 0
    # indexing cost is GPU-seconds x hourly price: the vector build uses no GPU
    assert vector["100MB"]["cost_usd_mean"] == 0 and vector["100MB"]["wall_s_mean"] > 0
    assert graph["100MB"]["cost_usd_mean"] > 0 and graph["100MB"]["gpu_s_mean"] == graph["100MB"]["wall_s_mean"]
    builds = read_jsonl(e1_dir / "builds.jsonl")
    assert set(builds[-1]["stages"]) == {"extraction", "merge", "query_keywords"}
    name, stamp, commit = e1_dir.name.split("_")
    assert name == "e1" and commit and "cpu_cores" in json.loads((e1_dir / "env.json").read_text())
    assert json.loads((e1_dir / "config.json").read_text())["run"]["name"] == "e1"
    assert (art / "indexes/graph/100MB").is_dir() and (art / "indexes/vector/100MB").is_dir()
    run("scale-gate")

    run("e3")
    e3, e3_dir = summary("e3")
    f1 = {(t["route"], t["qtype"]): t["f1"]["mean"] for t in e3["table"] if t["source"] == "all" and "f1" in t}
    assert f1[("graph", "multi")] > f1[("vector", "multi")]  # the mock is built to show H2
    assert e3["split"] == "test" and e3["global_graph_win_rate"] > 0.5
    logs = read_logs(e3_dir / "queries.jsonl")  # validates every record against the schema
    assert len(logs) == 2 * len(qs)
    g = next(l for l in logs if l.route == "graph")
    assert [c.stage for c in g.llm_calls] == ["keyword_extraction", "generation"] and g.extra_llm_tokens > 0
    v = next(l for l in logs if l.route == "vector")
    assert [c.stage for c in v.llm_calls] == ["generation"] and v.retrieved_ids
    check = subprocess.run([sys.executable, "-m", "ragrouter.logschema", str(e3_dir / "queries.jsonl")],
                           capture_output=True, text=True, cwd=ROOT)
    assert check.returncode == 0 and f"{len(logs)} records valid" in check.stdout
    row = next(r for r in read_jsonl(e3_dir / "answers.jsonl") if r["route"] == "vector")
    assert row["gold_recall"] in (0.0, 1.0) and row["cost_usd"] > 0 and "gpu_s" not in row
    run("e3", "--rescore")
    assert json.loads((summary("e3")[1] / "config.json").read_text())["run"]["rescored_from"] == e3_dir.name
    run("judge-export")

    run("train-router")
    router, router_dir = summary("router")
    assert router["label_distribution"]["all"]["neither"] > 0 and (router_dir / "neither.jsonl").exists()
    assert router["learned"]["test"]["accuracy"] > 0.5 and len(router["learned"]["val_threshold_curve"]) == 19
    assert set(router["leave_one_dataset_out"]) == {"fixture_multi", "fixture_single", "global"}
    assert json.loads((art / "models/heuristic.json").read_text()) == router["heuristic"]["params"]
    assert (art / "models/router.joblib").exists()

    run("integration-test")
    it, _ = summary("integration")
    assert it["failures"] == [] and set(it["policies"]) == {"always_vector", "always_graph", "heuristic", "learned", "random"}

    run("e4")
    e4, _ = summary("e4")
    for name in ("80_15_5", "50_30_20"):
        w = e4["workloads"][name]
        off = w["offline"]
        assert set(off) == {"always_vector", "always_graph", "heuristic", "learned", "oracle", "random"}
        assert off["always_vector"]["pct_graph"] == 0 and off["always_graph"]["pct_graph"] == 100
        assert off["oracle"]["routing"]["accuracy"] == 1.0 and off["always_graph"]["global_not_worse"] == 1.0
        assert abs(off["random"]["pct_graph"] - off["learned"]["pct_graph"]) < 12  # same share, different queries
        assert off["always_vector"]["tokens_per_query"] < off["learned"]["tokens_per_query"] \
            < off["always_graph"]["tokens_per_query"]
        assert off["always_vector"]["cost_usd_per_query"] < off["always_graph"]["cost_usd_per_query"]
        assert off["oracle"]["f1"]["mean"] >= off["learned"]["f1"]["mean"]
        assert off["learned"]["f1"]["ci_low"] <= off["learned"]["f1"]["mean"] <= off["learned"]["f1"]["ci_high"]
        sweep = w["threshold_sweep"]
        assert len(sweep) == 11 and sweep[0]["pct_graph"] >= sweep[-1]["pct_graph"]
        assert "oracle" not in w["online"] and w["online"]["learned"]["p99_mean"] > 0
        assert w["online"]["always_vector"]["p99_mean"] < w["online"]["always_graph"]["p99_mean"]
        assert w["success_criteria"]["3_lower_cost_per_query"] is True
    workload = read_jsonl(art / "workloads/80_15_5.jsonl")
    assert len(workload) == 200 and {q["split"] for q in workload} == {"test"}
    assert sum(q["qtype"] == "single" for q in workload) == 160
    run("verify")  # now also checks the workloads

    main(["--config", MOCK, "e4", "--offline"])  # replay only: no load test, no GPU needed
    assert summary("e4")[0]["workloads"]["80_15_5"]["online"] is None

    run("e2")
    e2, e2_dir = summary("e2")
    assert len(e2["levels"]) == 6 and all(l["error_rate_mean"] == 0 for l in e2["levels"])
    assert set(e2["max_sustainable"]) == {"always_vector", "always_graph", "learned"}
    assert len(read_logs(e2_dir / "queries.jsonl")) > 0
    run("e2", "--open-loop", "--policies", "always_vector")
    assert summary("e2")[0]["mode"] == "open"

    run("e5")
    e5, _ = summary("e5")
    inc = [t for t in e5["table"] if t["pipeline"] == "graph" and t["mode"] == "incremental"]
    full = [t for t in e5["table"] if t["pipeline"] == "graph" and t["mode"] == "full_rebuild"]
    assert [t["fraction"] for t in inc] == [0.01, 0.05, 0.1]
    assert inc[0]["tokens_mean"] < inc[1]["tokens_mean"] < inc[2]["tokens_mean"] < full[0]["tokens_mean"]
    assert inc[0]["update_q_contains_mean"] > 0.5  # new documents are answerable after the update
    assert e5["incremental_stops_being_cheaper_at"]["graph"] is None
    # E5 must not have touched the main indexes
    state = json.loads((art / "indexes/graph/10MB/mock_state.json").read_text())
    assert not any(i.startswith("upd") for i in state["doc_ids"])

    used = gpu_hours(load_config(MOCK))["total"]
    assert used["indexing_h"] > 0 and used["load_window_h"] > 0
    run("gpu-hours")
    run("plots")
    assert len(list((tmp_path / "results_mock/plots").glob("*.png"))) == 5
