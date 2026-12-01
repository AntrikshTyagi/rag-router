"""E2 and E4's online part run as checkpointed load runs: they pause before the job's deadline and
resume in the same run folder without repeating a finished run (v2, 2-hour jobs)."""
import asyncio
import json
from types import SimpleNamespace

import pytest

from ragrouter.experiments import common, e2
from ragrouter.pipelines.graph.pipeline import PAUSED_EXIT, BuildPaused


def setup(monkeypatch, tmp_path):
    done, clock = [], [1000.0]

    class Svc:
        policies = {}

        async def restart(self):
            pass

        async def close(self):
            pass

    async def build_service(*a, **k):
        return Svc()

    async def load_test(cfg, svc, name, queries, run_dir, tag, **kw):
        done.append(tag)
        clock[0] += 300  # each run "takes" 5 minutes
        return {"qps": 1.0, "p50": 0.1, "p95": 0.2, "p99": 0.3, "error_rate": 0.0, "gpu_util_mean": 50.0,
                "pct_graph": 0.0, "n": 10}

    def start_run(cfg, name, **meta):
        d = tmp_path / f"{name}_run{len(list(tmp_path.glob(name + '_run*')))}"
        d.mkdir()
        return d

    monkeypatch.setattr(common.time, "time", lambda: clock[0])
    monkeypatch.setattr(e2.time, "time", lambda: clock[0])
    monkeypatch.setattr(e2, "build_service", build_service)
    monkeypatch.setattr(e2, "load_test", load_test)
    monkeypatch.setattr(e2, "start_run", start_run)
    monkeypatch.setattr(e2, "load_workload", lambda cfg, w: [])
    monkeypatch.setattr(e2, "reference_slice", lambda cfg, mb: "10MB")
    finished = {}
    monkeypatch.setattr(e2, "finish_run", lambda d, r: finished.update(dir=d, result=r))
    cfg = {"experiments": {"e2": {"policies": ["always_vector", "learned"], "workload": "80_15_5", "clients": [1, 8],
                                  "warmup_s": 60, "duration_s": 180, "open_loop_rates": [1]}},
           "repeats": 3, "slo": {"p99_s": 10.0, "max_error_rate": 0.01}, "paths": {"results_dir": str(tmp_path)}}
    return cfg, done, clock, finished


def test_e2_pauses_and_resumes(monkeypatch, tmp_path):
    cfg, done, clock, finished = setup(monkeypatch, tmp_path)
    monkeypatch.setenv("RAGROUTER_DEADLINE", str(clock[0] + 1300))  # room for 3 runs (each needs 1.3 x 6 min)
    with pytest.raises(BuildPaused) as exc:
        asyncio.run(e2.run(cfg))
    assert exc.value.code == PAUSED_EXIT and len(done) == 3 and not finished
    monkeypatch.delenv("RAGROUTER_DEADLINE")
    done.clear()
    result = asyncio.run(e2.run(cfg))
    assert len(done) == 2 * 2 * 3 - 3  # nothing measured twice
    assert finished["dir"] == tmp_path / "e2_run0"  # same run folder
    assert {l["policy"] for l in result["levels"]} == {"always_vector", "learned"} and len(result["levels"]) == 4
    assert not list(tmp_path.glob("partial_e2_*"))


def test_checkpoint_key_depends_on_settings(tmp_path):
    cfg = {"paths": {"results_dir": str(tmp_path)}}
    start = lambda cfg, name, **m: (tmp_path / "r").mkdir(exist_ok=True) or tmp_path / "r"  # noqa: E731
    a = common.LoadCheckpoint(cfg, "e4", "10MB", {"clients": 8}, start, 300)
    b = common.LoadCheckpoint(cfg, "e4", "10MB", {"clients": 16}, start, 300)
    assert a.dir != b.dir
    a.save("t", {"qps": 1.0}, 10.0)
    assert common.LoadCheckpoint(cfg, "e4", "10MB", {"clients": 8}, start, 300).done == {"t": {"qps": 1.0}}


def test_e4_online_pauses_and_resumes(monkeypatch, tmp_path):
    from ragrouter.experiments import e4

    cfg, done, clock, _ = setup(monkeypatch, tmp_path)
    load_test = e2.load_test
    svc_built = []

    async def build_service(*a, **k):
        svc_built.append(1)
        return SimpleNamespace(policies={}, restart=_noop, close=_noop)

    fake = {"pct_graph": 50.0, "routing": {"accuracy": 0.5}, "f1_single": {"mean": 0.5}, "f1_multi": {"mean": 0.4},
            "global_not_worse": 0.9, "tokens_per_query": 100.0, "cost_usd_per_query": None, "router_us": 5.0}
    finished = {}
    monkeypatch.setattr(e4, "time", common.time)
    monkeypatch.setattr(e4, "load_e3_answers", lambda cfg, s: ({"q1": {}}, SimpleNamespace(name="e3_x")))
    monkeypatch.setattr(e4, "label_table", lambda answers, t: [])
    monkeypatch.setattr(e4, "build_policies", lambda cfg, names, labels: {n: SimpleNamespace(model=None, counter=None) for n in names})
    monkeypatch.setattr(e4, "build_embedder", lambda cfg: SimpleNamespace(encode=lambda xs, is_query: []))
    monkeypatch.setattr(e4, "load_workload", lambda cfg, w: [SimpleNamespace(qid="q1", question="Q?")])
    monkeypatch.setattr(e4, "replay", lambda policy, *a: (dict(fake), []))
    monkeypatch.setattr(e4, "Learned", lambda *a: None)
    monkeypatch.setattr(e4, "Random", lambda *a: "random-policy")
    monkeypatch.setattr(e4, "build_service", build_service)
    monkeypatch.setattr(e4, "load_test", load_test)
    monkeypatch.setattr(e4, "start_run", e2.start_run)
    monkeypatch.setattr(e4, "reference_slice", lambda cfg, mb: "10MB")
    monkeypatch.setattr(e4, "warn_if_uncalibrated", lambda cfg: None)
    monkeypatch.setattr(e4, "write_jsonl", lambda p, rows: None)
    monkeypatch.setattr(e4, "finish_run", lambda d, r: finished.update(dir=d, result=r))
    cfg["experiments"]["e4"] = {"policies": ["always_vector", "always_graph", "learned", "oracle", "random"],
                                "threshold_sweep": [0.5], "online": True, "clients": 8, "warmup_s": 60,
                                "duration_s": 180, "bootstrap": 10}
    cfg["data"] = {"workloads": {"80_15_5": [80, 15, 5], "50_30_20": [50, 30, 20]}}
    cfg["repeats"] = 2
    cfg["router"] = {"f1_threshold": 0.5}
    monkeypatch.setenv("RAGROUTER_DEADLINE", str(clock[0] + 1300))
    with pytest.raises(BuildPaused):
        asyncio.run(e4.run(cfg))
    assert len(done) == 3 and not finished
    monkeypatch.delenv("RAGROUTER_DEADLINE")
    done.clear()
    result = asyncio.run(e4.run(cfg))
    # 2 workloads x 4 deployable policies (oracle is replay-only) x 2 repeats, none measured twice
    assert len(done) == 2 * 4 * 2 - 3 and len(set(done)) == len(done)
    assert finished["dir"] == tmp_path / "e4_run0"
    assert set(result["workloads"]["50_30_20"]["online"]) == {"always_vector", "always_graph", "learned", "random"}
    assert not list(tmp_path.glob("partial_e4_*"))


async def _noop():
    pass
