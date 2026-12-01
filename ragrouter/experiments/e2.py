"""E2: serving scalability (owner D). Reduced scope: always-vector, always-graph and the
learned router at 1, 8 and 32 clients on the reference slice; 64 and 128 are stretch.

Each point: restart the service, warm up (excluded), measure for a fixed window; repeated
`repeats` times. Records p50/p95/p99, throughput, error rate and GPU utilisation.

Closed loop reports the highest client count that keeps p99 under the limit. The stretch
open-loop mode (`--open-loop`) steps a fixed arrival rate to find maximum sustainable QPS.

With service.url set, load goes to the FastAPI app over HTTP; restart it yourself between runs.
"""
from __future__ import annotations

import time

from ..config import finish_run, reference_slice, start_run
from ..data.io import load_workload
from ..eval.metrics import agg
from ..load.generator import max_sustainable
from ..logschema import FILE_NAME
from ..serving.service import build_service
from .common import LoadCheckpoint, load_test

METRICS = ("qps", "p50", "p95", "p99", "error_rate", "gpu_util_mean", "pct_graph")


async def run(cfg: dict, slice_mb=None, policies=None, clients=None, open_loop: bool = False) -> dict:
    e = cfg["experiments"]["e2"]
    slice_ = reference_slice(cfg, slice_mb)
    names = policies or e["policies"]
    queries = load_workload(cfg, e["workload"])
    points = e["open_loop_rates"] if open_loop else (clients or e["clients"])
    key = "rate_qps" if open_loop else "clients"
    # Resumable (v2): 27 load runs of about 5 minutes do not fit in one 2-hour job.
    ck = LoadCheckpoint(cfg, "e2", slice_, {"policies": names, key: points, "repeats": cfg["repeats"],
                                            "workload": e["workload"], "warmup_s": e["warmup_s"],
                                            "duration_s": e["duration_s"]},
                        start_run, run_budget_s=e["warmup_s"] + e["duration_s"] + 120)
    run_dir = ck.run_dir
    plan = [(name, point, rep) for name in names for point in points for rep in range(cfg["repeats"])]
    svc = None
    try:
        for name, point, rep in plan:
            tag = f"{name}_{key}{point}_r{rep}"
            if tag in ck.done:
                continue
            ck.check_time()
            if svc is None:
                svc = await build_service(cfg, slice_, names, run_dir.name, run_dir / FILE_NAME)
            t0 = time.time()
            await svc.restart()
            level = await load_test(cfg, svc, name, queries, run_dir, tag,
                                    warmup_s=e["warmup_s"], duration_s=e["duration_s"], **{key: point})
            ck.save(tag, level, time.time() - t0)
            print(f"[E2] {slice_} {name} {key}={point:<4} rep={rep}: {level['qps']:7.2f} qps  "
                  f"p50={level['p50']:.3f}s p99={level['p99']:.3f}s  errors={level['error_rate']:.1%}", flush=True)
    finally:
        if svc is not None:
            await svc.close()
    runs = [{**ck.done[f"{name}_{key}{point}_r{rep}"], "policy": name, "repeat": rep, key: point}
            for name, point, rep in plan]

    levels = []
    for name, point in dict.fromkeys((r["policy"], r[key]) for r in runs):
        rs = [r for r in runs if (r["policy"], r[key]) == (name, point)]
        levels.append({"policy": name, key: point, "n": sum(r["n"] for r in rs), **agg(rs, METRICS)})
    flat = lambda l: {**l, "qps": l["qps_mean"], "p99": l["p99_mean"], "error_rate": l["error_rate_mean"]}  # noqa: E731
    result = {"slice": slice_, "workload": e["workload"], "mode": "open" if open_loop else "closed", "slo": cfg["slo"],
              "levels": levels,
              "max_sustainable": {n: max_sustainable([flat(l) for l in levels if l["policy"] == n], cfg["slo"])
                                  for n in names}}
    finish_run(run_dir, result)
    ck.finish()
    return result
