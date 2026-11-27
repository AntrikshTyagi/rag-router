"""Total GPU time used (P8.9), added up from the results folders.

  indexing  graph builds and updates: GPU-seconds, during which the GPU is dedicated (measured)
  load      wall-clock time of load-test windows, during which the GPU is reserved (measured)

Not captured: quality runs outside load tests (E3), judge calls, global-question
generation, RAGAS, and runs that were killed before writing their summary. Treat the
total as a lower bound.
"""
from __future__ import annotations

from pathlib import Path

from ..data.io import read_jsonl


def gpu_hours(cfg: dict) -> dict:
    root, rows = Path(cfg["paths"]["results_dir"]), []
    for run in sorted(d for d in root.iterdir() if (d / "summary.json").exists()):
        indexing = load = 0.0
        for name in ("builds.jsonl", "updates.jsonl"):
            if (run / name).exists():
                indexing += sum(r["gpu_s"] for r in read_jsonl(run / name))
        for f in run.glob("requests_*.jsonl"):
            reqs = read_jsonl(f)
            if reqs:
                load += max(r["start_s"] + r["latency_s"] for r in reqs)
        if indexing or load:
            rows.append({"run": run.name, "indexing_h": indexing / 3600, "load_window_h": load / 3600})
    total = {k: sum(r[k] for r in rows) for k in ("indexing_h", "load_window_h")}
    total["gpu_hours_lower_bound"] = total["indexing_h"] + total["load_window_h"]
    return {"runs": rows, "total": total}
