from __future__ import annotations

import hashlib
import json
import shutil
import time
from pathlib import Path

from ..config import environment, finished_runs, latest_run, load_summary
from ..cost import calibrated, log_cost
from ..data.io import read_jsonl, write_jsonl
from ..load.collectors import GPUSampler, dump_vllm_metrics
from ..load.generator import closed_loop, in_process, open_loop, over_http
from ..logschema import QueryLog

_warned = False


def _gpu_name(env: dict) -> str:
    return ((env.get("gpus") or [""])[0].split(",")[0]).strip()


def calibrate(cfg: dict) -> str | None:
    """Fill empty cost rates from the newest `bench-llm` run for the same model on the same GPU
    (P0.8, P4.2). Rates measured on other hardware are never used: v1's RTX 3070 benchmark does not
    apply to its experiments on nebula21. Returns the run used, or None."""
    if calibrated(cfg["cost"]):
        return None
    gpu = _gpu_name(environment())
    if not gpu:
        return None
    for run in reversed(finished_runs(cfg, "bench-llm")):
        try:
            model = json.loads((run / "config.json").read_text())["llm"]["model"]
            run_gpu = _gpu_name(json.loads((run / "env.json").read_text()))
            rates = load_summary(run)["cost"]
        except (OSError, KeyError, ValueError):
            continue
        if model == cfg["llm"]["model"] and run_gpu == gpu:
            cfg["cost"].update(rates)
            print(f"cost rates from {run.name} ({gpu}): {rates}", flush=True)
            return run.name
    return None


def warn_if_uncalibrated(cfg: dict) -> None:
    global _warned
    calibrate(cfg)
    if not calibrated(cfg["cost"]) and not _warned:
        _warned = True
        print("note: cost.usd_per_1k_*_tokens are not set, so dollar costs are reported as null and only "
              "tokens are compared. Run `ragrouter bench-llm` on this GPU first (phase `bench`).")


def enrich(log: QueryLog, q, cfg: dict) -> dict:
    """A log record as a flat row: the record, the question's metadata, token totals and cost."""
    return {**log.to_dict(), "question": q.question, "source": q.source, "split": q.split,
            "prompt_tokens": log.prompt_tokens, "completion_tokens": log.completion_tokens,
            "tokens": log.tokens, "extra_llm_tokens": log.extra_llm_tokens,
            "cost_usd": log_cost(log, cfg["cost"])}


def load_e3_answers(cfg: dict, slice_: str) -> tuple[dict[str, dict[str, dict]], Path]:
    """{qid: {"vector": row, "graph": row}} from the latest finished E3 run on this slice."""
    # Labels and E4's "global not worse" need a finished, judged E3 run. While E3 is still answering
    # or waits for the judge, exit 75, so a job list keeps this phase and runs it again later.
    from ..pipelines.graph.pipeline import BuildPaused
    from .e3 import unfinished_e3

    run = latest_run(cfg, "e3", required=False, slice=slice_)
    if run is None and unfinished_e3(cfg, slice_):
        raise BuildPaused(f"E3 on {slice_} is still answering; this phase runs after E3 and its judge")
    run = run or latest_run(cfg, "e3", slice=slice_)  # none at all: the usual "run that step first"
    if load_summary(run).get("judge") == "pending":
        raise BuildPaused(f"E3 run {run.name} is not judged yet: run the `judge` phase (ragrouter e3-judge) first")
    by_qid: dict[str, dict[str, dict]] = {}
    for r in read_jsonl(run / "answers.jsonl"):
        by_qid.setdefault(r["qid"], {})[r["route"]] = r
    return {qid: by for qid, by in by_qid.items() if len(by) == 2}, run


class LoadCheckpoint:
    """A resumable series of load runs (E2, E4 online) for 2-hour gpu-submit jobs (v2).

    Each finished run's result is appended to results/partial_<name>_<slice>_<key>/runs.jsonl, and
    a rerun with the same settings continues in the same run folder, skipping finished runs. With
    RAGROUTER_DEADLINE set, `check_time` pauses (exit 75) before a run that would not finish in time.
    The checkpoint is removed once the experiment has written its summary."""

    def __init__(self, cfg: dict, name: str, slice_: str, settings: dict, start, run_budget_s: float):
        from ..pipelines.graph.pipeline import deadline

        key = hashlib.sha1(json.dumps(settings, sort_keys=True, default=str).encode()).hexdigest()[:10]
        self.dir = Path(cfg["paths"]["results_dir"]) / f"partial_{name}_{slice_}_{key}"
        self.dir.mkdir(parents=True, exist_ok=True)
        self.file, self.done = self.dir / "runs.jsonl", {}
        if self.file.exists():
            for line in self.file.read_text().splitlines():
                if line.strip():
                    rec = json.loads(line)
                    self.done[rec["tag"]] = rec["result"]
        rf = self.dir / "run_dir.txt"
        if rf.exists() and Path(rf.read_text().strip()).is_dir():
            self.run_dir = Path(rf.read_text().strip())
            print(f"[{name}] resuming run {self.run_dir.name}: {len(self.done)} load runs done", flush=True)
        else:
            self.run_dir = start(cfg, name, slice=slice_)
            rf.write_text(str(self.run_dir))
        self.name, self.budget, self.stop_at, self.longest = name, run_budget_s, deadline(), 0.0

    def check_time(self) -> None:
        from ..pipelines.graph.pipeline import BuildPaused

        need = 1.3 * max(self.longest, self.budget)
        if self.stop_at is not None and time.time() + need > self.stop_at:
            raise BuildPaused(f"[{self.name}] pausing: {len(self.done)} load runs saved")

    def save(self, tag: str, result: dict, seconds: float) -> None:
        self.done[tag] = result
        self.longest = max(self.longest, seconds)
        with self.file.open("a") as f:
            f.write(json.dumps({"tag": tag, "result": result}, default=str) + "\n")

    def finish(self) -> None:
        shutil.rmtree(self.dir, ignore_errors=True)


async def load_test(cfg: dict, service, policy: str, queries, run_dir: Path, tag: str, *, clients: int | None = None,
                    rate_qps: float | None = None, warmup_s: float, duration_s: float) -> dict:
    """One load run against the in-process service, or the HTTP API when service.url is set.
    Writes the per-request samples and the GPU time series for the run."""
    url, aclose = cfg["service"].get("url"), None
    if url:
        send, aclose = over_http(url, policy)
    else:
        send = in_process(service, policy)
    with GPUSampler() as gpu:
        if rate_qps is not None:
            level, samples = await open_loop(send, queries, rate_qps, warmup_s, duration_s)
        else:
            level, samples = await closed_loop(send, queries, clients, warmup_s, duration_s)
    if aclose:
        await aclose()
    level.update(gpu.summary())
    gpu.write(run_dir / f"gpu_{tag}.csv")
    write_jsonl(run_dir / f"requests_{tag}.jsonl", samples)
    if not cfg.get("mock"):
        dump_vllm_metrics(cfg["llm"]["base_url"], run_dir / f"vllm_metrics_{tag}.txt")
    return level
