"""ragrouter [--config FILE] [--set key=value ...] <command>

Without --config, a command uses configs/<command>.yaml when it exists (e1 .. e5) and
configs/base.yaml otherwise. configs/toy.yaml is the walking skeleton; configs/mock.yaml
runs everything offline with simulated pipelines (numbers are meaningless).

Data (Phase 1)
  prepare               download the samples to artifacts/raw/ and normalise them
  build-corpus          nested slices, manifests, update sets, data card
  verify                re-check the artefacts on disk
  gen-global            generate candidate global questions (then review them by hand)
  gen-global-topics     round 2: global question candidates per news category (then review)
  freeze-global         add the reviewed global questions to the question set
  gen-update-questions  questions answerable only from the E5 update documents

Setup checks
  preflight             check vLLM, Qdrant, the LightRAG API, the embedder and spaCy before a real run
  skeleton              walking skeleton: one question, answer, F1 and log line on each route
  bench-llm             vLLM throughput at 1/8/32/64 parallel requests, and the cost model's token rates
  smoke                 a few questions through both routes, to eyeball answers and scores
  integration-test      50 mixed questions through every policy; fails unless every record is complete

Experiments
  e1                    indexing scalability; builds the indexes everything else uses
  scale-gate            project larger graph builds from the latest e1 and apply the GPU-budget rule
  e3                    quality and cost by query type, both routes, every question
  e3-judge              judge the global questions of E3 runs marked pending (judge model served)
  ragas                 RAGAS faithfulness on a sample of e3's answers (optional dependency)
  judge-export          blinded sheet of global-question pairs for hand labelling
  judge-agreement FILE  agreement between the filled sheet and the judge
  train-router          labels from e3; tune the heuristic, train and calibrate the learned router
  e4                    routing policies under both workloads: offline replay and online load
  e2                    serving scalability
  e5                    incremental update against full rebuild
  plots                 regenerate every figure from the results folders
  gpu-hours             GPU time used so far, added up from the results folders

Check a query log with:  python -m ragrouter.logschema results/<run>/queries.jsonl
"""
from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path

from .config import finish_run, latest_run, load_config, load_summary, reference_slice, slice_name, start_run
from .logschema import FILE_NAME, read_logs


def _ints(s):
    return [int(x) for x in s.split(",")] if s else None


def _names(s):
    return s.split(",") if s else None


async def skeleton(cfg: dict) -> None:
    """P0.9: the thinnest version of the whole system. Builds both indexes on the smallest
    slice, asks one single-hop question on each route through the query service, and prints
    the answer, its F1 and the validated log line."""
    from . import metrics
    from .data.io import load_queries, load_slice
    from .pipelines import build_pipelines
    from .pipelines.embedder import build_embedder
    from .serving.llm import build_llm
    from .serving.service import build_service

    slice_ = slice_name(min(cfg["data"]["slices_mb"]))
    docs = load_slice(cfg, slice_)
    question = next(q for q in load_queries(cfg) if q.qtype == "single")
    llm, embedder = build_llm(cfg), build_embedder(cfg)
    run_dir = start_run(cfg, "skeleton", slice=slice_)
    for name, p in build_pipelines(cfg, slice_, llm, embedder).items():
        print(f"building the {name} index over {len(docs)} documents ...", flush=True)
        stats = await p.build(docs)
        await p.close()
        print(f"  done in {stats.wall_s:.1f} s, {stats.usage.total:,} LLM tokens")
    svc = await build_service(cfg, slice_, ["always_vector", "always_graph"], run_dir.name, run_dir / FILE_NAME,
                              llm=llm, embedder=embedder)
    scores = {}
    for policy in svc.policies:
        log = await svc.query(question.question, policy, question.qid, question.qtype)
        scores[policy] = None if log.error else metrics.f1(log.answer, question.answers)
        print(f"\n[{policy.removeprefix('always_')} route] question: {question.question}")
        print(f"  answer: {log.answer!r}   gold: {question.answers}")
        print(f"  F1: {scores[policy]}" + (f"   ERROR: {log.error}" if log.error else ""))
        print(f"  log:  {json.dumps(log.to_dict())}")
    await svc.close()
    logs = read_logs(run_dir / FILE_NAME)  # validates every line
    finish_run(run_dir, {"slice": slice_, "question": question.qid, "f1": scores, "log_records": len(logs)})
    if any(l.error for l in logs):
        raise SystemExit("walking skeleton FAILED: a route returned an error (see above)")
    print("\nwalking skeleton ok: an answer, a score and a valid log line on both routes")


async def smoke(cfg: dict, slice_mb, n: int) -> None:
    from .data.io import load_queries
    from .eval.metrics import score
    from .serving.service import build_service

    slice_ = reference_slice(cfg, slice_mb or min(cfg["data"]["slices_mb"]))
    qs = load_queries(cfg)
    picked = [q for t in ("single", "multi", "global") for q in [q for q in qs if q.qtype == t][:n]]
    svc = await build_service(cfg, slice_, ["always_vector", "always_graph"], "smoke")
    for q in picked:
        for policy in svc.policies:
            r = await svc.query(q.question, policy, q.qid, q.qtype)
            s = score(r.answer, q.answers) if q.answers else {}
            print(f"[{policy.removeprefix('always_')}/{q.qtype}] {q.question}\n    -> {r.answer!r}   gold: {q.answers[:2]}   "
                  f"{'F1=%.2f  ' % s['f1'] if s else ''}{r.total_s:.2f} s, {r.prompt_tokens} prompt tokens"
                  + (f"   ERROR: {r.error}" if r.error else ""))
    await svc.close()


async def integration_test(cfg: dict, slice_mb, n: int = 50) -> None:
    """P4.10: n mixed questions through each policy; every request must return an answer
    and a complete, valid log record."""
    from .data.io import load_queries, sample_mix
    from .router.policies import model_paths
    from .serving.service import build_service

    slice_ = reference_slice(cfg, slice_mb)
    names = ["always_vector", "always_graph", "heuristic"]
    if model_paths(cfg)[0].exists():
        names += ["learned", "random"]
    else:
        print("no trained router yet: testing the static and heuristic policies only")
    queries = sample_mix(load_queries(cfg, "test"), {"single": 0.5, "multi": 0.3, "global": 0.2}, n, cfg.get("seed", 0))
    run_dir = start_run(cfg, "integration", slice=slice_)
    svc = await build_service(cfg, slice_, names, run_dir.name, run_dir / FILE_NAME)
    summary, failures = {}, []
    for name in names:
        logs = await asyncio.gather(*(svc.query(q.question, name, q.qid, q.qtype) for q in queries))
        bad = [l for l in logs if l.error or not l.answer]
        failures += [f"{name}/{l.qid}: {l.error or 'empty answer'}" for l in bad]
        summary[name] = {"n": len(logs), "failed": len(bad),
                         "pct_graph": 100 * sum(l.route == "graph" for l in logs) / len(logs)}
        print(f"  {name:14s} {len(logs) - len(bad)}/{len(logs)} ok, {summary[name]['pct_graph']:.0f}% to graph")
    await svc.close()
    try:
        logged = read_logs(run_dir / FILE_NAME)
        if len(logged) != len(names) * len(queries):
            failures.append(f"expected {len(names) * len(queries)} log records, found {len(logged)}")
    except ValueError as e:
        failures.append(f"invalid log: {e}")
    finish_run(run_dir, {"slice": slice_, "policies": summary, "failures": failures})
    if failures:
        raise SystemExit("integration test FAILED:\n  " + "\n  ".join(failures[:20]))
    print("integration test passed")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="ragrouter", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", help="config file (default: configs/<command>.yaml if it exists, else configs/base.yaml)")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="override a config value")
    sub = ap.add_subparsers(dest="cmd", required=True)

    INT, FLAG = ("--slice", "--limit", "-n"), ("--resume", "--offline", "--open-loop", "--rescore")

    def cmd(name, *flags, positional=None):
        p = sub.add_parser(name)
        if positional:
            p.add_argument(positional)
        for f in flags:
            if f in INT:
                p.add_argument(f, type=int)
            elif f in FLAG:
                p.add_argument(f, action="store_true")
            else:
                p.add_argument(f)

    for name in ("prepare", "build-corpus", "verify", "gen-global", "gen-global-topics", "freeze-global",
                 "gen-update-questions",
                 "preflight", "skeleton", "bench-llm", "scale-gate", "plots", "gpu-hours"):
        cmd(name)
    cmd("smoke", "--slice", "-n")
    cmd("integration-test", "--slice", "-n")
    cmd("e1", "--slices", "--pipelines", "--resume", "--workers")
    cmd("e3", "--slice", "--splits", "--limit", "--rescore")
    cmd("e3-judge")
    cmd("ragas", "--slice", "-n")
    cmd("judge-export", "--slice", "-n")
    cmd("judge-agreement", positional="file")
    cmd("train-router", "--slice")
    cmd("e4", "--slice", "--offline")
    cmd("e2", "--slice", "--policies", "--clients", "--open-loop")
    cmd("e5", "--pipelines")

    a = ap.parse_args(argv)
    base_cmd = {"e3-judge": "e3"}.get(a.cmd, a.cmd)   # e3-judge finishes E3's runs: E3's settings
    config = a.config or (f"configs/{base_cmd}.yaml" if Path(f"configs/{base_cmd}.yaml").exists() else "configs/base.yaml")
    cfg = load_config(config, a.set)
    show = lambda obj: print(json.dumps(obj, indent=2, default=str))  # noqa: E731

    if a.cmd == "prepare":
        if cfg.get("mock"):  # the mock config has no real data: write large synthetic fixtures instead
            from .data.fixtures import make_fixtures

            show(make_fixtures(cfg, n_people=120, n_orgs=30, n_single=240, n_multi=240, n_global=100)["questions"])
        else:
            from .data.prepare import prepare

            show(prepare(cfg))
    elif a.cmd == "build-corpus":
        if cfg.get("mock"):
            print("mock config: the fixtures written by `prepare` already include the corpus")
        else:
            from .data.prepare import build_corpus

            show(build_corpus(cfg))
    elif a.cmd == "verify":
        from .data.prepare import verify

        show(verify(cfg))
    elif a.cmd in ("gen-global", "gen-global-topics", "freeze-global", "gen-update-questions"):
        from .data import questions
        from .serving.llm import build_llm

        if a.cmd == "gen-global":
            asyncio.run(questions.generate_global(cfg, build_llm(cfg)))
        elif a.cmd == "gen-global-topics":
            asyncio.run(questions.generate_global_topics(cfg, build_llm(cfg)))
        elif a.cmd == "freeze-global":
            print(f"added {questions.freeze_global(cfg)} global questions")
        else:
            print(f"wrote {asyncio.run(questions.generate_update_questions(cfg, build_llm(cfg)))} update questions")
    elif a.cmd == "preflight":
        from .preflight import run

        raise SystemExit(run(cfg))
    elif a.cmd == "skeleton":
        asyncio.run(skeleton(cfg))
    elif a.cmd == "bench-llm":
        from .serving.bench import bench
        from .serving.llm import build_llm

        run_dir = start_run(cfg, "bench-llm")
        result = asyncio.run(bench(build_llm(cfg), cfg["cost"]))
        finish_run(run_dir, result)
        print(f"\nToken rates at {result['calibration_parallel']} parallel requests and "
              f"${result['gpu_usd_per_hour']}/GPU-hour. Paste under `cost:` in configs/base.yaml:")
        for k, v in result["cost"].items():
            print(f"  {k}: {v:.6f}")
    elif a.cmd == "smoke":
        asyncio.run(smoke(cfg, a.slice, a.n or 2))
    elif a.cmd == "integration-test":
        asyncio.run(integration_test(cfg, a.slice, a.n or 50))
    elif a.cmd == "gpu-hours":
        from .analysis.usage import gpu_hours

        show(gpu_hours(cfg))
    elif a.cmd == "e1":
        from .experiments import e1

        asyncio.run(e1.run(cfg, _ints(a.slices), _names(a.pipelines), a.resume, _ints(a.workers)))
    elif a.cmd == "scale-gate":
        from .experiments.e1 import scale_gate

        show(scale_gate(cfg, load_summary(latest_run(cfg, "e1"))))
    elif a.cmd == "e3":
        from .experiments import e3

        if a.rescore:
            e3.rescore(cfg, a.slice)
        else:
            asyncio.run(e3.run(cfg, a.slice, _names(a.splits), a.limit))
    elif a.cmd == "e3-judge":
        from .experiments import e3

        asyncio.run(e3.judge_pending(cfg))
    elif a.cmd == "ragas":
        from .experiments import e3

        show(e3.ragas(cfg, a.slice, a.n or 100))
    elif a.cmd == "judge-export":
        from .data.io import read_jsonl
        from .eval.judge import export_for_labelling

        run = latest_run(cfg, "e3", slice=reference_slice(cfg, a.slice))
        out = Path(cfg["paths"]["results_dir"]) / f"judge_labelling_{run.name}.csv"
        n = export_for_labelling(read_jsonl(run / "judge_pairs.jsonl"), out, out.with_suffix(".key.json"),
                                 a.n or 40, cfg.get("seed", 0))
        print(f"wrote {n} pairs to {out}. Fill the `human` column with X, Y or tie, then run\n"
              f"  ragrouter judge-agreement {out}")
    elif a.cmd == "judge-agreement":
        from .eval.judge import agreement

        show(agreement(a.file, Path(a.file).with_suffix(".key.json")))
    elif a.cmd == "train-router":
        from .experiments import train_router

        train_router.run(cfg, a.slice)
    elif a.cmd == "e4":
        from .experiments import e4

        asyncio.run(e4.run(cfg, a.slice, online=False if a.offline else None))
    elif a.cmd == "e2":
        from .experiments import e2

        asyncio.run(e2.run(cfg, a.slice, _names(a.policies), _ints(a.clients), a.open_loop))
    elif a.cmd == "e5":
        from .experiments import e5

        asyncio.run(e5.run(cfg, _names(a.pipelines)))
    elif a.cmd == "plots":
        from .analysis.plots import make_all

        make_all(cfg)


if __name__ == "__main__":
    main()
