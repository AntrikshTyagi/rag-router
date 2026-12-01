"""E3: quality and cost by query type (owner E) -- tests H1 and H2.

Every question is answered on both routes through the same service the API uses.
On the reference slice all splits are answered, because this run is also the
router's label table (P6.1); summary tables use the TEST split only.
For other slices pass --splits test.

Outputs in the run folder:
  queries.jsonl      raw per-query log records (the P0.7 schema)
  answers.jsonl      records + scores (EM, F1, containment, gold recall, judge verdict)
  contexts.jsonl     retrieved contexts (for RAGAS)
  judge_pairs.jsonl  both answers and the judge's per-criterion verdicts for global questions
Answers are stored, so scoring can be redone without the GPU: `ragrouter e3 --rescore`.

Resumable (v2, 2-hour gpu-submit jobs): questions are answered in chunks, and each finished chunk
is appended to results/partial_e3_<slice>_<key>/rows.jsonl. A rerun with the same questions
continues in the same run folder and skips what is done. With RAGROUTER_DEADLINE set, the run
pauses (exit 75) before a chunk, or the judging, that would not finish in time.

Judging: with judge.deferred (v2 on nebula21, where the GPU holds one model at a time) E3 only
answers and marks the run "judge": "pending"; `ragrouter e3-judge`, run in a job that serves the
judge model, judges every pending run and rewrites its tables. Otherwise E3 judges inline.
Verdicts are checkpointed either way (verdicts.jsonl).
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import shutil
import time
from pathlib import Path

from ..config import finish_run, latest_run, load_summary, reference_slice, start_run
from ..data.io import load_queries, read_jsonl, write_jsonl
from ..eval import judge as J
from ..eval.metrics import bootstrap_ci, gold_recall, mean_std, percentiles, score
from ..serving.llm import build_llm
from ..serving.service import build_service
from ..logschema import FILE_NAME
from .common import enrich, warn_if_uncalibrated

POLICY_OF = {"vector": "always_vector", "graph": "always_graph"}
CHUNK = 256          # questions per checkpoint
JUDGE_RESERVE_S = 900  # time kept for judging the global questions before a deadline


def partial_dir(cfg: dict, slice_: str, queries) -> Path:
    """Checkpoint folder for one slice and one exact question list."""
    key = hashlib.sha1("\n".join(q.qid for q in queries).encode()).hexdigest()[:10]
    return Path(cfg["paths"]["results_dir"]) / f"partial_e3_{slice_}_{key}"


def mean_or_none(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def add_scores(row: dict, q) -> dict:
    if q.answers and not row["error"]:
        row.update(score(row["answer"], q.answers))
    elif q.answers:
        row.update(em=0.0, f1=0.0, contains=0.0)
    if row["route"] == "vector":
        row["gold_recall"] = gold_recall(row["retrieved_ids"], q.gold_doc_ids)
    return row


def summarize(rows: list[dict], cfg: dict, n_boot: int) -> dict:
    test = [r for r in rows if r["split"] == "test"]
    table = []
    keys = dict.fromkeys(k for r in test for k in ((r["route"], r["qtype"], "all"), (r["route"], r["qtype"], r["source"])))
    for route, qtype, source in keys:
        rs = [r for r in test if r["route"] == route and r["qtype"] == qtype and source in ("all", r["source"])]
        item = {"route": route, "qtype": qtype, "source": source, "n": len(rs),
                "errors": sum(bool(r["error"]) for r in rs),
                "tokens": mean_std([r["tokens"] for r in rs])[0],
                "extra_llm_tokens": mean_std([r["extra_llm_tokens"] for r in rs])[0],
                "cost_usd": mean_or_none([r["cost_usd"] for r in rs]),
                **{f"latency_{k}": v for k, v in percentiles([r["total_s"] for r in rs], (50, 95)).items()}}
        if qtype != "global":
            item["f1"] = bootstrap_ci([r["f1"] for r in rs], n_boot, cfg.get("seed", 0))
            item["em"] = mean_std([r["em"] for r in rs])[0]
            item["contains"] = mean_std([r["contains"] for r in rs])[0]
            if route == "vector":
                item["gold_recall"] = mean_std([r.get("gold_recall") for r in rs])[0]
        table.append(item)
    judged = {r["qid"]: r for r in test if r["qtype"] == "global" and r["route"] == "graph" and "judge" in r}
    outcomes = [{"vector": "a", "graph": "b", "tie": "tie"}[r["judge_winner"]] for r in judged.values()]
    return {"split": "test", "table": table, "n_global_judged": len(judged),
            "global_graph_win_rate": J.win_rate(outcomes, "b"),
            "global_graph_win_rate_by_criterion": {
                c: J.win_rate([r["judge"][c]["winner"] for r in judged.values()], "b") for c in J.CRITERIA}}


def show(summary: dict) -> None:
    for t in summary["table"]:
        if t["source"] == "all":
            q = (f"F1={t['f1']['mean']:.3f} [{t['f1']['ci_low']:.3f}, {t['f1']['ci_high']:.3f}] EM={t['em']:.3f}"
                 if "f1" in t and t["f1"]["mean"] is not None else "")
            print(f"  {t['route']:7s}{t['qtype']:7s} n={t['n']:<4} {q:44s} {t['tokens']:7.0f} tok/query")
    print(f"  global questions: graph win rate over vector = {summary['global_graph_win_rate']:.2f} "
          f"(n={summary['n_global_judged']})")


async def run(cfg: dict, slice_mb=None, splits=None, limit=None) -> dict:
    e = cfg["experiments"]["e3"]
    slice_ = reference_slice(cfg, slice_mb)
    queries = [q for q in load_queries(cfg) if not splits or q.split in splits][:limit]
    from ..pipelines.graph.pipeline import BuildPaused, deadline

    pdir = partial_dir(cfg, slice_, queries)
    pdir.mkdir(parents=True, exist_ok=True)
    rows_file, run_file = pdir / "rows.jsonl", pdir / "run_dir.txt"
    done = {}
    if rows_file.exists():
        for line in rows_file.read_text().splitlines():
            if line.strip():
                rec = json.loads(line)
                done[(rec["row"]["qid"], rec["row"]["route"])] = rec
    if run_file.exists() and Path(run_file.read_text().strip()).is_dir():
        run_dir = Path(run_file.read_text().strip())  # continue the same run (its logs append)
        print(f"[E3] resuming run {run_dir.name}: {len(done)} of {2 * len(queries)} answers done", flush=True)
    else:
        run_dir = start_run(cfg, "e3", slice=slice_)
        run_file.write_text(str(run_dir))
    warn_if_uncalibrated(cfg)
    llm = build_llm(cfg)
    svc = await build_service(cfg, slice_, list(POLICY_OF.values()), run_dir.name, run_dir / FILE_NAME, llm=llm)
    sem = asyncio.Semaphore(e["concurrency"])

    async def ask(q, policy):
        async with sem:
            return await svc.query(q.question, policy, q.qid, q.qtype, with_contexts=True)

    stop_at, last = deadline(), None
    for route, policy in POLICY_OF.items():
        todo = [q for q in queries if (q.qid, route) not in done]
        print(f"[E3] {slice_}: {route} route answering {len(todo)} of {len(queries)} questions", flush=True)
        for i in range(0, len(todo), CHUNK):
            chunk = todo[i : i + CHUNK]
            if stop_at is not None and last is not None and time.time() + 1.5 * last > stop_at:
                await svc.close()
                raise BuildPaused(f"[E3] pausing: {len(done)} of {2 * len(queries)} answers saved")
            t0 = time.time()
            results = await asyncio.gather(*(ask(q, policy) for q in chunk))
            with rows_file.open("a") as f:
                for q, (log, ctx) in zip(chunk, results):
                    row = enrich(log, q, cfg)
                    row["route"] = route  # a failed request has no route in its log; keep it attributed here
                    rec = {"row": add_scores(row, q), "ctx": ctx, "answer": log.answer}
                    done[(q.qid, route)] = rec
                    f.write(json.dumps(rec, default=str) + "\n")
            last = time.time() - t0
            print(f"    {route}: {min(i + CHUNK, len(todo))}/{len(todo)} in {last:.0f} s", flush=True)
    await svc.close()

    rows, contexts, answer = [], [], {}
    for route in POLICY_OF:
        for q in queries:
            rec = done[(q.qid, route)]
            rows.append(rec["row"])
            contexts.append({"qid": q.qid, "route": route, "contexts": rec["ctx"]})
            answer[(q.qid, route)] = rec["answer"]
    # Global questions have no gold answer: judge vector (a) against graph (b).
    globals_ = [q for q in queries if q.qtype == "global"]
    if deferred_judge(cfg):
        # The judge is another model, served in its own job (`ragrouter e3-judge`, phase `judge`).
        verdicts, judged_by = {}, PENDING if globals_ else None
        print(f"[E3] answers done; {len(globals_)} global questions wait for `ragrouter e3-judge`", flush=True)
    else:
        if stop_at is not None and time.time() + JUDGE_RESERVE_S > stop_at:
            raise BuildPaused("[E3] pausing before judging: every answer is saved")
        judge_llm = build_llm(cfg, "judge")
        items = [(q.qid, q.question, answer[(q.qid, "vector")], answer[(q.qid, "graph")]) for q in globals_]
        verdicts = await judge_items(cfg, judge_llm, items, pdir / "verdicts.jsonl", stop_at)
        judged_by = getattr(judge_llm, "model", None)
    attach_verdicts(rows, verdicts)

    write_jsonl(run_dir / "answers.jsonl", rows)
    write_jsonl(run_dir / "contexts.jsonl", contexts)
    write_jsonl(run_dir / "judge_pairs.jsonl", [
        {"qid": q.qid, "question": q.question, "split": q.split, "vector": answer[(q.qid, "vector")],
         "graph": answer[(q.qid, "graph")], "judge": verdicts.get(q.qid), "judge_winner": winner_of(verdicts.get(q.qid))}
        for q in globals_])
    summary = {"slice": slice_, "n_questions": len(queries), "judge": judged_by,
               **summarize(rows, cfg, e["bootstrap"])}
    finish_run(run_dir, summary)
    shutil.rmtree(pdir, ignore_errors=True)  # finished: the run folder holds everything
    show(summary)
    return summary


# --------------------------------------------------------------------------- judging
PENDING = "pending"  # summary["judge"] of a run whose global questions are not judged yet


def deferred_judge(cfg: dict) -> bool:
    """judge.deferred: the judge model is served in a separate job, after the answers (v2, one GPU)."""
    return bool((cfg.get("judge") or {}).get("deferred")) and not cfg.get("mock")


def winner_of(verdict: dict | None) -> str | None:
    return None if verdict is None else {"a": "vector", "b": "graph", "tie": "tie"}[J.overall(verdict)]


def attach_verdicts(rows: list[dict], verdicts: dict) -> None:
    for r in rows:
        if r["qid"] in verdicts:
            r["judge"], r["judge_winner"] = verdicts[r["qid"]], winner_of(verdicts[r["qid"]])


async def judge_items(cfg: dict, judge_llm, items, vfile: Path, stop_at=None) -> dict:
    """{qid: verdict} for items (qid, question, vector answer, graph answer). Each verdict is appended
    to `vfile` as it arrives and reused on a rerun, so a pause or an outage loses nothing."""
    from ..pipelines.graph.pipeline import BuildPaused

    jcfg = cfg.get("judge") or {}
    judge = J.mock_judge_pair if cfg.get("mock") else J.judge_pair
    verdicts = {}
    if vfile.exists():
        for line in vfile.read_text().splitlines():
            if line.strip():
                rec = json.loads(line)
                verdicts[rec["qid"]] = rec["verdict"]
    todo = [it for it in items if it[0] not in verdicts]
    print(f"[E3] judging {len(todo)} of {len(items)} global questions with {getattr(judge_llm, 'model', '?')}",
          flush=True)
    judge_sem = asyncio.Semaphore(jcfg.get("concurrency") or
                                  ((cfg.get("experiments") or {}).get("e3") or {}).get("concurrency") or 8)
    waits = [30, 60, 120, 240, 480]  # on top of the client's own retries (judge.max_retries)

    async def judge_one(qid, question, a, b):
        async with judge_sem:
            for attempt in range(len(waits) + 1):
                if stop_at is not None and time.time() > stop_at:
                    raise BuildPaused(f"[E3] pausing during judging: {len(verdicts)} verdicts saved")
                try:
                    v = await judge(judge_llm, question, a, b, jcfg.get("max_tokens", 200))
                    break
                except Exception as exc:  # timeout, 5xx, rate limit: wait and try again
                    if attempt == len(waits):
                        raise
                    print(f"    judge {qid}: {type(exc).__name__}: {str(exc)[:160]}; retry in {waits[attempt]} s",
                          flush=True)
                    await asyncio.sleep(waits[attempt])
            verdicts[qid] = v
            with vfile.open("a") as f:
                f.write(json.dumps({"qid": qid, "verdict": v}) + "\n")
            print(f"    judged {len(verdicts)}/{len(items)}", flush=True)

    await asyncio.gather(*(judge_one(*it) for it in todo))
    return verdicts


def unfinished_e3(cfg: dict, slice_: str | None = None) -> list[Path]:
    """Checkpoint folders of E3 runs that are still answering (on one slice, if given)."""
    out = []
    for d in Path(cfg["paths"]["results_dir"]).glob(f"partial_e3_{slice_ + '_' if slice_ else ''}*"):
        rf = d / "run_dir.txt"
        if rf.exists() and Path(rf.read_text().strip()).is_dir() and not (Path(rf.read_text().strip()) / "summary.json").exists():
            out.append(d)
    return out


async def judge_pending(cfg: dict) -> list[str]:
    """`ragrouter e3-judge`: judge every finished E3 run whose global questions wait for the judge,
    then rewrite its answers, judge pairs and summary. Run it with the judge model served."""
    from ..config import finished_runs
    from ..pipelines.graph.pipeline import BuildPaused, deadline

    pending = [d for d in finished_runs(cfg, "e3") if load_summary(d).get("judge") == PENDING]
    waiting = unfinished_e3(cfg)
    if not pending:
        if waiting:  # E3 paused and is still to resume: judge after it (exit 75 keeps the job in the list)
            raise BuildPaused("[E3-judge] nothing to judge yet; E3 still answering in " + ", ".join(d.name for d in waiting))
        print("[E3-judge] no E3 run waits for the judge", flush=True)
        return []
    judge_llm = build_llm(cfg, "judge")
    if not cfg.get("mock"):
        served = [m.id async for m in judge_llm.client.models.list()]
        if judge_llm.model not in served:
            raise SystemExit(f"[E3-judge] the server at {cfg['judge'].get('base_url')} serves {served}, not the judge "
                             f"{judge_llm.model}. Run this phase in a judge job (scripts/nebula_job.sh judge).")
    stop_at, done = deadline(), []
    for run_dir in pending:
        pairs = read_jsonl(run_dir / "judge_pairs.jsonl")
        print(f"[E3-judge] {run_dir.name}: {len(pairs)} global questions", flush=True)
        verdicts = await judge_items(cfg, judge_llm, [(p["qid"], p["question"], p["vector"], p["graph"]) for p in pairs],
                                     run_dir / "verdicts.jsonl", stop_at)
        rows = read_jsonl(run_dir / "answers.jsonl")
        attach_verdicts(rows, verdicts)
        for p in pairs:
            p["judge"], p["judge_winner"] = verdicts[p["qid"]], winner_of(verdicts[p["qid"]])
        write_jsonl(run_dir / "answers.jsonl", rows)
        write_jsonl(run_dir / "judge_pairs.jsonl", pairs)
        old = load_summary(run_dir)
        # Tables are recomputed with the settings the E3 run itself used (its stored config).
        run_cfg = json.loads((run_dir / "config.json").read_text()) if (run_dir / "config.json").exists() else cfg
        e3cfg = (run_cfg.get("experiments") or {}).get("e3") or (cfg.get("experiments") or {}).get("e3") or {}
        summary = {**old, "judge": judge_llm.model, **summarize(rows, run_cfg, e3cfg.get("bootstrap", 1000))}
        finish_run(run_dir, summary)
        show(summary)
        done.append(run_dir.name)
    if waiting:
        print("[E3-judge] note: E3 is still answering in " + ", ".join(d.name for d in waiting)
              + "; run this phase again after it finishes", flush=True)
    return done


def rescore(cfg: dict, slice_mb=None) -> dict:
    """Recompute scores and tables from the stored answers of the latest E3 run (P5.6)."""
    slice_ = reference_slice(cfg, slice_mb)
    src = latest_run(cfg, "e3", slice=slice_)
    queries = {q.qid: q for q in load_queries(cfg)}
    rows = [add_scores(r, queries[r["qid"]]) for r in read_jsonl(src / "answers.jsonl") if r["qid"] in queries]
    run_dir = start_run(cfg, "e3", slice=slice_, rescored_from=src.name)
    write_jsonl(run_dir / "answers.jsonl", rows)
    for name in ("contexts.jsonl", "judge_pairs.jsonl", FILE_NAME):
        if (src / name).exists():
            (run_dir / name).write_bytes((src / name).read_bytes())
    summary = {"slice": slice_, "rescored_from": src.name, "n_questions": len(rows) // 2,
               "judge": load_summary(src).get("judge"),
               **summarize(rows, cfg, cfg["experiments"]["e3"]["bootstrap"])}
    finish_run(run_dir, summary)
    show(summary)
    return summary


def ragas(cfg: dict, slice_mb=None, n: int = 100) -> dict:
    """RAGAS faithfulness on a sample of test questions from the latest E3 run."""
    import random

    from ..eval.ragas_eval import faithfulness

    slice_ = reference_slice(cfg, slice_mb)
    src = latest_run(cfg, "e3", slice=slice_)
    ctx = {(c["qid"], c["route"]): c["contexts"] for c in read_jsonl(src / "contexts.jsonl")}
    rows = [r for r in read_jsonl(src / "answers.jsonl") if r["split"] == "test" and r["qtype"] != "global"]
    qids = sorted({r["qid"] for r in rows})
    keep = set(random.Random(cfg.get("seed", 0)).sample(qids, min(n, len(qids))))
    rows = [r for r in rows if r["qid"] in keep]
    scores = faithfulness([{"question": r["question"], "answer": r["answer"],
                            "contexts": ctx[(r["qid"], r["route"])]} for r in rows], cfg)
    run_dir = start_run(cfg, "ragas", slice=slice_)
    write_jsonl(run_dir / "faithfulness.jsonl",
                [{"qid": r["qid"], "route": r["route"], "faithfulness": s} for r, s in zip(rows, scores)])
    out = {"slice": slice_, "from": src.name, "n_questions": len(keep), "faithfulness": {}}
    for route, qtype in dict.fromkeys((r["route"], r["qtype"]) for r in rows):
        xs = [s for r, s in zip(rows, scores) if (r["route"], r["qtype"]) == (route, qtype) and s == s]
        out["faithfulness"][f"{route}/{qtype}"] = mean_std(xs)[0]
    finish_run(run_dir, out)
    return out
