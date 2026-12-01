"""Results so far, per corpus size, from the records the builds keep (docs/results/).

    PYTHONPATH=. ~/proj-env/bin/python scripts/results_summary.py [--graphs] > summary.md

Reads every graph record in this checkout: artifacts/indexes/graph/<size>/progress.jsonl and the
copies kept in results/ (graph30_progress.jsonl, v2_graph30_progress_before_crash.jsonl, ...). Each
record lists the batches of one build from empty, with each batch's documents, text bytes, wall
time and tokens per stage. A batch belongs to the smallest slice that contains all its documents,
so each size step (10 MB, 10 -> 30 MB, ...) gets its own cost. Prints Markdown:
  - per record: per-size steps and the cumulative totals at each size;
  - build speed by day, to line up with the changes in CHANGELOG.md;
  - E3/E4/E2 summaries, once those runs exist;
  - with --graphs: nodes, edges and folder size of each graph on disk (reads GraphML: slow).
"""
from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

from ragrouter.config import load_config


def slice_sets(cfg) -> list[tuple[int, set]]:
    """[(mb, {doc ids})] for every slice built in this checkout, smallest first."""
    root = Path(cfg["paths"]["artifacts_dir"]) / "corpus"
    out = []
    for mb in sorted(cfg["data"]["slices_mb"]):
        f = root / f"{mb}MB" / "docs.jsonl"
        if f.exists():
            out.append((mb, {json.loads(l)["doc_id"] for l in f.open() if l.strip()}))
    return out


def size_of(doc_ids, slices) -> int | None:
    for mb, ids in slices:
        if all(d in ids for d in doc_ids):
            return mb
    return None


def read(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip()]


def tok(entry, kind=None) -> int:
    t = entry.get("tokens") or {}
    if kind:
        return sum((s or {}).get(kind, 0) for s in t.values())
    return sum((s or {}).get("prompt", 0) + (s or {}).get("completion", 0) for s in t.values())


def fmt_h(s: float) -> str:
    return f"{s / 3600:.1f}"


def record_table(name: str, entries: list[dict], slices) -> list[str]:
    steps = defaultdict(list)
    for e in entries:
        steps[size_of(e["doc_ids"], slices)].append(e)
    lines = [f"### {name}", "",
             f"{len(entries)} batches, {sum(len(e['doc_ids']) for e in entries):,} documents, "
             f"{time.strftime('%b %d %H:%M', time.localtime(entries[0]['timestamp']))} to "
             f"{time.strftime('%b %d %H:%M', time.localtime(entries[-1]['timestamp']))}.", "",
             "| Step | Batches | Docs | Text MB | Hours | h per MB | KB/min | Tokens (M) | Completion (M) | LLM calls | Tokens per KB |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    prev, cum = None, defaultdict(float)
    for mb in sorted(k for k in steps if k is not None):
        es = steps[mb]
        b = sum(e["bytes"] for e in es)
        w = sum(e["wall_s"] for e in es)
        t = sum(tok(e) for e in es)
        c = sum(tok(e, "completion") for e in es)
        calls = sum(tok(e, "calls") for e in es)
        label = f"{mb} MB" if prev is None else f"{prev} -> {mb} MB"
        lines.append(f"| {label} | {len(es)} | {sum(len(e['doc_ids']) for e in es):,} | {b / 1e6:.2f} | {fmt_h(w)} | "
                     f"{w / 3600 / (b / 1e6):.2f} | {b / 1000 / (w / 60):.1f} | {t / 1e6:.1f} | {c / 1e6:.2f} | "
                     f"{calls:,} | {t / (b / 1000):,.0f} |")
        for k, v in (("b", b), ("w", w), ("t", t), ("c", c), ("calls", calls)):
            cum[k] += v
        cum[mb] = dict(cum)  # snapshot
        prev = mb
    if None in steps:
        lines.append(f"| (documents outside every slice) | {len(steps[None])} | | | | | | | | | |")
    lines += ["", "Cumulative from empty:", "",
              "| Size | Text MB | Hours | Tokens (M) | Completion (M) | LLM calls |", "|---|---|---|---|---|---|"]
    for mb in sorted(k for k in cum if isinstance(k, int)):
        s = cum[mb]
        lines.append(f"| {mb} MB | {s['b'] / 1e6:.1f} | {fmt_h(s['w'])} | {s['t'] / 1e6:.1f} | {s['c'] / 1e6:.2f} | {int(s['calls']):,} |")
    return lines + [""]


def by_day(entries: list[dict]) -> list[str]:
    days = defaultdict(list)
    for e in entries:
        days[time.strftime("%Y-%m-%d", time.localtime(e["timestamp"]))].append(e)
    lines = ["| Day | Batches | Text MB | Hours | KB/min | Docs per batch |", "|---|---|---|---|---|---|"]
    for d, es in sorted(days.items()):
        b, w = sum(e["bytes"] for e in es), sum(e["wall_s"] for e in es)
        lines.append(f"| {d} | {len(es)} | {b / 1e6:.2f} | {fmt_h(w)} | {b / 1000 / (w / 60):.1f} | "
                     f"{sum(len(e['doc_ids']) for e in es) / len(es):.0f} |")
    return lines + [""]


def experiments(results: Path) -> list[str]:
    lines = []
    for name in ("e3", "e4", "e2", "train-router"):
        runs = sorted(d for d in results.glob(f"{name}_*") if (d / "summary.json").exists())
        for d in runs:
            s = json.loads((d / "summary.json").read_text())
            lines += [f"### {d.name}", "", "```", json.dumps(s, indent=1, default=str)[:6000], "```", ""]
    return lines or ["No E3, E4, E2 or router runs finished yet.", ""]


def graphs(cfg) -> list[str]:
    import networkx as nx

    lines = ["| Graph | Nodes | Edges | Folder GB |", "|---|---|---|---|"]
    root = Path(cfg["paths"]["artifacts_dir"]) / "indexes" / "graph"
    for d in sorted(p for p in root.iterdir() if p.is_dir()):
        f = d / "graph_chunk_entity_relation.graphml"
        if not f.exists():
            continue
        try:
            g = nx.read_graphml(f)
            n, m = f"{g.number_of_nodes():,}", f"{g.number_of_edges():,}"
        except Exception as e:  # noqa: BLE001
            n, m = f"unreadable ({type(e).__name__})", ""
        size = sum(p.stat().st_size for p in d.iterdir() if p.is_file()) / 1e9
        lines.append(f"| {d.name} | {n} | {m} | {size:.2f} |")
    return lines + [""]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/base.yaml")
    ap.add_argument("--graphs", action="store_true", help="also read each GraphML for node and edge counts")
    a = ap.parse_args()
    cfg = load_config(a.config)
    slices = slice_sets(cfg)
    results = Path(cfg["paths"]["results_dir"])
    records = sorted(Path(cfg["paths"]["artifacts_dir"], "indexes", "graph").glob("*/progress.jsonl"))
    records += sorted(results.glob("*progress*.jsonl"))
    out = [f"# Results summary: {Path.cwd().name}, model {cfg['llm']['model']}", "",
           f"Generated {time.strftime('%Y-%m-%d %H:%M')}. Slices: {', '.join(f'{mb} MB' for mb, _ in slices)}.", "",
           "## Graph builds, per corpus size", ""]
    for r in records:
        entries = read(r)
        if entries:
            out += record_table(str(r), entries, slices)
    longest = max((read(r) for r in records), key=len, default=[])
    if longest:
        out += ["## Build speed by day (longest record)", ""] + by_day(longest)
    if a.graphs:
        out += ["## Graphs on disk", ""] + graphs(cfg)
    out += ["## Experiments", ""] + experiments(results)
    print("\n".join(out))


if __name__ == "__main__":
    main()
