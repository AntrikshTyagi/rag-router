"""JSONL formats and loaders. One document format for every slice: doc_id, title, text, source.
File locations follow the artefact layout in ragrouter/config.py."""
from __future__ import annotations

import json
import random
from dataclasses import asdict
from pathlib import Path

from ..config import normalized_dir, slice_dir, updates_dir, workloads_dir
from ..types import Doc, Query


def write_jsonl(path, rows) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for r in rows:
            f.write(json.dumps(r if isinstance(r, dict) else asdict(r), default=str) + "\n")


def read_jsonl(path) -> list[dict]:
    with Path(path).open() as f:
        return [json.loads(line) for line in f if line.strip()]


def read_docs(path) -> list[Doc]:
    return [Doc(**r) for r in read_jsonl(path)]


# ---- corpus
def slice_file(cfg: dict, name: str) -> Path:
    return slice_dir(cfg, name) / "docs.jsonl"


def load_slice(cfg: dict, name: str) -> list[Doc]:
    """Corpus slice by name, e.g. "10MB"."""
    path = slice_file(cfg, name)
    if not path.exists():
        raise SystemExit(f"{path} not found. Run `ragrouter build-corpus` (or `python -m tests.make_fixtures`).")
    return read_docs(path)


def update_file(cfg: dict, fraction: float) -> Path:
    return updates_dir(cfg) / f"update_{round(fraction * 100)}pct.jsonl"


def load_update(cfg: dict, fraction: float) -> list[Doc]:
    return read_docs(update_file(cfg, fraction))


# ---- questions
def queries_file(cfg: dict) -> Path:
    return normalized_dir(cfg) / "queries.jsonl"


def update_questions_file(cfg: dict) -> Path:
    return updates_dir(cfg) / "update_questions.jsonl"


def load_queries(cfg: dict, split: str | None = None) -> list[Query]:
    path = queries_file(cfg)
    if not path.exists():
        raise SystemExit(f"{path} not found. Run `ragrouter prepare` (or `python -m tests.make_fixtures`).")
    return [q for q in (Query(**r) for r in read_jsonl(path)) if split is None or q.split == split]


def load_update_questions(cfg: dict) -> list[Query]:
    path = update_questions_file(cfg)
    return [Query(**r) for r in read_jsonl(path)] if path.exists() else []


def assign_splits(queries: list[Query], fractions: dict[str, float], seed: int) -> None:
    """Train/val/test split, stratified by dataset (P1.3). Each question lands in exactly one split."""
    by_source: dict[str, list[Query]] = {}
    for q in queries:
        by_source.setdefault(q.source, []).append(q)
    for source, qs in sorted(by_source.items()):
        qs = sorted(qs, key=lambda q: q.qid)
        random.Random(f"{seed}/{source}").shuffle(qs)
        a = round(len(qs) * fractions["train"])
        b = a + round(len(qs) * fractions["val"])
        for i, q in enumerate(qs):
            q.split = "train" if i < a else "val" if i < b else "test"


# ---- workloads
def sample_mix(qs: list[Query], mix: dict[str, float], n: int, seed: int) -> list[Query]:
    """n questions in the given single/multi/global proportions, in a fixed shuffled order.
    A type with too few questions is resampled with replacement."""
    rng, out = random.Random(seed), []
    for qtype, frac in mix.items():
        pool, k = sorted((q for q in qs if q.qtype == qtype), key=lambda q: q.qid), round(n * frac)
        if k and not pool:
            print(f"warning: workload wants {k} {qtype} questions but none exist (run gen-global / freeze-global?)")
        elif k:
            out += rng.sample(pool, k) if k <= len(pool) else rng.choices(pool, k=k)
    rng.shuffle(out)
    return out


def workload_file(cfg: dict, name: str) -> Path:
    return workloads_dir(cfg) / f"{name}.jsonl"


def load_workload(cfg: dict, name: str) -> list[Query]:
    """E4/E2 workload (P1.12): test-split questions in a fixed order. Built once, then reused."""
    path = workload_file(cfg, name)
    if not path.exists():
        d = cfg["data"]
        write_jsonl(path, sample_mix(load_queries(cfg, "test"), d["workloads"][name], d["workload_size"],
                                     cfg.get("seed", 0)))
    return [Query(**r) for r in read_jsonl(path)]
