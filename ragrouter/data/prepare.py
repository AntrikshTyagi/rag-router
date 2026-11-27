"""Corpus and question sets (Phase 1), in three steps:

  prepare       download the samples to artifacts/raw/ (with checksums), then normalise them
                into the question set and the gold documents in artifacts/normalized/
  build-corpus  build the nested slices, manifests, E5 update sets and the data card
  verify        re-check everything on disk; exits non-zero on the first problem

The corpus is built around the questions, because a random Wikipedia slice does not contain
the passages that answer NQ or HotpotQA questions:

  required  the gold documents of every sampled question, plus ALL MultiHop-RAG news
            articles (its questions are about news, not Wikipedia)
  filler    HotpotQA's distractor paragraphs first (hard negatives), then Wikipedia
            articles in dump order

Slice N = required + the shortest filler prefix that reaches N MB, so every smaller slice
is a strict subset of the next and every question is answerable at every size. If the
required documents do not fit the smallest slice, `prepare` shrinks the NQ and HotpotQA
samples until they do (P1.7).

Update sets for E5 are Wikipedia articles held out of every slice.
"""
from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

from ..config import normalized_dir, raw_dir, slice_name, updates_dir
from ..types import Doc, Query
from .io import (assign_splits, load_queries, queries_file, read_docs, read_jsonl, slice_file, update_file,
                 workload_file, write_jsonl)

MB = 1_000_000

# The raw samples are saved under artifacts/raw/ with checksums (P1.1). Every download is also
# pinned to a Hugging Face commit (`data.revisions`), so a rerun reads identical upstream data.
REPOS = {"nq": "google-research-datasets/natural_questions", "hotpotqa": "hotpotqa/hotpot_qa",
         "multihop_rag": "yixuantt/MultiHopRAG", "wikipedia": "wikimedia/wikipedia"}
DATASETS = {"nq": "google-research-datasets/natural_questions (validation)",
            "hotpotqa": "hotpotqa/hotpot_qa, distractor (validation)",
            "multihop_rag": "yixuantt/MultiHopRAG (MultiHopRAG + corpus)",
            "wikipedia": "wikimedia/wikipedia"}


def _id(prefix: str, title: str) -> str:
    return f"{prefix}-{hashlib.sha1(title.encode()).hexdigest()[:12]}"


def _bytes(docs) -> int:
    return sum(d.nbytes for d in docs)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def take(stream, nbytes: int) -> list[Doc]:
    out, total = [], 0
    for d in stream:
        if total >= nbytes:
            break
        out.append(d)
        total += d.nbytes
    return out


# =========================================================================== prepare: download
def resolve_revisions(cfg: dict, latest=None) -> dict[str, str]:
    """The Hugging Face commit to download for each dataset (P1.1): `data.revisions` where
    pinned, otherwise the dataset's current commit, printed so it can be pinned."""
    pinned, out = cfg["data"].get("revisions") or {}, {}
    for key, repo in REPOS.items():
        rev = pinned.get(key) or ""
        if not rev:
            if latest is None:
                from huggingface_hub import HfApi

                latest = lambda r: HfApi().dataset_info(r).sha  # noqa: E731
            rev = latest(repo)
            print(f"  {key}: not pinned, using the current commit {rev}; pin it in configs/base.yaml "
                  f'under data.revisions as  {key}: "{rev}"  (quoted, so YAML keeps it a string)')
        out[key] = rev
    return out


def download(cfg: dict) -> dict:
    """Save the sampled raw data to artifacts/raw/. A file that already exists is kept, so
    the step can be rerun; delete a file to fetch it again."""
    from datasets import load_dataset

    d, seed, out = cfg["data"], cfg.get("seed", 0), raw_dir(cfg)
    out.mkdir(parents=True, exist_ok=True)
    rev = resolve_revisions(cfg)
    record = out / "checksums.json"
    used = json.loads(record.read_text()).get("revisions", {}) if record.exists() else {}

    def save(name, rows, key):
        path = out / name
        if path.exists():
            print(f"  {path} exists, keeping it")
            if used.get(name) not in (None, rev[key]):
                print(f"  WARNING: {name} was downloaded at {used[name]}, not the pinned {rev[key]}; "
                      "delete it to fetch the pinned version")
            used.setdefault(name, rev[key])
        else:
            write_jsonl(path, rows())
            used[name] = rev[key]
            print(f"  wrote {path} ({REPOS[key]} at {rev[key]})")

    def nq():
        """Natural Questions, validation: the first n questions with a short answer, in dataset
        order. Pages are very large, so only a window of tokens around the answer is stored."""
        ds = load_dataset(REPOS["nq"], split="validation", streaming=True, revision=rev["nq"])
        n, window = 0, d["nq_window_tokens"]
        for ex in ds:
            short = ex["annotations"]["short_answers"]  # one entry per annotator
            answers = sorted({t for a in short for t in a["text"]})
            starts = [s for a in short for s in a["start_token"]]
            if not answers or not starts:
                continue
            tok = ex["document"]["tokens"]
            lo = max(0, starts[0] - window // 2)
            text = " ".join(t for t, html in zip(tok["token"][lo : lo + window], tok["is_html"][lo : lo + window])
                            if not html)
            yield {"id": str(ex["id"]), "question": ex["question"]["text"], "answers": answers,
                   "title": ex["document"]["title"], "window_text": text}
            n += 1
            if n >= d["n_nq"]:
                return

    def hotpot():
        ds = load_dataset(REPOS["hotpotqa"], "distractor", split="validation",
                          revision=rev["hotpotqa"]).shuffle(seed=seed)
        yield from ds.select(range(min(d["n_hotpot"], len(ds))))

    def wiki():
        """Enough Wikipedia for the largest slice plus the update sets, with some slack."""
        need = 1.05 * (max(d["slices_mb"]) + max(d["update_fractions"]) * d["update_base_mb"]) * MB
        total = 0
        for ex in load_dataset(REPOS["wikipedia"], d["wikipedia_dump"], split="train", streaming=True,
                               revision=rev["wikipedia"]):
            if len(ex["text"]) < 500:
                continue
            yield {"id": str(ex["id"]), "title": ex["title"], "text": ex["text"]}
            total += len(ex["title"].encode()) + len(ex["text"].encode())
            if total >= need:
                return

    mh = REPOS["multihop_rag"]
    save("nq.jsonl", nq, "nq")
    save("hotpotqa.jsonl", hotpot, "hotpotqa")
    save("multihop_rag_queries.jsonl",
         lambda: load_dataset(mh, "MultiHopRAG", split="train", revision=rev["multihop_rag"]), "multihop_rag")
    save("multihop_rag_corpus.jsonl",
         lambda: load_dataset(mh, "corpus", split="train", revision=rev["multihop_rag"]), "multihop_rag")
    save("wikipedia.jsonl", wiki, "wikipedia")
    checksums = {f.name: sha256(f) for f in sorted(out.glob("*.jsonl"))}
    record.write_text(json.dumps({"sources": DATASETS, "revisions": used, "sha256": checksums}, indent=2))
    return checksums


# =========================================================================== prepare: normalise
def normalize_nq(rows):
    out = []
    for r in rows:
        doc = Doc(f"nq-{r['id']}", r["title"], r["window_text"], "nq")
        out.append((Query(f"nq-{r['id']}", r["question"], r["answers"], "single", "nq", gold_doc_ids=[doc.doc_id]),
                    [doc]))
    return out


def normalize_hotpot(rows):
    """Gold = the supporting paragraphs; the other paragraphs become hard-negative filler."""
    out, distractors = [], {}
    for ex in rows:
        support, gold = set(ex["supporting_facts"]["title"]), []
        for title, sents in zip(ex["context"]["title"], ex["context"]["sentences"]):
            doc = Doc(_id("hp", title), title, "".join(sents), "hotpotqa")
            if title in support:
                gold.append(doc)
            else:
                distractors.setdefault(doc.doc_id, doc)
        out.append((Query(f"hp-{ex['id']}", ex["question"], [ex["answer"]], "multi", "hotpotqa",
                          gold_doc_ids=[doc.doc_id for doc in gold],
                          meta={"type": ex["type"], "level": ex["level"]}), gold))
    return out, list(distractors.values())


def normalize_multihop(query_rows, corpus_rows, seed: int, n: int | None):
    """Answerable queries only (null queries dropped), and only those whose evidence articles
    are all in the corpus (P1.4). n=None keeps every such query and every article."""
    import random

    corpus = {a["title"]: Doc(_id("mh", a["title"]), a["title"], a["body"], "multihop_rag") for a in corpus_rows}
    rows = list(query_rows)
    random.Random(seed).shuffle(rows)
    queries, needed, dropped = [], set(), 0
    for ex in rows:
        if ex["question_type"] == "null_query":
            continue
        titles = sorted({e["title"] for e in ex["evidence_list"]})
        if not titles or any(t not in corpus for t in titles):
            dropped += 1
            continue
        needed |= set(titles)
        queries.append(Query(f"mh-{len(queries)}", ex["query"], [ex["answer"]], "multi", "multihop_rag",
                             gold_doc_ids=[corpus[t].doc_id for t in titles], meta={"type": ex["question_type"]}))
        if n and len(queries) >= n:
            break
    docs = list(corpus.values()) if n is None else [corpus[t] for t in sorted(needed)]
    return queries, docs, dropped


def normalize(cfg: dict) -> dict:
    """artifacts/raw/ -> artifacts/normalized/: the question set with splits, the required
    (gold) documents and the hard negatives, all in the common formats."""
    d, seed, raw, out = cfg["data"], cfg.get("seed", 0), raw_dir(cfg), normalized_dir(cfg)
    nq = normalize_nq(read_jsonl(raw / "nq.jsonl"))
    hp, hard_negatives = normalize_hotpot(read_jsonl(raw / "hotpotqa.jsonl"))
    mh_queries, mh_docs, mh_dropped = normalize_multihop(
        read_jsonl(raw / "multihop_rag_queries.jsonl"), read_jsonl(raw / "multihop_rag_corpus.jsonl"),
        seed, d.get("n_multihop"))
    requested = {"n_nq": len(nq), "n_hotpot": len(hp)}
    record = raw / "checksums.json"
    revisions = json.loads(record.read_text()).get("revisions", {}) if record.exists() else {}

    # P1.7: shrink the NQ and HotpotQA samples until every gold document fits the smallest slice.
    budget = d["gold_budget"] * min(d["slices_mb"]) * MB
    if _bytes(mh_docs) > budget:
        raise SystemExit(f"MultiHop-RAG articles alone take {_bytes(mh_docs) / MB:.1f} MB; "
                         "the smallest slice must be larger, or set data.n_multihop.")

    def required_docs():
        docs = {doc.doc_id: doc for _, gold in nq + hp for doc in gold}
        docs.update({doc.doc_id: doc for doc in mh_docs})
        return list(docs.values())

    while _bytes(required_docs()) > budget:
        nq, hp = nq[: int(len(nq) * 0.9)], hp[: int(len(hp) * 0.9)]
    required = required_docs()
    queries = [q for q, _ in nq] + [q for q, _ in hp] + mh_queries
    assign_splits(queries, d["splits"], seed)
    gold_ids = {doc.doc_id for doc in required}
    return write_normalized(cfg, queries, required, [doc for doc in hard_negatives if doc.doc_id not in gold_ids],
                            {"requested": requested, "multihop_dropped_missing_evidence": mh_dropped,
                             "dataset_revisions": revisions})


def write_normalized(cfg: dict, queries, required, hard_negatives, extra: dict) -> dict:
    out = normalized_dir(cfg)
    files = [queries_file(cfg), out / "required_docs.jsonl", out / "hard_negatives.jsonl"]
    write_jsonl(files[0], queries)
    write_jsonl(files[1], required)
    write_jsonl(files[2], hard_negatives)
    for source in sorted({q.source for q in queries}):  # P1.2: one JSONL per dataset as well
        files.append(out / f"questions_{source}.jsonl")
        write_jsonl(files[-1], [q for q in queries if q.source == source])
    counts: dict[str, dict[str, int]] = {}
    for q in queries:
        counts.setdefault(q.source, {}).setdefault(q.split, 0)
        counts[q.source][q.split] += 1
    info = {"questions": counts, "required_documents": len(required),
            "required_mb": round(_bytes(required) / MB, 3), **extra,
            "sha256": {f.name: sha256(f) for f in files}}
    (out / "data_info.json").write_text(json.dumps(info, indent=2))
    return info


def prepare(cfg: dict) -> dict:
    download(cfg)
    return normalize(cfg)


# =========================================================================== build-corpus
def manifest(path: Path, docs: list[Doc]) -> dict:
    by_source: dict[str, int] = {}
    for d in docs:
        by_source[d.source] = by_source.get(d.source, 0) + 1
    return {"file": path.name, "bytes": _bytes(docs), "documents": len(docs),
            "tokens_estimate": _bytes(docs) // 4,  # ~4 bytes per token for English text
            "documents_by_source": by_source, "sha256": sha256(path)}


def write_corpus(cfg: dict, required: list[Doc], filler: list[Doc], held_out: list[Doc],
                 bytes_per_mb: int = MB) -> dict:
    """Slices, manifests, update sets and data card from documents already in memory.
    `filler` is in its fixed order; `held_out` is the E5 update pool. `bytes_per_mb` is only
    lowered by the synthetic fixtures, whose slices keep their names but are much smaller."""
    d = cfg["data"]
    need, manifests = _bytes(required), {}
    for mb in sorted(d["slices_mb"]):
        docs = required + take(iter(filler), mb * bytes_per_mb - need)
        # Deterministic order that mixes gold and filler and does not depend on the slice size.
        docs.sort(key=lambda doc: hashlib.sha1(doc.doc_id.encode()).hexdigest())
        path = slice_file(cfg, slice_name(mb))
        write_jsonl(path, docs)
        manifests[slice_name(mb)] = manifest(path, docs)
        (path.parent / "manifest.json").write_text(json.dumps(manifests[slice_name(mb)], indent=2))
    base_bytes = _bytes(read_docs(slice_file(cfg, slice_name(d["update_base_mb"]))))
    updates = {}
    for frac in d["update_fractions"]:  # P1.11; nested: 1% is a prefix of 5% is a prefix of 10%
        docs = take(iter(held_out), int(frac * base_bytes))
        write_jsonl(update_file(cfg, frac), docs)
        updates[update_file(cfg, frac).name] = {"documents": len(docs), "bytes": _bytes(docs),
                                                "sha256": sha256(update_file(cfg, frac))}
    info = {"slices": manifests, "updates": updates, "update_base": slice_name(d["update_base_mb"])}
    (updates_dir(cfg) / "manifest.json").write_text(json.dumps(updates, indent=2))
    card = data_card(cfg, info)
    (updates_dir(cfg).parent / "DATA_CARD.md").write_text(card)
    if tracked := cfg["paths"].get("tracked_dir"):  # committed copies; artifacts/ itself is never committed
        t = Path(tracked)
        t.mkdir(parents=True, exist_ok=True)
        (t / "DATA_CARD.md").write_text(card)
        for name, m in manifests.items():
            (t / f"manifest_{name}.json").write_text(json.dumps(m, indent=2))
        (t / "manifest_updates.json").write_text(json.dumps(updates, indent=2))
        shutil.copy(normalized_dir(cfg) / "data_info.json", t / "data_info.json")
    return info


def build_corpus(cfg: dict) -> dict:
    d, norm = cfg["data"], normalized_dir(cfg)
    if not (norm / "required_docs.jsonl").exists():
        raise SystemExit(f"{norm}/required_docs.jsonl not found. Run `ragrouter prepare` first.")
    required = read_docs(norm / "required_docs.jsonl")
    filler = read_docs(norm / "hard_negatives.jsonl")
    skip = {doc.title for doc in required + filler}
    wiki = (Doc(f"wiki-{r['id']}", r["title"], r["text"], "wikipedia")
            for r in read_jsonl(raw_dir(cfg) / "wikipedia.jsonl") if r["title"] not in skip)
    held_out = take(wiki, int(max(d["update_fractions"]) * d["update_base_mb"] * MB))  # never enters a slice
    filler += take(wiki, max(d["slices_mb"]) * MB - _bytes(required) - _bytes(filler))
    info = write_corpus(cfg, required, filler, held_out)
    largest = info["slices"][slice_name(max(d["slices_mb"]))]["bytes"]
    if largest < 0.98 * max(d["slices_mb"]) * MB:
        raise SystemExit(f"Not enough Wikipedia in artifacts/raw/ to fill the {max(d['slices_mb'])} MB slice "
                         f"(reached {largest / MB:.1f} MB). Delete raw/wikipedia.jsonl and rerun `ragrouter prepare`.")
    return info


def data_card(cfg: dict, info: dict) -> str:
    """P1.13: short data card, regenerated on every build."""
    d = cfg["data"]
    norm = json.loads((normalized_dir(cfg) / "data_info.json").read_text())
    return "\n".join([
        "# Data card", "",
        "## Sources",
        "- Natural Questions, validation split (single-hop): questions with a short answer; the gold document is "
        f"the answer's Wikipedia page cut to a {d['nq_window_tokens']}-token window around the answer.",
        "- HotpotQA, distractor setting, validation split (multi-hop): gold documents are the supporting "
        "paragraphs; the distractor paragraphs are used as filler.",
        "- MultiHop-RAG (multi-hop): answerable queries; its news corpus is in every slice.",
        f"- Wikipedia dump {d['wikipedia_dump']}: filler articles in dump order, and the E5 update sets.",
        "- Global questions: generated by the LLM with the GraphRAG persona/task/question method, then "
        "reviewed by hand (`gen-global`, `freeze-global`).",
        "- A config whose artefacts come from `python -m tests.make_fixtures` holds synthetic data instead.",
        "- Hugging Face commits downloaded: " + (", ".join(f"{f} at {r[:12]}" for f, r in
                                                       sorted(norm.get("dataset_revisions", {}).items())) or "not recorded"),
        "",
        "## Sampling",
        f"- Seed {cfg.get('seed', 0)}. Samples are shrunk until all gold documents fit {d['gold_budget']:.0%} of "
        "the smallest slice.",
        f"- Router split {d['splits']}, stratified by dataset.",
        f"- Questions per dataset and split: {json.dumps(norm['questions'])}",
        f"- Required (gold) documents: {norm['required_documents']}, {norm['required_mb']} MB.", "",
        "## Slices", "| slice | documents | MB | sha256 |", "|---|---|---|---|",
        *[f"| {n} | {m['documents']} | {m['bytes'] / MB:.2f} | {m['sha256'][:16]}… |" for n, m in info["slices"].items()],
        "", "Each smaller slice is a strict subset of the next.", "",
        f"## Update sets (held out of every slice; sized against the {info['update_base']} slice)",
        *[f"- {n}: {u['documents']} documents, {u['bytes'] / MB:.3f} MB" for n, u in info["updates"].items()], "",
        "## Known gaps",
        "- NQ gold pages are windows, not full articles; the filler may contain other versions of related pages.",
        "- MultiHop-RAG is news, so the corpus is not purely Wikipedia.",
        "- Token counts in manifests are estimates (bytes / 4).",
        "- NQ questions are lowercase with no question mark; HotpotQA and MultiHop-RAG are not.", ""])


# =========================================================================== verify
def check_slices(slices: dict[int, list[Doc]], queries: list[Query]) -> None:
    """P1.6 / P1.7: each smaller slice is a strict subset of the next, and every question's
    gold documents are in every slice (so every question is answerable at every size)."""
    sizes = sorted(slices)
    ids = {mb: {d.doc_id for d in slices[mb]} for mb in sizes}
    for small, big in zip(sizes, sizes[1:]):
        if not ids[small] < ids[big]:
            raise SystemExit(f"slice {small} MB is not a strict subset of slice {big} MB")
    for q in queries:
        if q.qtype == "global":
            continue
        if not q.gold_doc_ids:
            raise SystemExit(f"question {q.qid} has no gold documents")
        missing = [g for g in q.gold_doc_ids if g not in ids[sizes[0]]]
        if missing:
            raise SystemExit(f"gold documents {missing} of question {q.qid} are not in the {sizes[0]} MB slice")


def verify(cfg: dict) -> dict:
    """Re-check the artefacts on disk. Raises SystemExit on the first problem."""
    d = cfg["data"]
    queries = load_queries(cfg)
    if len({q.qid for q in queries}) != len(queries):
        raise SystemExit("a question ID appears more than once")
    if bad := {q.split for q in queries} - {"train", "val", "test"}:
        raise SystemExit(f"unknown splits {bad}")

    slices = {}
    for mb in sorted(d["slices_mb"]):
        path = slice_file(cfg, slice_name(mb))
        m = json.loads((path.parent / "manifest.json").read_text())
        if sha256(path) != m["sha256"]:
            raise SystemExit(f"{path} does not match the checksum in its manifest")
        slices[mb] = read_docs(path)
        if len({doc.doc_id for doc in slices[mb]}) != len(slices[mb]):
            raise SystemExit(f"{path} contains a document ID twice")
    check_slices(slices, queries)

    in_slices = {doc.doc_id for docs in slices.values() for doc in docs}
    previous: list[str] = []
    for frac in sorted(d["update_fractions"]):
        ids = [doc.doc_id for doc in read_docs(update_file(cfg, frac))]
        if not ids:
            raise SystemExit(f"{update_file(cfg, frac)} is empty")
        if in_slices & set(ids):
            raise SystemExit(f"{update_file(cfg, frac)} overlaps a corpus slice")
        if ids[: len(previous)] != previous:
            raise SystemExit(f"{update_file(cfg, frac)} does not extend the smaller update set")
        previous = ids

    workloads = 0
    for name in d["workloads"]:
        if workload_file(cfg, name).exists():
            workloads += 1
            if {r["split"] for r in read_jsonl(workload_file(cfg, name))} - {"test"}:
                raise SystemExit(f"workload {name} contains questions outside the test split")
    by_type: dict[str, int] = {}
    for q in queries:
        by_type[q.qtype] = by_type.get(q.qtype, 0) + 1
    return {"ok": True, "questions": by_type, "slices": {slice_name(mb): len(docs) for mb, docs in slices.items()},
            "update_sets": len(d["update_fractions"]), "workloads_checked": workloads}
