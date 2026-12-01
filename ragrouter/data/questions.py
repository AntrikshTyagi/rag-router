"""LLM-generated question sets: global questions (P1.9, P1.10) and E5 update questions (P1.11)."""
from __future__ import annotations

import random
import re

from ..config import slice_name
from ..types import Query
from ..config import normalized_dir, raw_dir, workloads_dir
from .io import (assign_splits, load_queries, load_slice, load_update, queries_file, read_jsonl,
                 update_questions_file, write_jsonl)

PERSONAS = """Below are titles and excerpts sampled from a document collection.

{excerpts}

List {n} different kinds of people who would want to understand this collection as a whole
(for example an analyst, a journalist, a student). One per line: a short description only."""

TASKS = """A user of a document collection: {persona}

The collection looks like this:
{excerpts}

List {n} tasks this person would want to accomplish using the WHOLE collection. One per line."""

QUESTIONS = """User: {persona}
Task: {task}

The collection looks like this:
{excerpts}

Write {n} questions this user would ask for this task. Each question must need an understanding
of the entire collection (themes, trends, recurring patterns, comparisons across many documents)
and must NOT be answerable from any single document. Do not mention "the excerpts".
One question per line, nothing else."""

# Round 2 (2026-11-30): the first round sampled 25 random excerpts from the whole mixed corpus for
# every prompt, so many questions forced unrelated documents together or centred on one obscure
# person. Here every prompt sees excerpts from ONE news category, the same set from persona to question.
TOPIC_QUESTIONS = """You are writing evaluation questions for a collection of news articles about {topic}.
Here are excerpts from {n_docs} of its {topic} articles:

{excerpts}

A user of this collection: {persona}

Write {n} questions this user would ask about the {topic} coverage as a whole. Rules:
- Each question needs many articles to answer well: themes, trends, recurring patterns, comparisons.
- It must NOT be answerable from any single article.
- Stay on {topic}. Do not combine unrelated subjects in one question.
- Do not build a question around one named person, product or event unless several excerpts above
  mention it.
- One sentence, under 40 words. Do not mention "the excerpts" or "the collection".
One question per line, nothing else."""

TOPIC_PERSONAS = """Here are excerpts from news articles about {topic}:

{excerpts}

List {n} different kinds of people who would want to understand this {topic} news coverage as a
whole (for example an analyst, a journalist, a student). One per line: a short description only."""

UPDATE_QUESTION = """Document title: {title}

{text}

Write one factual question that can be answered ONLY from this document, and its answer
(a few words). The question must name its subject explicitly. Reply in exactly this form:
Q: <question>
A: <answer>"""


def _lines(text: str) -> list[str]:
    out = [re.sub(r"^\s*(?:[-*•]|\d+[.)])\s*", "", line).strip() for line in text.splitlines()]
    return [line for line in out if len(line.split()) >= 2]


async def generate_global(cfg: dict, llm, personas: int = 5, tasks: int = 5, per_task: int = 5) -> int:
    """GraphRAG's method (Edge et al. 2024): personas -> tasks per persona -> questions per task.
    Writes candidates to artifacts/normalized/global_candidates.txt for the hand review in P1.10.
    Generated from the smallest slice, which every larger slice contains."""
    docs = load_slice(cfg, slice_name(min(cfg["data"]["slices_mb"])))
    rng = random.Random(cfg.get("seed", 0))

    def excerpts(k=25):
        return "\n".join(f"- {d.title}: {d.text[:250]}" for d in rng.sample(docs, min(k, len(docs))))

    async def ask(prompt, n):
        qg = cfg.get("question_gen") or {}
        text = await llm.chat([{"role": "user", "content": prompt}], max_tokens=qg.get("max_tokens", 500),
                              temperature=qg.get("temperature", 0.7))
        return _lines(text)[:n]

    questions: list[str] = []
    for persona in await ask(PERSONAS.format(excerpts=excerpts(), n=personas), personas):
        for task in await ask(TASKS.format(persona=persona, excerpts=excerpts(), n=tasks), tasks):
            for q in await ask(QUESTIONS.format(persona=persona, task=task, excerpts=excerpts(), n=per_task),
                               per_task):
                if q.endswith("?") and q not in questions:
                    questions.append(q)
    path = normalized_dir(cfg) / "global_candidates.txt"
    path.write_text("# Review by hand (P1.10): delete any question one document could answer.\n"
                    "# Then run `ragrouter freeze-global`. Lines starting with # are ignored.\n"
                    + "\n".join(questions) + "\n")
    print(f"wrote {len(questions)} candidates to {path}")
    return len(questions)


def freeze_global(cfg: dict) -> int:
    """Take the reviewed candidates, keep data.n_global of them, assign splits, and add them to
    queries.jsonl. Rebuilds the E4 workloads, which need the global questions."""
    path = normalized_dir(cfg) / "global_candidates.txt"
    lines = [l.strip() for l in path.read_text().splitlines() if l.strip() and not l.startswith("#")]
    random.Random(cfg.get("seed", 0)).shuffle(lines)
    new = [Query(f"global-{i}", q, [], "global", "global") for i, q in enumerate(lines[: cfg["data"]["n_global"]])]
    assign_splits(new, cfg["data"]["splits"], cfg.get("seed", 0))
    write_jsonl(queries_file(cfg), [q for q in load_queries(cfg) if q.qtype != "global"] + new)
    for f in workloads_dir(cfg).glob("*.jsonl"):
        f.rename(f.with_suffix(".jsonl.old"))  # rebuilt on next use, now with global questions
    return len(new)


def multihop_categories(cfg: dict) -> dict[str, str]:
    """MultiHop-RAG article title -> news category (business, sports, technology, ...)."""
    path = raw_dir(cfg) / "multihop_rag_corpus.jsonl"
    return {r["title"]: r.get("category") or "news" for r in read_jsonl(path)}


async def generate_global_topics(cfg: dict, llm, personas: int = 3, per_persona: int = 6,
                                 min_docs: int = 30, k: int = 25) -> int:
    """Round 2 of the global questions: per MultiHop-RAG news category with at least `min_docs`
    articles in the smallest slice, personas and questions from that category's excerpts only.
    Writes artifacts/normalized/global_candidates_topics.txt for the hand review (P1.10)."""
    docs = load_slice(cfg, slice_name(min(cfg["data"]["slices_mb"])))
    cat = multihop_categories(cfg)
    by_topic: dict[str, list] = {}
    for d in docs:
        if d.source == "multihop_rag":
            by_topic.setdefault(cat.get(d.title, "news"), []).append(d)
    rng = random.Random(cfg.get("seed", 0))
    qg = cfg.get("question_gen") or {}

    async def ask(prompt, n):
        text = await llm.chat([{"role": "user", "content": prompt}], max_tokens=qg.get("max_tokens", 500),
                              temperature=qg.get("temperature", 0.7))
        return _lines(text)[:n]

    out: list[str] = []
    for topic, group in sorted(by_topic.items()):
        print(f"  {topic}: {len(group)} articles", flush=True)
        if len(group) < min_docs:
            continue
        ex = "\n".join(f"- {d.title}: {d.text[:300]}" for d in rng.sample(group, min(k, len(group))))
        out.append(f"# ---- {topic} ({len(group)} articles in the smallest slice)")
        for persona in await ask(TOPIC_PERSONAS.format(topic=topic, excerpts=ex, n=personas), personas):
            prompt = TOPIC_QUESTIONS.format(topic=topic, n_docs=min(k, len(group)), excerpts=ex,
                                            persona=persona, n=per_persona)
            for q in await ask(prompt, per_persona):
                if q.endswith("?") and q not in out:
                    out.append(q)
    path = normalized_dir(cfg) / "global_candidates_topics.txt"
    path.write_text("# Round 2 candidates, by news category. Review by hand (P1.10); then copy the\n"
                    "# keepers into global_candidates.txt and run `ragrouter freeze-global`.\n"
                    + "\n".join(out) + "\n")
    n = sum(1 for line in out if not line.startswith("#"))
    print(f"wrote {n} candidates to {path}")
    return n


async def generate_update_questions(cfg: dict, llm) -> int:
    """A few questions answerable only from the E5 update documents, to confirm an updated
    index can use them. Drawn from the smallest update set so they apply to every update size."""
    d = cfg["data"]
    docs = load_update(cfg, min(d["update_fractions"]))
    rng = random.Random(cfg.get("seed", 0))
    out = []
    for doc in rng.sample(docs, min(len(docs), 2 * d["n_update_questions"])):
        text = await llm.chat([{"role": "user", "content": UPDATE_QUESTION.format(title=doc.title, text=doc.text[:3000])}],
                              max_tokens=(cfg.get("question_gen") or {}).get("update_max_tokens", 120))
        m = re.search(r"Q:\s*(.+?)\s*\nA:\s*(.+)", text)
        if m and m.group(1).endswith("?"):
            out.append(Query(f"upd-{len(out)}", m.group(1), [m.group(2).strip().rstrip(".")], "single", "update",
                             gold_doc_ids=[doc.doc_id]))
        if len(out) >= d["n_update_questions"]:
            break
    write_jsonl(update_questions_file(cfg), out)
    return len(out)
