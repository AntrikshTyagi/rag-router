"""Synthetic fixtures: a small made-up corpus and question set, written in the same layout
and formats as the real data, so the walking skeleton and the tests can run without
downloading anything.

The documents state simple facts about invented people and organisations, so a real model
can answer the questions from them:
  single-hop  one fact from one document           ("in what year was X born")
  multi-hop   two documents must be combined        ("In which city is the organisation
                                                      where X worked headquartered?")
  global      about the collection as a whole, no gold answer

Slice names keep the config's sizes ("1MB", "10MB") but fixture slices are far smaller:
`data.fixture_bytes_per_mb` bytes stand in for each megabyte.

    python -m tests.make_fixtures            # toy fixtures for configs/toy.yaml
"""
from __future__ import annotations

import random

from ..types import Doc, Query
from .io import assign_splits, update_questions_file, write_jsonl
from .prepare import take, write_corpus, write_normalized

FIRST = ["Ada", "Boris", "Chidi", "Dana", "Elif", "Farid", "Greta", "Hugo", "Ines", "Jonas", "Keiko", "Luca",
         "Mira", "Nadim", "Oona", "Pavel", "Quinn", "Rosa", "Sven", "Tariq", "Uma", "Viktor", "Wanda", "Xavi",
         "Yara", "Zoran", "Anouk", "Bashir", "Carys", "Dmitri"]
LAST = ["Novak", "Okafor", "Lindqvist", "Marchetti", "Tanaka", "Haddad", "Brennan", "Kowalski", "Duarte", "Singh",
        "Voss", "Abara", "Castell", "Ferro", "Ilves", "Moreau", "Nakata", "Oyelaran", "Petrov", "Quist",
        "Rahimi", "Stavros", "Toivonen", "Ueda", "Varga", "Wolde", "Ximenes", "Yilmaz", "Zielinski", "Ardent"]
CITIES = ["Lakeview", "Port Ashby", "Greymoor", "Saltford", "Elmhurst", "Brackenridge", "Tarnby", "Coldwater",
          "Maplewick", "Dunmore", "Halvergate", "Oakhaven", "Riverton", "Stonebridge", "Thornfield", "Whitcombe"]
PROFESSIONS = ["chemist", "architect", "cartographer", "linguist", "botanist", "engineer", "economist",
               "geologist", "composer", "statistician"]
ORG_A = ["Borealis", "Calder", "Meridian", "Halcyon", "Juniper", "Kestrel", "Lumen", "Northgate", "Orrery",
         "Pinnacle", "Quarry", "Rookwood"]
ORG_B = ["Labs", "Institute", "Works", "Press", "Foundry", "Collective", "Observatory", "Archive"]
FIELDS = ["materials research", "urban planning", "map making", "language documentation", "plant science",
          "bridge design", "trade statistics", "mineral surveys"]
GLOBAL_TEMPLATES = [
    "What are the main themes across the collection regarding {t}?",
    "Summarize the overall trends in {t} across the corpus.",
    "What recurring patterns in {t} appear across the documents?",
    "Which {t} are most common overall in this collection?",
    "How do {t} vary across the collection as a whole?",
    "What does the collection in general suggest about {t}?",
    "Give an overview of {t} across all the documents.",
    "Broadly, what common patterns link {t} in this corpus?",
    "Across the dataset, what are the most important trends in {t}?",
    "What overall picture of {t} emerges from the collection?",
]
GLOBAL_TOPICS = ["professions", "birthplaces", "employers", "founding years", "headquarters cities",
                 "birth decades", "organisations", "careers", "research fields", "home cities"]


def _world(rng: random.Random, n_people: int, n_orgs: int):
    org_names = rng.sample([f"{a} {b}" for a in ORG_A for b in ORG_B], n_orgs)
    orgs = [{"id": f"org{i}", "name": n, "year": rng.randint(1850, 1990), "city": rng.choice(CITIES),
             "field": rng.choice(FIELDS)} for i, n in enumerate(org_names)]
    names = rng.sample([f"{f} {l}" for f in FIRST for l in LAST], n_people)
    people = [{"id": f"per{i}", "name": n, "year": rng.randint(1900, 1995), "city": rng.choice(CITIES),
               "profession": rng.choice(PROFESSIONS), "org": rng.choice(orgs)} for i, n in enumerate(names)]
    return people, orgs


def _person_doc(p: dict, doc_id: str | None = None) -> Doc:
    article = "an" if p["profession"][0] in "aeiou" else "a"
    return Doc(doc_id or p["id"], p["name"],
               f"{p['name']} was born in {p['year']} in {p['city']}. {p['name']} worked as {article} "
               f"{p['profession']} at {p['org']['name']}.", "fixture")


def _org_doc(o: dict) -> Doc:
    return Doc(o["id"], o["name"], f"{o['name']} was founded in {o['year']}. Its headquarters are in {o['city']}. "
                                   f"{o['name']} is known for its work in {o['field']}.", "fixture")


def _single(p: dict, gold: str) -> list[tuple[str, str, list[str]]]:
    return [(f"in what year was {p['name'].lower()} born", str(p["year"]), [gold]),
            (f"where was {p['name'].lower()} born", p["city"], [gold]),
            (f"what was the profession of {p['name'].lower()}", p["profession"], [gold])]


def make_fixtures(cfg: dict, n_people: int = 16, n_orgs: int = 6, n_single: int = 12, n_multi: int = 12,
                  n_global: int = 4, n_filler: int | None = None) -> dict:
    d, seed = cfg["data"], cfg.get("seed", 0)
    rng = random.Random(seed)
    per_mb = d.get("fixture_bytes_per_mb", 6000)
    people, orgs = _world(rng, n_people + 40, n_orgs)
    core, extra = people[:n_people], people[n_people:]  # `extra` people are the E5 update pool

    single = [x for p in core for x in _single(p, p["id"])]
    single += [(f"in what year was {o['name'].lower()} founded", str(o["year"]), [o["id"]]) for o in orgs]
    multi = []
    for p in core:
        o = p["org"]
        multi.append((f"In which city is the organisation where {p['name']} worked headquartered?", o["city"], [p["id"], o["id"]]))
        multi.append((f"In what year was the employer of {p['name']} founded?", str(o["year"]), [p["id"], o["id"]]))
        other = rng.choice([x for x in core if x is not p and x["year"] != p["year"]])
        multi.append((f"Who was born earlier, {p['name']} or {other['name']}?",
                      p["name"] if p["year"] < other["year"] else other["name"], [p["id"], other["id"]]))
        other = rng.choice([x for x in core if x is not p])
        multi.append((f"Were {p['name']} and {other['name']} both born in the same city?",
                      "yes" if p["city"] == other["city"] else "no", [p["id"], other["id"]]))
    glob = [t.format(t=topic) for t in GLOBAL_TEMPLATES for topic in GLOBAL_TOPICS]
    for name, pool, n in (("single", single, n_single), ("multi", multi, n_multi), ("global", glob, n_global)):
        if n > len(pool):
            raise SystemExit(f"fixtures can make at most {len(pool)} {name} questions with these sizes; asked for {n}")

    queries = [Query(f"fs{i}", q, [a], "single", "fixture_single", gold_doc_ids=g)
               for i, (q, a, g) in enumerate(rng.sample(single, n_single))]
    queries += [Query(f"fm{i}", q, [a], "multi", "fixture_multi", gold_doc_ids=g)
                for i, (q, a, g) in enumerate(rng.sample(multi, n_multi))]
    queries += [Query(f"fg{i}", q, [], "global", "global") for i, q in enumerate(rng.sample(glob, n_global))]
    assign_splits(queries, d["splits"], seed)

    required = [_person_doc(p) for p in core] + [_org_doc(o) for o in orgs]
    need = sum(doc.nbytes for doc in required)
    if need > d["gold_budget"] * min(d["slices_mb"]) * per_mb:
        raise SystemExit(f"fixture documents ({need} bytes) do not fit the smallest slice; "
                         "lower the fixture sizes or raise data.fixture_bytes_per_mb")
    if n_filler is None:
        n_filler = int(1.2 * max(d["slices_mb"]) * per_mb / 110) + 5
    filler = [Doc(f"fill{i}", f"Town record {i}", f"Record {i} describes the parish registers of {rng.choice(CITIES)} "
                                                 f"for the year {rng.randint(1700, 1899)}.", "fixture")
              for i in range(n_filler)]
    held_out = [_person_doc(p, f"upd{i}") for i, p in enumerate(extra)]

    info = write_normalized(cfg, queries, required, [], {"fixtures": True})
    info.update(write_corpus(cfg, required, filler, held_out, bytes_per_mb=per_mb))

    # Update questions (P1.11): answerable only from documents in the smallest update set.
    from .io import load_update

    smallest = {doc.doc_id for doc in load_update(cfg, min(d["update_fractions"]))}
    upd = [(q, a, [f"upd{i}"]) for i, p in enumerate(extra) if f"upd{i}" in smallest for q, a, _ in _single(p, "")]
    write_jsonl(update_questions_file(cfg),
                [Query(f"fu{i}", q, [a], "single", "update", gold_doc_ids=g)
                 for i, (q, a, g) in enumerate(upd[: d["n_update_questions"]])])
    return info
