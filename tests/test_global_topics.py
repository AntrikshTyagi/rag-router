"""Round 2 of the global questions: every prompt sees one news category only."""
import asyncio

from ragrouter.data import questions as Q
from ragrouter.types import Doc


def test_prompts_stay_within_one_category(monkeypatch, tmp_path):
    docs = ([Doc(f"s{i}", f"Sports story {i}", "match report", "multihop_rag") for i in range(40)]
            + [Doc(f"t{i}", f"Tech story {i}", "chip launch", "multihop_rag") for i in range(40)]
            + [Doc(f"h{i}", f"Health story {i}", "trial result", "multihop_rag") for i in range(5)]
            + [Doc(f"w{i}", f"Wiki {i}", "an article", "wikipedia") for i in range(50)])
    cats = {d.title: d.title.split()[0].lower() for d in docs if d.source == "multihop_rag"}
    monkeypatch.setattr(Q, "load_slice", lambda cfg, name: docs)
    monkeypatch.setattr(Q, "multihop_categories", lambda cfg: cats)
    monkeypatch.setattr(Q, "normalized_dir", lambda cfg: tmp_path)
    prompts = []

    class LLM:
        async def chat(self, messages, **kw):
            p = messages[0]["content"]
            prompts.append(p)
            if "kinds of people" in p:
                return "an analyst\na fan\na reporter"
            return "\n".join(f"What trend {i} appears across the coverage?" for i in range(6))

    cfg = {"data": {"slices_mb": [10]}, "seed": 0}
    n = asyncio.run(Q.generate_global_topics(cfg, LLM()))
    for p in prompts:
        sports, tech = "Sports story" in p, "Tech story" in p
        assert sports != tech  # exactly one category per prompt
        assert "Wiki" not in p and "Health story" not in p  # no Wikipedia; health has < 30 articles
    text = (tmp_path / "global_candidates_topics.txt").read_text()
    assert "# ---- sports" in text and "# ---- technology" not in text and "# ---- tech" in text
    assert n == 6  # duplicates across personas and topics are dropped
