"""P0.2 check: send one LightRAG entity-extraction prompt to the shared vLLM server.

Confirms the "done when" of P0.2: an extraction prompt fits the server's window, comes back
without a <think> block, finishes normally (not cut off at the output cap), and contains
entity and relation records in LightRAG's format.

    python scripts/check_extraction.py                # uses configs/base.yaml
    python scripts/check_extraction.py --config configs/toy.yaml

Needs only `pip install lightrag-hku openai pyyaml`, not the whole project, so it can run in
a small environment on the GPU server. Exit code 0 = every check passed.
"""
from __future__ import annotations

import argparse
import collections
import sys

import yaml

TEXT = (
    "Marie Curie was a Polish-born physicist and chemist who worked in Paris. In 1903 she "
    "shared the Nobel Prize in Physics with Pierre Curie and Henri Becquerel for their research "
    "on radioactivity. In 1911 she won the Nobel Prize in Chemistry for discovering polonium and "
    "radium. She founded the Radium Institute in Paris, which later became the Curie Institute."
)


def fill(template: str, values: dict) -> str:
    """str.format, with any placeholder this LightRAG version adds left empty."""
    return template.format_map(collections.defaultdict(str, values))


def build_messages(prompts: dict, text: str) -> tuple[list[dict], dict]:
    """LightRAG's own extraction prompt, filled the way LightRAG fills it.
    API: prompt names are from lightrag-hku 1.4.x, with a fallback for older releases."""
    values = {
        "tuple_delimiter": prompts.get("DEFAULT_TUPLE_DELIMITER", "<|#|>"),
        "completion_delimiter": prompts.get("DEFAULT_COMPLETION_DELIMITER", "<|COMPLETE|>"),
        "record_delimiter": prompts.get("DEFAULT_RECORD_DELIMITER", "##"),
        "entity_types": ", ".join(prompts.get("DEFAULT_ENTITY_TYPES") or
                                  ["person", "organization", "location", "event", "concept"]),
        "language": prompts.get("DEFAULT_LANGUAGE", "English"),
        "input_text": text,
    }
    examples = prompts.get("entity_extraction_examples", "")
    if isinstance(examples, (list, tuple)):
        examples = "\n".join(examples)
    values["examples"] = fill(examples, values)
    if "entity_extraction_system_prompt" in prompts:
        messages = [{"role": "system", "content": fill(prompts["entity_extraction_system_prompt"], values)},
                    {"role": "user", "content": fill(prompts["entity_extraction_user_prompt"], values)}]
    else:
        messages = [{"role": "user", "content": fill(prompts["entity_extraction"], values)}]
    return messages, values


def records(output: str, kind: str, delimiter: str) -> list[str]:
    """Lines that start a record of `kind` ("entity" or "relation"/"relationship")."""
    starts = tuple(f"{k}{delimiter}" for k in kind.split("|")) + tuple(f'("{k}"' for k in kind.split("|"))
    return [line for line in output.splitlines() if line.strip().lower().startswith(starts)]


def main(argv: list[str] | None = None, prompts: dict | None = None, client=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default="configs/base.yaml")
    args = ap.parse_args(argv)
    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    llm, g, graph = cfg["llm"], cfg["generation"], cfg["graph"]
    window, cap = llm.get("max_model_len", 16384), graph.get("llm_max_tokens", 3000)

    if prompts is None:
        from lightrag.prompt import PROMPTS as prompts  # API: lightrag-hku 1.4.x
    messages, values = build_messages(prompts, TEXT)
    if client is None:
        from openai import OpenAI

        client = OpenAI(base_url=llm["base_url"], api_key=llm.get("api_key", "EMPTY"))
    extra = {"chat_template_kwargs": g["chat_template_kwargs"]} if g.get("chat_template_kwargs") else None
    resp = client.chat.completions.create(
        model=llm["model"], messages=messages, max_tokens=cap, seed=cfg.get("seed", 0),
        temperature=g["temperature"], top_p=g.get("top_p", 1.0),
        presence_penalty=g.get("presence_penalty", 0.0), extra_body=extra)

    choice, usage = resp.choices[0], resp.usage
    out = choice.message.content or ""
    d = values["tuple_delimiter"]
    entities, relations = records(out, "entity", d), records(out, "relation|relationship", d)
    # A gleaning pass resends the prompt plus this answer, then asks for more output.
    gleaning = usage.prompt_tokens + usage.completion_tokens + 200 + cap

    print("---- model output (first 30 lines) ----")
    print("\n".join(out.splitlines()[:30]))
    print("---- numbers ----")
    print(f"prompt tokens {usage.prompt_tokens}, completion tokens {usage.completion_tokens}, "
          f"finish reason {choice.finish_reason}")
    print(f"entities {len(entities)}, relations {len(relations)}")
    print(f"worst case first pass {usage.prompt_tokens + cap} and gleaning pass about {gleaning} "
          f"tokens, against a {window}-token window")

    checks = {
        "no <think> block": "<think>" not in out,
        "finished normally (not cut off at llm_max_tokens)": choice.finish_reason == "stop",
        "at least 3 entities": len(entities) >= 3,
        "at least 1 relation": len(relations) >= 1,
        "completion delimiter present": values["completion_delimiter"] in out,
        "first pass fits the window": usage.prompt_tokens + cap <= window,
        "gleaning pass fits the window": gleaning <= window,
    }
    print("---- checks ----")
    for name, ok in checks.items():
        print(f"{'PASS' if ok else 'FAIL'}  {name}")
    return 0 if all(checks.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
