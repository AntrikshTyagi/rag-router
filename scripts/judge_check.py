"""Check the judge before E3: endpoint, model name and one real judge call.

Local judge (v2 default, gpt-oss-20b): run it inside a judge job, as the phase `judgecheck`.

    python scripts/judge_check.py            # uses configs/base.yaml
    python scripts/judge_check.py --list     # also lists the models the key can use
    python scripts/judge_check.py --model gemini-3.5-flash-lite --effort minimal   # try another

Prints no part of the API key. Exit code 0 means E3 can judge with this config.
"""
from __future__ import annotations

import argparse
import asyncio
import sys
import time

from ragrouter.config import load_config
from ragrouter.eval import judge as J
from ragrouter.serving.llm import LLM, llm_kwargs

QUESTION = "What are the main themes in recent technology news coverage?"
A = "Technology coverage focuses on AI."
B = ("Coverage centres on three themes: rapid AI product launches and the competition between large "
     "firms; regulation and antitrust actions in the US and EU; and consumer hardware, where new phones "
     "and wearables are judged on battery life and price. Several outlets also discuss layoffs and their "
     "effect on startups.")


async def main(cfg_path: str, list_models: bool, model: str | None, effort: str | None) -> int:
    cfg = load_config(cfg_path)
    kw = llm_kwargs(cfg, "judge")
    if model:
        kw["model"] = model
    if effort:
        kw["extra_body"] = {**(kw.get("extra_body") or {}), "reasoning_effort": effort}
    max_tokens = (cfg.get("judge") or {}).get("max_tokens", 200)
    print(f"settings {kw.get('extra_body')}, max_tokens {max_tokens}")
    key = f"set ({len(kw['api_key'])} characters)" if kw["api_key"] not in ("", "EMPTY") else "none (local server)"
    print(f"endpoint {kw['base_url']}\nmodel    {kw['model']}\nkey      {key}")
    llm = LLM(**kw)
    if list_models:
        names = sorted([m.id async for m in llm.client.models.list()])
        print("models:", *[n for n in names if "gemini" in n] or names, sep="\n  ")
    else:
        names = [m.id async for m in llm.client.models.list()]
    if "localhost" in kw["base_url"] or "127.0.0.1" in kw["base_url"]:
        print(f"served: {names}")
        if kw["model"] not in names:
            print("FAILED: the local server does not serve the judge model (start a judge job)")
            return 2
    t0 = time.time()
    try:
        raw = await llm.chat([{"role": "user", "content": "Reply with the single word OK."}], max_tokens=max_tokens)
    except Exception as exc:
        print(f"FAILED: {type(exc).__name__}: {str(exc)[:600]}")
        return 2
    print(f"plain call: {raw.strip()!r} in {time.time() - t0:.1f} s, tokens so far {llm.total}")
    t0 = time.time()
    v = await J.judge_pair(llm, QUESTION, A, B, max_tokens)
    print(f"judge_pair in {time.time() - t0:.1f} s, tokens {llm.total}")
    for c, r in v.items():
        print(f"  {c:18s} {r['winner']:4s} {r['reason'][:100]}")
    ok = J.overall(v) == "b"
    print("OK: the judge prefers the detailed answer" if ok else
          "WARNING: expected the detailed answer (b) to win; check the replies above before running E3")
    return 0 if ok else 1


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/base.yaml")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--model", help="try another model (configs/base.yaml is not changed)")
    ap.add_argument("--effort", help="reasoning_effort to send, e.g. none, minimal, low")
    a = ap.parse_args()
    sys.exit(asyncio.run(main(a.config, a.list, a.model, a.effort)))
