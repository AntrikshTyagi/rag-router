"""Raw vLLM throughput (P4.2), and the token rates the cost model needs (P0.8).

At each number of parallel requests three loads are timed:
  prompt-heavy   long prompts, one output token  -> prompt tokens per second
  output-heavy   short prompts, long outputs     -> completion tokens per second
  mixed          a RAG-like request              -> requests per second

The cost model's two rates come from the prompt-heavy and output-heavy numbers at
`cost.calibration_parallel` parallel requests, through `rates_from_throughput`.
"""
from __future__ import annotations

import asyncio
import time

from ..cost import rates_from_throughput
from ..types import Usage

LONG = "lorem ipsum dolor sit amet " * 1200
MIXED = "Summarise the following text in about 100 words.\n\n" + "The quick brown fox jumps over the lazy dog. " * 150


async def _load(llm, parallel: int, per_client: int, prompt: str, max_tokens: int) -> tuple[Usage, float]:
    usage, t0 = Usage(), time.perf_counter()

    async def client():
        for _ in range(per_client):
            await llm.chat([{"role": "user", "content": prompt}], usage=usage, max_tokens=max_tokens)

    await asyncio.gather(*(client() for _ in range(parallel)))
    return usage, time.perf_counter() - t0


async def bench(llm, cost_cfg: dict, levels=(1, 8, 32, 64), per_client: int = 3) -> dict:
    await llm.chat([{"role": "user", "content": "hi"}], max_tokens=2)  # warm-up
    levels = sorted(set(levels) | {cost_cfg["calibration_parallel"]})
    rows = []
    for c in levels:
        u, wall = await _load(llm, c, per_client, LONG + "\nReply with: ok", 1)
        prompt_tps = u.prompt / wall
        u, wall = await _load(llm, c, per_client, "Count upwards from 1, separated by spaces.", 200)
        completion_tps = u.completion / wall
        u, wall = await _load(llm, c, per_client, MIXED, 150)
        rows.append({"parallel_requests": c, "prompt_tokens_per_s": prompt_tps,
                     "completion_tokens_per_s": completion_tps, "mixed_requests_per_s": u.calls / wall})
        print(f"  {c:>3} parallel: {prompt_tps:9.0f} prompt tok/s  {completion_tps:7.0f} completion tok/s  "
              f"{rows[-1]['mixed_requests_per_s']:6.2f} mixed req/s", flush=True)
    at = next(r for r in rows if r["parallel_requests"] == cost_cfg["calibration_parallel"])
    rates = rates_from_throughput(cost_cfg["gpu_usd_per_hour"], at["prompt_tokens_per_s"], at["completion_tokens_per_s"])
    return {"throughput": rows, "calibration_parallel": cost_cfg["calibration_parallel"],
            "gpu_usd_per_hour": cost_cfg["gpu_usd_per_hour"], "cost": rates}
