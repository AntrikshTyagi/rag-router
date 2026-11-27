"""Cost model (P0.8): one rule that turns work into dollars, the same way for both pipelines.

1. Query cost is token based:

       cost = prompt_tokens / 1000 * usd_per_1k_prompt_tokens
            + completion_tokens / 1000 * usd_per_1k_completion_tokens

   Wall-clock time is not used: vLLM batches concurrent requests, so one query's elapsed
   time overstates the GPU it used.

2. Indexing cost is GPU-seconds times the hourly price, because indexing has the GPU to
   itself. The vector build runs the embedder on CPU, so its GPU cost is zero; its wall
   time is reported next to it.

Calibration: the two token rates stay empty in the config until the vLLM throughput
benchmark (P4.2, `ragrouter bench-llm`). `rates_from_throughput` converts the GPU's hourly
price and the measured tokens per second into dollars per 1,000 tokens. Until then query
cost is None and only token counts are reported.
"""
from __future__ import annotations


def rates_from_throughput(gpu_usd_per_hour: float, prompt_tokens_per_s: float,
                          completion_tokens_per_s: float) -> dict:
    """Dollars per 1,000 tokens, given how many tokens per second the GPU processes.
    Measure the prompt rate on a prompt-heavy load and the completion rate on an
    output-heavy load, both at the same number of parallel requests, and cite that number."""
    per_second = gpu_usd_per_hour / 3600
    return {"usd_per_1k_prompt_tokens": 1000 * per_second / prompt_tokens_per_s,
            "usd_per_1k_completion_tokens": 1000 * per_second / completion_tokens_per_s}


def calibrated(cost_cfg: dict) -> bool:
    return cost_cfg.get("usd_per_1k_prompt_tokens") is not None and cost_cfg.get("usd_per_1k_completion_tokens") is not None


def query_cost(prompt_tokens: int, completion_tokens: int, cost_cfg: dict) -> float | None:
    """Dollars for one query's tokens, over all of its LLM calls. None until the rates are set."""
    if not calibrated(cost_cfg):
        return None
    return (prompt_tokens / 1000 * cost_cfg["usd_per_1k_prompt_tokens"]
            + completion_tokens / 1000 * cost_cfg["usd_per_1k_completion_tokens"])


def log_cost(log, cost_cfg: dict) -> float | None:
    """Cost of one QueryLog record."""
    return query_cost(log.prompt_tokens, log.completion_tokens, cost_cfg)


def indexing_cost(gpu_seconds: float, cost_cfg: dict) -> float:
    return gpu_seconds * cost_cfg["gpu_usd_per_hour"] / 3600
