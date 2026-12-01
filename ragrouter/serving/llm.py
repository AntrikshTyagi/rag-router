"""Client for the one shared vLLM server (OpenAI-compatible endpoint).

Every LLM call in the system goes through `LLM.chat`: answer generation,
LightRAG's extraction and keyword calls, question generation and the judge.
Token counts are the server's own `usage` numbers. Attribution is explicit:
pass `usage=` and the call is added to it as well as to the client-wide total.
"""
from __future__ import annotations

import asyncio
import os
import random
import re

from ..types import Usage


class LLM:
    def __init__(self, base_url: str, model: str, api_key: str = "EMPTY", temperature: float = 0.0,
                 timeout_s: float = 600.0, seed: int | None = 0, top_p: float | None = 1.0,
                 presence_penalty: float | None = 0.0, chat_template_kwargs: dict | None = None,
                 extra_body: dict | None = None, max_retries: int = 2):
        from openai import AsyncOpenAI

        self.model, self.temperature, self.seed = model, temperature, seed
        self.top_p, self.presence_penalty = top_p, presence_penalty
        # vLLM-specific: passed to the model's chat template. For Qwen3 this carries
        # enable_thinking=False, without which every reply starts with a <think> block.
        body = dict(extra_body or {})
        if chat_template_kwargs:
            body["chat_template_kwargs"] = dict(chat_template_kwargs)
        self.extra_body = body or None
        self.client = AsyncOpenAI(base_url=base_url, api_key=api_key, timeout=timeout_s, max_retries=max_retries)
        self.total = Usage()

    def request_kwargs(self, messages: list[dict], max_tokens: int, temperature: float | None = None) -> dict:
        """Every sampling setting is sent explicitly, so nothing falls back to server defaults."""
        kw = dict(model=self.model, messages=messages, max_tokens=max_tokens, seed=self.seed,
                  temperature=self.temperature if temperature is None else temperature,
                  top_p=self.top_p, presence_penalty=self.presence_penalty)
        kw = {k: v for k, v in kw.items() if v is not None}  # a dropped setting (judge.drop_params) is not sent
        if self.extra_body:
            kw["extra_body"] = self.extra_body
        return kw

    async def chat(self, messages: list[dict], *, usage: Usage | None = None, max_tokens: int = 256,
                   temperature: float | None = None) -> str:
        resp = await self.client.chat.completions.create(**self.request_kwargs(messages, max_tokens, temperature))
        p, c = (resp.usage.prompt_tokens, resp.usage.completion_tokens) if resp.usage else (0, 0)
        self.total.add(p, c)
        if usage is not None:
            usage.add(p, c)
        return resp.choices[0].message.content or ""


class FakeLLM:
    """Offline stand-in for the mock config. One 'token' per whitespace word; generation time
    grows with the prompt and is serialised through a small semaphore, like one saturating GPU.
    Gives the gold answer exactly when the mock pipeline's context carries its 'correct' marker."""

    model = "fake"

    def __init__(self, oracle=None, time_scale: float = 1.0):
        self.total, self.oracle, self.time_scale = Usage(), oracle, time_scale
        self._gpu = None

    async def chat(self, messages, *, usage=None, max_tokens=256, temperature=None) -> str:
        prompt = " ".join(m["content"] for m in messages)
        n = len(prompt.split())
        if self.time_scale:
            self._gpu = self._gpu or asyncio.Semaphore(8)
            async with self._gpu:
                await asyncio.sleep(self.time_scale * (0.004 + n * 8e-6) * random.uniform(0.8, 1.3))
        m = re.search(r"Question: (.*)\nAnswer:", prompt)
        if not m:
            out = "fake output"
        elif "[[mock-correct]]" not in prompt:
            out = "unknown"
        else:
            q = self.oracle.lookup(m.group(1)) if self.oracle else None
            out = q["answers"][0] if q and q["answers"] else "a grounded summary of the main themes"
        self.total.add(n, len(out.split()))
        if usage is not None:
            usage.add(n, len(out.split()))
        return out


def build_llm(cfg: dict, section: str = "llm"):
    """section="judge" gives the judge model, falling back to the serving model field by field."""
    if cfg.get("mock"):
        from ..pipelines.mock import MockOracle

        return FakeLLM(MockOracle(cfg))
    return LLM(**llm_kwargs(cfg, section))


def llm_kwargs(cfg: dict, section: str = "llm") -> dict:
    """Connection and sampling settings for one LLM client, all from the config (P0.3).
    Sampling comes from `generation`; a section may override `chat_template_kwargs`
    (e.g. `{}` for a judge that is not served by vLLM)."""
    sec = cfg.get(section) or {}
    keys = ("base_url", "model", "api_key", "timeout_s")
    c = {**{k: cfg["llm"].get(k) for k in keys}, **{k: sec[k] for k in keys if sec.get(k) not in ("", None)}}
    g = cfg["generation"]
    ctk = sec["chat_template_kwargs"] if "chat_template_kwargs" in sec else g.get("chat_template_kwargs")
    api_key = c.get("api_key") or "EMPTY"
    if sec.get("api_key_file"):  # a key kept out of the repo, e.g. ~/.judge_api_key (mode 600)
        path = os.path.expanduser(sec["api_key_file"])
        if not os.path.isfile(path):
            raise SystemExit(f"{section}.api_key_file: {path} does not exist (see scripts/judge_check.py)")
        with open(path) as f:
            api_key = f.read().strip()
        if not api_key:
            raise SystemExit(f"{section}.api_key_file: {path} is empty")
    kw = dict(base_url=c["base_url"], model=c["model"], api_key=api_key,
              temperature=g["temperature"], timeout_s=c.get("timeout_s") or 600.0, seed=cfg.get("seed", 0),
              top_p=g.get("top_p", 1.0), presence_penalty=g.get("presence_penalty", 0.0),
              chat_template_kwargs=ctk)
    for p in sec.get("drop_params") or ():  # settings an external API may reject (e.g. seed)
        kw[p] = None
    if sec.get("extra_body"):
        kw["extra_body"] = dict(sec["extra_body"])
    if sec.get("max_retries") is not None:
        kw["max_retries"] = int(sec["max_retries"])
    return kw
