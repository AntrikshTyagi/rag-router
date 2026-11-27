"""The shared generator (P4.3): one prompt template and one set of generation
settings for both routes, so any quality or latency gap comes from retrieval.
The system prompt and every setting come from `generation` in configs/base.yaml (P0.3).

The instruction asks for short answers because EM and F1 compare against gold
answers of a few words: a correct paragraph would score as wrong.
"""
from __future__ import annotations

from ..types import Usage

def build_messages(question: str, contexts: list[str], max_context_chars: int,
                   system: str = "") -> tuple[list[dict], int]:
    """(messages, context characters used). The cap keeps the prompt inside the model's
    window whatever the route returned (P3.12). `system` is `generation.system_prompt`."""
    parts, used = [], 0
    for i, c in enumerate(contexts, 1):
        c = c[: max_context_chars - used]
        if not c:
            break
        parts.append(f"[{i}] {c}")
        used += len(c)
    user = "Context:\n" + "\n\n".join(parts) + f"\n\nQuestion: {question}\nAnswer:"
    system_msg = [{"role": "system", "content": system}] if system else []
    return [*system_msg, {"role": "user", "content": user}], used


class Generator:
    def __init__(self, llm, cfg: dict):
        g = cfg["generation"]
        self.llm, self.max_context_chars, self.max_tokens = llm, g["max_context_chars"], g["max_tokens"]
        self.system = g["system_prompt"].strip()  # P0.3: the prompt lives in configs/base.yaml

    async def generate(self, question: str, contexts: list[str], qtype: str | None = None):
        """Returns (answer, usage, context_chars). `qtype` only selects the output-length cap."""
        messages, used = build_messages(question, contexts, self.max_context_chars, self.system)
        usage = Usage()
        text = await self.llm.chat(messages, usage=usage,
                                   max_tokens=self.max_tokens.get(qtype, self.max_tokens["default"]))
        return text.strip(), usage, used
