"""Per-query log schema (P0.7): the one record written for every query.

Every experiment from E2 to E4 is computed from these records, so a field missing here
means repeating runs. The API and every experiment build a `QueryLog` per request and
append it as one JSON line to results/<run>/queries.jsonl.

LLM calls are a list, so the graph route's query-time keyword-extraction call is counted
separately from answer generation.

Check any log file:

    python -m ragrouter.logschema results/<run>/queries.jsonl

Checks built into `validate`:
  - field types, and no negative times or token counts
  - total time is not less than the sum of its parts
  - always_vector never routes to graph (and always_graph never to vector)
  - a successful query took a known route and has exactly one generation call

Timing fields: `embed_s` is the query embedding when the service computed it up front
(the learned router needs it); otherwise the vector route embeds inside retrieval and the
time is part of `retrieval_s`. Either way the question is embedded at most once, and
`total_s` covers everything, so compare policies on `total_s`.
"""
from __future__ import annotations

import json
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

ROUTES = ("vector", "graph")
STAGES = ("generation", "keyword_extraction")
FILE_NAME = "queries.jsonl"
_SLACK_S = 1e-4  # tolerance when comparing a total with the sum of its parts


@dataclass
class LLMCall:
    stage: str  # generation | keyword_extraction
    prompt_tokens: int
    completion_tokens: int
    seconds: float = 0.0


@dataclass
class QueryLog:
    run_id: str
    qid: str
    policy: str
    route: str | None  # vector | graph; None only if the request failed before routing
    answer: str = ""
    qtype: str | None = None  # single | multi | global, when the caller knows it
    router_s: float = 0.0  # time the policy took to decide
    retrieval_s: float = 0.0
    generation_s: float = 0.0
    total_s: float = 0.0
    embed_s: float = 0.0
    llm_calls: list[LLMCall] = field(default_factory=list)
    retrieved_ids: list[str] = field(default_factory=list)  # chunk IDs; empty on the graph route
    context_chars: int = 0  # size of the context placed in the prompt
    error: str | None = None
    timestamp: float = field(default_factory=time.time)

    # ---- token counts
    def _sum(self, attr: str, stage: str | None = None) -> int:
        return sum(getattr(c, attr) for c in self.llm_calls if stage is None or c.stage == stage)

    @property
    def prompt_tokens(self) -> int:
        return self._sum("prompt_tokens")

    @property
    def completion_tokens(self) -> int:
        return self._sum("completion_tokens")

    @property
    def tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens

    @property
    def extra_llm_tokens(self) -> int:
        """Tokens spent on LLM calls other than answer generation."""
        return self.tokens - self._sum("prompt_tokens", "generation") - self._sum("completion_tokens", "generation")

    # ---- (de)serialisation
    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "QueryLog":
        known = set(cls.__dataclass_fields__)
        if unknown := set(d) - known:
            raise ValueError(f"unknown fields {sorted(unknown)}")
        calls = d.get("llm_calls", [])
        if not isinstance(calls, list):
            raise ValueError("llm_calls must be a list")
        try:
            return cls(**{**d, "llm_calls": [c if isinstance(c, LLMCall) else LLMCall(**c) for c in calls]})
        except TypeError as e:  # missing required field, or an unknown key inside an LLM call
            raise ValueError(str(e)) from e

    # ---- checks
    def validate(self) -> "QueryLog":
        def typed(name, types):
            v = getattr(self, name)
            if isinstance(v, bool) or not isinstance(v, types):
                raise ValueError(f"field {name!r} has wrong type: {v!r}")

        for name in ("run_id", "qid", "policy", "answer"):
            typed(name, str)
        for name in ("route", "qtype", "error"):
            typed(name, (str, type(None)))
        times = ("router_s", "retrieval_s", "generation_s", "total_s", "embed_s", "timestamp")
        for name in times:
            typed(name, (int, float))
        typed("context_chars", int)
        typed("retrieved_ids", list)
        if any(getattr(self, n) < 0 for n in times) or self.context_chars < 0:
            raise ValueError("negative time or size")
        for c in self.llm_calls:
            if c.stage not in STAGES:
                raise ValueError(f"LLM call stage must be one of {STAGES}, got {c.stage!r}")
            for v in (c.prompt_tokens, c.completion_tokens):
                if isinstance(v, bool) or not isinstance(v, int) or v < 0:
                    raise ValueError(f"LLM call token counts must be non-negative integers, got {v!r}")
            if isinstance(c.seconds, bool) or not isinstance(c.seconds, (int, float)) or c.seconds < 0:
                raise ValueError(f"LLM call seconds must be a non-negative number, got {c.seconds!r}")

        parts = self.router_s + self.retrieval_s + self.generation_s + self.embed_s
        if self.total_s + _SLACK_S < parts:
            raise ValueError(f"total_s ({self.total_s:.4f}) is less than the sum of its parts ({parts:.4f})")
        if self.route is not None and self.route not in ROUTES:
            raise ValueError(f"route must be one of {ROUTES}, got {self.route!r}")
        if self.policy.startswith("always_") and self.route not in (None, self.policy.removeprefix("always_")):
            raise ValueError(f"policy {self.policy} routed to {self.route}")
        if self.error is None:
            if self.route is None:
                raise ValueError("a successful query must have a route")
            if sum(c.stage == "generation" for c in self.llm_calls) != 1:
                raise ValueError("a successful query must have exactly one generation call")
        return self


class QueryLogWriter:
    """Appends validated records to a JSONL file, one line per query."""

    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._f = self.path.open("a")

    def write(self, log: QueryLog) -> None:
        self._f.write(json.dumps(log.validate().to_dict()) + "\n")
        self._f.flush()

    def close(self) -> None:
        self._f.close()


def read_logs(path) -> list[QueryLog]:
    """Read and validate a log file. Raises ValueError naming the first bad line."""
    out = []
    with Path(path).open() as f:
        for i, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                out.append(QueryLog.from_dict(json.loads(line)).validate())
            except (ValueError, json.JSONDecodeError) as e:
                raise ValueError(f"{path}:{i}: {e}") from e
    return out


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 1:
        print("usage: python -m ragrouter.logschema results/<run>/queries.jsonl")
        return 2
    try:
        logs = read_logs(argv[0])
    except ValueError as e:
        print(f"INVALID  {e}")
        return 1
    errors = sum(l.error is not None for l in logs)
    by_route = {r: sum(l.route == r for l in logs) for r in ROUTES}
    print(f"{len(logs)} records valid ({by_route['vector']} vector, {by_route['graph']} graph, {errors} with errors)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
