"""Pre-flight checks before any real run (P0.2, P0.4, P0.5, P3.1).

`ragrouter preflight` checks, without building anything:

  vllm        the server answers, serves `llm.model`, with `llm.max_model_len`
  qdrant      the server answers on `vector.url`; its storage is not on a network drive
  lightrag    the installed LightRAG accepts every argument the graph pipeline passes
              (the lines marked `# API:` in ragrouter/pipelines/graph/pipeline.py)
  embedder    the BGE model loads on CPU and has the configured dimension
  spacy       en_core_web_sm is installed (heuristic router features)
  packages    installed versions, for the reproducibility notes (P8.9)

Each check prints PASS, FAIL or INFO with a one-line reason; the exit code is 1 if any FAILs.
Checks are independent, so one failure never hides the rest.
"""
from __future__ import annotations

import dataclasses
import inspect
import json
import os
import subprocess
import urllib.request
from importlib import metadata
from pathlib import Path

from .config import PACKAGES

# What the graph pipeline passes to LightRAG, besides the config's init_kwargs / query_kwargs.
LIGHTRAG_ARGS = ["working_dir", "llm_model_func", "llm_model_name", "llm_model_max_async", "embedding_func",
                 "chunk_token_size", "chunk_overlap_token_size", "enable_llm_cache_for_entity_extract",
                 "enable_llm_cache"]
QUERYPARAM_ARGS = ["mode", "only_need_context", "model_func"]
EMBEDDINGFUNC_ARGS = ["embedding_dim", "max_token_size", "func"]


def _http_json(url: str, timeout: float = 5.0):
    with urllib.request.urlopen(url, timeout=timeout) as r:  # noqa: S310 - local services only
        return json.loads(r.read().decode())


def accepted_args(cls) -> set[str] | None:
    """Field or parameter names a class accepts; None if it takes **kwargs (anything goes)."""
    if dataclasses.is_dataclass(cls):
        return {f.name for f in dataclasses.fields(cls)}
    params = inspect.signature(cls).parameters.values()
    if any(p.kind is p.VAR_KEYWORD for p in params):
        return None
    return {p.name for p in params}


def missing_args(cls, wanted) -> list[str]:
    ok = accepted_args(cls)
    return [] if ok is None else [w for w in wanted if w not in ok]


def check_vllm(cfg: dict, fetch=_http_json) -> tuple[str, str]:
    llm = cfg["llm"]
    data = fetch(llm["base_url"].rstrip("/") + "/models")
    models = {m["id"]: m for m in data.get("data", [])}
    if llm["model"] not in models:
        return "FAIL", f"server is up but serves {sorted(models) or 'nothing'}, not {llm['model']}"
    served = models[llm["model"]].get("max_model_len")
    want = llm.get("max_model_len")
    if want and served and served != want:
        return "FAIL", f"window {served} tokens, but llm.max_model_len is {want}: restart with start_vllm.sh"
    return "PASS", f"serves {llm['model']} with a {served or '?'}-token window"


def check_qdrant(cfg: dict, fetch=_http_json, fs_type=None) -> tuple[str, str]:
    v = cfg["vector"]
    info = fetch(v["url"].rstrip("/") + "/")
    version = info.get("version", "?")
    root = Path(os.path.expanduser(os.path.expandvars(str(v.get("storage_root") or ""))))
    fs = (fs_type or _fs_type)(root) if str(root) not in ("", ".") else None
    if fs and fs.startswith("nfs"):
        return "FAIL", f"Qdrant {version} is up, but its storage {root} is on {fs}; Qdrant does not support NFS"
    where = f", storage {root} ({fs})" if fs else ""
    return "PASS", f"Qdrant {version} answers on {v['url']}{where}"


def _fs_type(path: Path) -> str | None:
    p = path
    while not p.exists() and p != p.parent:
        p = p.parent
    try:
        out = subprocess.run(["df", "-T", str(p)], capture_output=True, text=True, timeout=5).stdout.splitlines()
        return out[1].split()[1] if len(out) > 1 else None
    except Exception:  # noqa: BLE001 - informational only
        return None


def check_lightrag(cfg: dict, lightrag=None) -> tuple[str, str]:
    if lightrag is None:
        import lightrag  # noqa: F811
    from importlib import import_module

    utils = getattr(lightrag, "utils", None) or import_module("lightrag.utils")
    g = cfg.get("graph", {})
    problems = []
    for cls, wanted, label in [
        (lightrag.LightRAG, LIGHTRAG_ARGS + list(g.get("init_kwargs", {})), "LightRAG(...)"),
        (lightrag.QueryParam, QUERYPARAM_ARGS + list(g.get("query_kwargs", {})), "QueryParam(...)"),
        (utils.EmbeddingFunc, EMBEDDINGFUNC_ARGS, "EmbeddingFunc(...)"),
    ]:
        miss = missing_args(cls, wanted)
        if miss:
            problems.append(f"{label} does not accept {', '.join(miss)}")
    try:
        version = metadata.version("lightrag-hku")
    except metadata.PackageNotFoundError:
        version = getattr(lightrag, "__version__", "?")
    if problems:
        return "FAIL", f"lightrag-hku {version}: " + "; ".join(problems)
    return "PASS", f"lightrag-hku {version} accepts every argument the graph pipeline passes"


def check_embedder(cfg: dict, build=None) -> tuple[str, str]:
    if build is None:
        from .pipelines.embedder import build_embedder as build
    emb = build(cfg)
    vec = emb.encode(["preflight"], is_query=True)
    want = cfg["embedding"].get("dim", 384)
    if vec.shape[-1] != want:
        return "FAIL", f"{cfg['embedding']['model']} gives {vec.shape[-1]} dimensions, expected {want}"
    return "PASS", f"{cfg['embedding']['model']} loads on {cfg['embedding'].get('device', 'cpu')}, {want} dimensions"


def check_spacy(cfg: dict) -> tuple[str, str]:
    import spacy

    spacy.load("en_core_web_sm")
    return "PASS", "en_core_web_sm loads"


def check_saves(cfg: dict) -> tuple[str, str]:
    """LightRAG's stores write crash-safe (temporary file, then rename) in this install."""
    from .pipelines.graph.pipeline import make_saves_atomic

    want = {"json_kv_impl", "json_doc_status_impl", "networkx_impl", "nano_vectordb"}
    got = set(make_saves_atomic())
    if want <= got:
        return "PASS", "crash-safe saves for " + ", ".join(sorted(got))
    return "FAIL", "not crash-safe: " + ", ".join(sorted(want - got)) + " (LightRAG release differs; see pipeline.py)"


def packages() -> tuple[str, str]:
    found = []
    for p in PACKAGES:
        try:
            found.append(f"{p} {metadata.version(p)}")
        except metadata.PackageNotFoundError:
            pass
    return "INFO", "; ".join(found)


def run(cfg: dict, only: list[str] | None = None) -> int:
    checks = {
        "vllm": lambda: check_vllm(cfg),
        "qdrant": lambda: check_qdrant(cfg),
        "lightrag": lambda: check_lightrag(cfg),
        "embedder": lambda: check_embedder(cfg),
        "spacy": lambda: check_spacy(cfg),
        "saves": lambda: check_saves(cfg),
        "packages": packages,
    }
    failed = 0
    for name, fn in checks.items():
        if only and name not in only:
            continue
        try:
            status, why = fn()
        except OSError as e:  # URLError and connection errors: the service is not running
            hint = {"vllm": "bash ragrouter/serving/start_vllm.sh", "qdrant": "bash scripts/start_qdrant.sh"}
            status, why = "FAIL", f"not reachable ({getattr(e, 'reason', e)}); start it with {hint.get(name, '?')}"
        except Exception as e:  # noqa: BLE001 - every check reports, none stops the rest
            status, why = "FAIL", f"{type(e).__name__}: {e}"
        failed += status == "FAIL"
        print(f"{status:<5} {name:<9} {why}", flush=True)
    print(f"\npreflight: {'all checks passed' if not failed else f'{failed} check(s) failed'}")
    return 1 if failed else 0
