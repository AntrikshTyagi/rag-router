"""`ragrouter preflight` against stand-ins: no vLLM, Qdrant or LightRAG needed."""
import dataclasses
import os
import types
from pathlib import Path

import numpy as np

from ragrouter import preflight
from ragrouter.config import load_config

BASE = Path(__file__).resolve().parents[1] / "configs" / "base.yaml"


def fake_lightrag(drop_lightrag=(), drop_query=()):
    """A module shaped like lightrag-hku, with chosen arguments missing."""
    def dc(name, fields):
        return dataclasses.make_dataclass(name, [(f, object, dataclasses.field(default=None)) for f in fields])

    cfg = load_config(BASE)["graph"]
    lr = dc("LightRAG", [a for a in preflight.LIGHTRAG_ARGS + list(cfg["init_kwargs"]) if a not in drop_lightrag])
    qp = dc("QueryParam", [a for a in preflight.QUERYPARAM_ARGS + list(cfg["query_kwargs"]) if a not in drop_query])

    class EmbeddingFunc:
        def __init__(self, embedding_dim, max_token_size, func):
            pass

    return types.SimpleNamespace(LightRAG=lr, QueryParam=qp, utils=types.SimpleNamespace(EmbeddingFunc=EmbeddingFunc))


def test_lightrag_api_matches():
    status, why = preflight.check_lightrag(load_config(BASE), lightrag=fake_lightrag())
    assert status == "PASS", why


def test_lightrag_api_reports_every_missing_argument():
    status, why = preflight.check_lightrag(load_config(BASE),
                                           lightrag=fake_lightrag(drop_lightrag=["llm_model_max_async"],
                                                                  drop_query=["max_total_tokens"]))
    assert status == "FAIL"
    assert "llm_model_max_async" in why and "max_total_tokens" in why


def test_kwargs_classes_accept_anything():
    class Loose:
        def __init__(self, **kw):
            pass

    assert preflight.missing_args(Loose, ["whatever"]) == []


def test_vllm_model_and_window():
    cfg = load_config(BASE)
    m, w = cfg["llm"]["model"], cfg["llm"]["max_model_len"]
    assert preflight.check_vllm(cfg, fetch=lambda u: {"data": [{"id": m, "max_model_len": w}]})[0] == "PASS"
    status, why = preflight.check_vllm(cfg, fetch=lambda u: {"data": [{"id": m, "max_model_len": w // 2}]})
    assert status == "FAIL" and "32768" in why
    status, why = preflight.check_vllm(cfg, fetch=lambda u: {"data": [{"id": "other/model"}]})
    assert status == "FAIL" and "other/model" in why


def test_qdrant_refuses_network_storage(monkeypatch):
    monkeypatch.setenv("USER", "tester")
    cfg = load_config(BASE)
    up = lambda u: {"title": "qdrant", "version": "1.20.0"}  # noqa: E731
    status, why = preflight.check_qdrant(cfg, fetch=up, fs_type=lambda p: "tmpfs")
    # v2 stores Qdrant under ~ (local disk on nebula21); v1 under /tmp/$USER. Expect whatever the config says.
    expected = os.path.expanduser(os.path.expandvars(cfg["vector"]["storage_root"]))
    assert status == "PASS" and expected in why
    status, why = preflight.check_qdrant(cfg, fetch=up, fs_type=lambda p: "nfs4")
    assert status == "FAIL" and "NFS" in why


def test_embedder_dimension():
    cfg = load_config(BASE)
    ok = types.SimpleNamespace(encode=lambda t, is_query=False: np.zeros((1, 384)))
    assert preflight.check_embedder(cfg, build=lambda c: ok)[0] == "PASS"
    bad = types.SimpleNamespace(encode=lambda t, is_query=False: np.zeros((1, 768)))
    assert preflight.check_embedder(cfg, build=lambda c: bad)[0] == "FAIL"


def test_run_keeps_going_after_a_failure(capsys):
    cfg = load_config(BASE)
    cfg["llm"]["base_url"] = "http://127.0.0.1:9/v1"  # nothing listens here
    assert preflight.run(cfg, only=["vllm", "packages"]) == 1
    out = capsys.readouterr().out
    assert "FAIL  vllm" in out and "INFO  packages" in out
