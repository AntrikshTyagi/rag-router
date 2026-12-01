"""P0.2 and P0.3: one model, one frozen set of generation settings, all from configs/base.yaml.

These guard against the settings drifting back into code or into server defaults.
"""
import asyncio
import re
import sys
import types
from pathlib import Path

from ragrouter.config import load_config
from ragrouter.serving.generator import Generator, build_messages
from ragrouter.serving.llm import LLM, llm_kwargs

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "configs" / "base.yaml"


def test_model_is_the_same_in_config_and_both_launchers():
    model = load_config(BASE)["llm"]["model"]
    assert model == "Qwen/Qwen3-30B-A3B-Instruct-2507-FP8"   # v2; v1 (staging) uses the 4B AWQ build
    script = (ROOT / "ragrouter" / "serving" / "start_vllm.sh").read_text()
    compose = (ROOT / "docker-compose.yml").read_text()
    assert re.search(r'MODEL="\$\{MODEL:-([^}]+)\}"', script).group(1) == model
    assert re.search(r'"\$\{MODEL:-([^}]+)\}"', compose).group(1) == model


def test_launchers_ignore_the_model_repos_generation_config():
    for f in (ROOT / "ragrouter" / "serving" / "start_vllm.sh", ROOT / "docker-compose.yml"):
        text = f.read_text().replace('"', "").replace(",", "")
        assert "--generation-config vllm" in text, f


def test_thinking_is_off_and_every_setting_is_sent(monkeypatch):
    sent = {}

    class FakeCompletions:
        async def create(self, **kw):
            sent.update(kw)
            msg = types.SimpleNamespace(content="Paris")
            return types.SimpleNamespace(usage=None, choices=[types.SimpleNamespace(message=msg)])

    class FakeAsyncOpenAI:
        def __init__(self, **kw):
            self.chat = types.SimpleNamespace(completions=FakeCompletions())

    monkeypatch.setitem(sys.modules, "openai", types.SimpleNamespace(AsyncOpenAI=FakeAsyncOpenAI))
    cfg = load_config(BASE)
    g = cfg["generation"]
    assert g["chat_template_kwargs"] == {"enable_thinking": False}

    llm = LLM(**llm_kwargs(cfg))
    assert asyncio.run(llm.chat([{"role": "user", "content": "q"}], max_tokens=64)) == "Paris"
    assert sent["temperature"] == g["temperature"] and sent["top_p"] == g["top_p"]
    assert sent["presence_penalty"] == g["presence_penalty"] and sent["seed"] == cfg["seed"]
    assert sent["extra_body"] == {"chat_template_kwargs": {"enable_thinking": False}}


def test_judge_can_drop_the_vllm_only_switch():
    cfg = load_config(BASE)
    cfg["judge"] = {"model": "", "base_url": "", "max_tokens": 200}  # empty judge: reuse `llm`
    assert llm_kwargs(cfg, "judge")["chat_template_kwargs"] == {"enable_thinking": False}
    cfg["judge"] = {**cfg["judge"], "model": "other-judge", "chat_template_kwargs": {}}
    kw = llm_kwargs(cfg, "judge")
    assert kw["model"] == "other-judge" and not kw["chat_template_kwargs"]
    assert kw["temperature"] == cfg["generation"]["temperature"]


def test_external_judge_reads_key_file_and_drops_params(tmp_path):
    cfg = load_config(BASE)
    key = tmp_path / "key"
    key.write_text("secret-123\n")
    cfg["judge"] = {"base_url": "https://generativelanguage.googleapis.com/v1beta/openai/", "model": "gemini-x",
                    "api_key_file": str(key), "chat_template_kwargs": {}, "drop_params": ["seed", "presence_penalty"]}
    kw = llm_kwargs(cfg, "judge")
    assert kw["api_key"] == "secret-123" and kw["seed"] is None and kw["presence_penalty"] is None
    assert kw["model"] == cfg["judge"]["model"] and "googleapis" in kw["base_url"]
    sent = LLM.__new__(LLM)
    sent.model, sent.temperature, sent.seed, sent.top_p, sent.presence_penalty = "m", 0.0, None, 1.0, None
    sent.extra_body = {"reasoning_effort": "none"}
    req = sent.request_kwargs([{"role": "user", "content": "q"}], 10)
    assert "seed" not in req and "presence_penalty" not in req and req["extra_body"] == {"reasoning_effort": "none"}


def test_system_prompt_comes_from_config():
    cfg = load_config(BASE)
    cfg["generation"]["system_prompt"] = "Use the context."
    gen = Generator(llm=None, cfg=cfg)
    messages, _ = build_messages("q?", ["ctx"], 100, gen.system)
    assert messages[0] == {"role": "system", "content": "Use the context."}


def test_no_generation_literals_outside_the_config():
    """The P0.3 'done when' search. bench.py is exempt: its token counts define the
    benchmark loads (P4.2), not generation settings."""
    literal = re.compile(r"\b(temperature|top_p|presence_penalty|max_tokens)=[\d.]+")  # keyword arguments
    prompt = re.compile(r'"role":\s*"system",\s*"content":\s*"')
    hits = []
    for f in (ROOT / "ragrouter").rglob("*.py"):
        if f.name == "bench.py":
            continue
        for n, line in enumerate(f.read_text().splitlines(), 1):
            if "def " in line:
                continue  # parameter defaults, overridden by every caller
            if literal.search(line) or prompt.search(line):
                hits.append(f"{f.relative_to(ROOT)}:{n}: {line.strip()}")
    assert not hits, "\n".join(hits)


def test_launchers_match_the_configured_window():
    """--max-model-len in both launchers equals llm.max_model_len, and the graph and answer
    context budgets leave room inside it for the prompt and the answer."""
    cfg = load_config(BASE)
    window = cfg["llm"]["max_model_len"]
    for f in (ROOT / "ragrouter" / "serving" / "start_vllm.sh", ROOT / "docker-compose.yml"):
        text = f.read_text().replace('"', "").replace(",", "")
        assert f"--max-model-len {window}" in text, f
    g = cfg["generation"]
    assert g["max_context_chars"] / 4 + max(g["max_tokens"].values()) < window * 0.8
    assert cfg["graph"]["query_kwargs"]["max_total_tokens"] + max(g["max_tokens"].values()) < window * 0.8
