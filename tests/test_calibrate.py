"""Cost rates come from a benchmark of the same model on the same GPU, never other hardware."""
import json

from ragrouter.experiments import common


def run(tmp_path, name, model, gpu, rates):
    d = tmp_path / name
    d.mkdir()
    (d / "config.json").write_text(json.dumps({"llm": {"model": model}}))
    (d / "env.json").write_text(json.dumps({"gpus": [f"{gpu}, 97887 MiB, 595.45"]}))
    (d / "summary.json").write_text(json.dumps({"cost": rates}))
    return d


def test_rates_only_from_same_model_and_gpu(monkeypatch, tmp_path):
    a = {"usd_per_1k_prompt_tokens": 1e-5, "usd_per_1k_completion_tokens": 1e-4}
    b = {"usd_per_1k_prompt_tokens": 9.0, "usd_per_1k_completion_tokens": 9.0}
    runs = [run(tmp_path, "bench-llm_1", "m4b", "NVIDIA RTX PRO 6000", a),
            run(tmp_path, "bench-llm_2", "m4b", "NVIDIA GeForce RTX 3070", b),   # other GPU
            run(tmp_path, "bench-llm_3", "m30b", "NVIDIA RTX PRO 6000", b)]      # other model
    monkeypatch.setattr(common, "finished_runs", lambda cfg, name: runs)
    monkeypatch.setattr(common, "environment", lambda: {"gpus": ["NVIDIA RTX PRO 6000, 97887 MiB, 595.45"]})
    cfg = {"llm": {"model": "m4b"}, "cost": {"usd_per_1k_prompt_tokens": None, "usd_per_1k_completion_tokens": None}}
    assert common.calibrate(cfg) == "bench-llm_1"
    assert cfg["cost"]["usd_per_1k_prompt_tokens"] == 1e-5

    cfg = {"llm": {"model": "m4b"}, "cost": {"usd_per_1k_prompt_tokens": None, "usd_per_1k_completion_tokens": None}}
    monkeypatch.setattr(common, "environment", lambda: {"gpus": ["NVIDIA A100, 80000 MiB"]})
    assert common.calibrate(cfg) is None  # no benchmark on this GPU: stays uncalibrated
