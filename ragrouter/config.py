"""Config system and run IDs (P0.6), and artefact locations (P0.10).

Config   Every experiment is described by a YAML file. A file may start with
         `extends: base.yaml` (or a list of files) and then overrides only what it varies.
         Each extended file is applied once, in order, then the file itself, then --set.

Runs     `run_dir = start_run(cfg, "e3")` creates results/e3_<time>_<commit>/ and saves the
         resolved config as config.json and the environment as env.json. `finish_run` writes
         summary.json last, so a folder without one is an unfinished run that later steps ignore.

Paths    Everything large lives under one artifacts/ folder (put it on shared disk and
         symlink it into each clone):

           artifacts/raw/                      downloaded samples, with checksums
           artifacts/normalized/               question sets and documents in the common format
           artifacts/corpus/<slice>/           docs.jsonl and manifest.json for one slice
           artifacts/corpus/updates/           E5 update sets and their questions
           artifacts/workloads/                the E4 workloads
           artifacts/indexes/<pipeline>/<slice>/
           artifacts/models/                   trained router
           results/<run>/
"""
from __future__ import annotations

import json
import os
import platform
import shutil
import subprocess
import sys
import time
from importlib import metadata
from pathlib import Path

import yaml

PACKAGES = ["lightrag-hku", "qdrant-client", "sentence-transformers", "openai", "vllm", "torch", "datasets",
            "scikit-learn", "numpy", "fastapi", "spacy", "ragas"]


# --------------------------------------------------------------------------- config
def _merge(base: dict, over: dict) -> dict:
    for k, v in over.items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            _merge(base[k], v)
        else:
            base[k] = v
    return base


def _resolve(path: Path, cfg: dict, seen: set) -> None:
    path = path.resolve()
    if path in seen:  # a file reached twice (base.yaml via e1.yaml and e2.yaml) is applied once
        return
    seen.add(path)
    data = yaml.safe_load(path.read_text()) or {}
    parents = data.pop("extends", [])
    for parent in [parents] if isinstance(parents, str) else parents:
        _resolve(path.parent / parent, cfg, seen)
    _merge(cfg, data)


def load_config(path: str = "configs/base.yaml", overrides=()) -> dict:
    cfg: dict = {}
    _resolve(Path(path), cfg, set())
    for item in overrides:
        key, sep, value = item.partition("=")
        if not sep:
            raise SystemExit(f"--set expects key=value, got {item!r}")
        node = cfg
        *parents, leaf = key.split(".")
        for p in parents:
            node = node.setdefault(p, {})
        node[leaf] = yaml.safe_load(value)
    cfg["config_file"] = str(path)
    return cfg


def slice_name(mb) -> str:
    return f"{mb}MB"


def reference_slice(cfg: dict, override_mb=None) -> str:
    return slice_name(override_mb or cfg["data"]["reference_slice_mb"])


# --------------------------------------------------------------------------- artefact locations
def artifacts(cfg: dict) -> Path:
    return Path(cfg["paths"]["artifacts_dir"])


def raw_dir(cfg: dict) -> Path:
    return artifacts(cfg) / "raw"


def normalized_dir(cfg: dict) -> Path:
    return artifacts(cfg) / "normalized"


def slice_dir(cfg: dict, slice_: str) -> Path:
    return artifacts(cfg) / "corpus" / slice_


def updates_dir(cfg: dict) -> Path:
    return artifacts(cfg) / "corpus" / "updates"


def workloads_dir(cfg: dict) -> Path:
    return artifacts(cfg) / "workloads"


def index_dir(cfg: dict, pipeline: str, slice_: str = "", tag: str = "") -> Path:
    """artifacts/indexes/<pipeline>/<slice><tag>. `tag` names a scratch copy (E5 uses "_e5")."""
    return artifacts(cfg) / "indexes" / pipeline / f"{slice_}{tag}"


def models_dir(cfg: dict) -> Path:
    return artifacts(cfg) / "models"


# --------------------------------------------------------------------------- runs
def git_commit() -> str:
    return _cmd("git", "rev-parse", "--short", "HEAD") or "nogit"


def start_run(cfg: dict, name: str, **meta) -> Path:
    """Create results/<name>_<time>_<commit>/ holding the resolved config. `meta` (for example
    slice="100MB") is stored under the "run" key and is how later steps find this run."""
    run_id = f"{name}_{time.strftime('%Y%m%d-%H%M%S')}_{git_commit()}"
    d = Path(cfg["paths"]["results_dir"]) / run_id
    n = 1
    while d.exists():
        n += 1
        d = d.with_name(f"{run_id}-{n}")
    d.mkdir(parents=True)
    (d / "config.json").write_text(json.dumps({**cfg, "run": {"id": d.name, "name": name, **meta}}, indent=2))
    (d / "env.json").write_text(json.dumps(environment(), indent=2))
    print(f"run {d.name}", flush=True)
    return d


def finish_run(run_dir: Path, summary) -> None:
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    print(f"wrote {run_dir}/summary.json", flush=True)


def run_meta(run_dir: Path) -> dict:
    return json.loads((run_dir / "config.json").read_text()).get("run", {})


def finished_runs(cfg: dict, name: str, **meta) -> list[Path]:
    """Finished runs of one experiment, oldest first, optionally filtered by metadata."""
    root = Path(cfg["paths"]["results_dir"])
    runs = [d for d in root.glob(f"{name}_*") if (d / "summary.json").exists()]
    runs = [d for d in runs if all(run_meta(d).get(k) == v for k, v in meta.items())]
    return sorted(runs, key=lambda d: (d / "summary.json").stat().st_mtime)


def latest_run(cfg: dict, name: str, required: bool = True, **meta) -> Path | None:
    """Most recent finished run, e.g. latest_run(cfg, "e3", slice="100MB")."""
    runs = finished_runs(cfg, name, **meta)
    if not runs and required:
        what = name + "".join(f" {k}={v}" for k, v in meta.items())
        raise SystemExit(f"No finished `{what}` run under {cfg['paths']['results_dir']}/. Run that step first.")
    return runs[-1] if runs else None


def load_summary(run_dir: Path):
    return json.loads((run_dir / "summary.json").read_text())


# --------------------------------------------------------------------------- environment (P0.1, P8.9)
def _cmd(*args) -> str | None:
    try:
        return subprocess.check_output(args, text=True, stderr=subprocess.DEVNULL, timeout=10).strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


def environment() -> dict:
    env = {"python": sys.version.split()[0], "platform": platform.platform(), "cpu_cores": os.cpu_count(),
           "git_commit": _cmd("git", "rev-parse", "HEAD"), "packages": {}}
    try:
        import psutil

        env["ram_gb"] = round(psutil.virtual_memory().total / 1e9, 1)
    except ImportError:
        pass
    env["disk_free_gb"] = round(shutil.disk_usage(".").free / 1e9, 1)
    env["gpus"] = (_cmd("nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader")
                   or "").splitlines()
    for p in PACKAGES:
        try:
            env["packages"][p] = metadata.version(p)
        except metadata.PackageNotFoundError:
            pass
    return env
