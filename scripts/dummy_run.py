#!/usr/bin/env python3
"""Dummy experiment (P0.6): shows that a run gets its own results folder with the resolved config.

    python scripts/dummy_run.py [--config configs/e3.yaml]
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ragrouter.config import finish_run, load_config, start_run  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/base.yaml")
    cfg = load_config(ap.parse_args().config)
    run_dir = start_run(cfg, "dummy")
    finish_run(run_dir, {"ok": True})
    print("contents:", sorted(p.name for p in run_dir.iterdir()))
