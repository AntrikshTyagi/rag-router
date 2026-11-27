#!/usr/bin/env python3
"""Walking skeleton (P0.9): one question in, one scored answer out, on both routes.

Run from the repo root, with vLLM and Qdrant up:

    python -m tests.make_fixtures          # toy corpus (or prepare / build-corpus / verify on real data)
    python scripts/walking_skeleton.py     # uses configs/toy.yaml

It builds the vector and graph indexes on the toy slice, sends one question down each
route with the frozen prompt, and prints the answer, its F1 score and the log line.

    python scripts/walking_skeleton.py --config configs/mock.yaml    # offline dry run, no services
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ragrouter.cli import main  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/toy.yaml")
    main(["--config", ap.parse_args().config, "skeleton"])
