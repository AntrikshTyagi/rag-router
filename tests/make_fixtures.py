"""Write the synthetic toy fixtures (see ragrouter/data/fixtures.py), then verify them.

    python -m tests.make_fixtures                       # for configs/toy.yaml
    python -m tests.make_fixtures --config configs/mock.yaml

Use this for the walking skeleton when the real datasets have not been sampled yet.
"""
from __future__ import annotations

import argparse
import json

from ragrouter.config import load_config
from ragrouter.data.fixtures import make_fixtures
from ragrouter.data.prepare import verify


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/toy.yaml")
    a = ap.parse_args(argv)
    cfg = load_config(a.config)
    make_fixtures(cfg)
    print(json.dumps(verify(cfg), indent=2))
    print(f"fixtures written under {cfg['paths']['artifacts_dir']}/")


if __name__ == "__main__":
    main()
