"""Check a configuration against the digest recorded inside it.

    python -m score.verify_config configs/score_frozen.yaml
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .config import verify


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("configs", nargs="+", type=Path)
    args = ap.parse_args()
    ok = all(verify(p) for p in args.configs)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
