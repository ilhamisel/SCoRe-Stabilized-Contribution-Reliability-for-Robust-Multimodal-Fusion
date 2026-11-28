"""Fix the twelve trials of the pre-registered MRUF search (R3.3).

The pre-registration gives a 36-point grid capped at twelve validation runs and
does not say which twelve.  They are fixed here, before any trial is run: the
published default, and eleven of the other 35 grid points drawn without
replacement with a fixed seed.

    python Revision_1/mruf_trials.py
"""
import json
from itertools import product
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
REG = ROOT / "results" / "registry"
DEFAULT = {"learning_rate": 1e-4, "batch_size": 32, "text_dropout": 0.3}
DRAW_SEED = 20261124

space = json.loads((REG / "MRUF_SEARCH_SPACE_PREREGISTRATION.json")
                   .read_text(encoding="utf-8"))
g = space["space"]
grid = [{"learning_rate": lr, "batch_size": bs, "text_dropout": td}
        for lr, bs, td in product(g["learning_rate"], g["batch_size"],
                                  g["text_dropout"])]
assert len(grid) == 36 and DEFAULT in grid
rest = [t for t in grid if t != DEFAULT]
pick = sorted(np.random.default_rng(DRAW_SEED)
              .choice(len(rest), size=space["max_trials"] - 1, replace=False))
trials = [DEFAULT] + [rest[i] for i in pick]
out = REG / "MRUF_SEARCH_TRIALS_REVISION1.json"
if out.exists():
    raise SystemExit(f"{out.name} already exists; the trial list is fixed")
out.write_text(json.dumps({"draw_seed": DRAW_SEED, "default": DEFAULT,
                           "trials": trials}, indent=2), encoding="utf-8")
for i, t in enumerate(trials):
    print(i, t)
