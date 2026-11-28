"""Run the whole MRUF search of ANALYSIS_PLAN.md 13.1, several processes at once.

Phases: the twelve trials, the selection, ten seeds of the selected
configuration, then ten seeds of the published default if the selection is a
different configuration.  Restartable: finished jobs are skipped.

    python Revision_1/mruf_campaign.py --workers 4
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REG = ROOT / "results" / "registry"
LOGS = ROOT / "results" / "revision1" / "mruf_logs"
LOG = LOGS / "campaign.log"
DRIVER = [sys.executable, "Revision_1/mruf_tuned.py"]


def note(line: str) -> None:
    text = f"{datetime.now():%Y-%m-%d %H:%M:%S}  {line}"
    print(text, flush=True)
    with LOG.open("a", encoding="utf-8") as f:
        f.write(text + "\n")


def run_pool(jobs, workers: int) -> bool:
    """jobs: list of (name, argv).  True when every job exited with 0."""
    env = dict(os.environ, OMP_NUM_THREADS="2", MKL_NUM_THREADS="2",
               PYTHONUNBUFFERED="1")
    pending, running, ok, tries = list(jobs), [], True, {}
    while pending or running:
        while pending and len(running) < workers:
            name, argv = pending.pop(0)
            out = open(LOGS / f"{name}.log", "a", encoding="utf-8")
            p = subprocess.Popen(DRIVER + argv, cwd=ROOT, env=env, stdout=out,
                                 stderr=subprocess.STDOUT)
            running.append((name, p, out, time.time(), argv))
            note(f"start {name}")
            # Each process loads the 1.9 GB feature file; starting several at
            # once has pushed the machine out of memory.
            for _ in range(15):
                time.sleep(10)
                if p.poll() is not None:   # already finished (a skipped job)
                    break
        time.sleep(20)
        for item in list(running):
            name, p, out, t0, argv = item
            if p.poll() is None:
                continue
            out.close()
            running.remove(item)
            took = (time.time() - t0) / 3600
            if p.returncode == 0:
                note(f"done  {name} in {took:.2f} h")
            elif tries.get(name, 0) < 2:
                tries[name] = tries.get(name, 0) + 1
                pending.append((name, argv))
                note(f"FAILED {name} after {took:.2f} h (exit {p.returncode}); "
                     f"queued again (retry {tries[name]})")
            else:
                ok = False
                note(f"FAILED {name} after {took:.2f} h (exit {p.returncode})")
    return ok


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    LOGS.mkdir(parents=True, exist_ok=True)
    trials = json.loads((REG / "MRUF_SEARCH_TRIALS_REVISION1.json")
                        .read_text(encoding="utf-8"))["trials"]
    # Small batches take longest, so they start first.
    order = sorted(range(len(trials)), key=lambda i: trials[i]["batch_size"])
    note(f"phase 1: {len(trials)} trials, {a.workers} at a time")
    if not run_pool([(f"trial{i:02d}", ["--trial", str(i)]) for i in order],
                    a.workers):
        note("a trial failed; stopping before the selection")
        return 1
    r = subprocess.run(DRIVER + ["--select"], cwd=ROOT, capture_output=True,
                       text=True, encoding="utf-8", errors="replace")
    note("selection: " + (r.stdout.strip().splitlines() or ["?"])[-1])
    if r.returncode != 0:
        note("selection failed: " + r.stderr.strip()[-400:])
        return 1
    sel = json.loads((REG / "MRUF_SELECTED_CONFIG_REVISION1.json")
                     .read_text(encoding="utf-8"))
    tags = ["default"] if sel["is_default"] else ["tuned", "default"]
    for tag in tags:
        note(f"phase: ten seeds, {tag}")
        if not run_pool([(f"{tag}_seed{s}", ["--seed", str(s), "--tag", tag])
                         for s in range(10)], a.workers):
            note(f"a {tag} run failed")
            return 1
    note("campaign complete")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
