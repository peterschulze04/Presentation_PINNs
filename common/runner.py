"""Runs many trainings in parallel. Each run gets its own result file.

Finished runs are skipped, never overwritten. After Ctrl+C just start
the same command again.
"""
import argparse
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

import numpy as np

from pinn import STEPS


def result_dir(here, steps):
    """Other step counts go into their own folder."""
    return Path(here) / ("results" if steps == STEPS else f"results_{steps}")


def _job(args):
    fn, cfg, steps, path = args
    import torch
    torch.set_num_threads(1)
    start = time.time()
    res = fn(steps=steps, **cfg)
    res["sec"] = time.time() - start
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        np.savez(f, **cfg, **res)
    os.replace(tmp, path)      # write completely first, then rename
    return path.stem, res


def main(here, fn, configs):
    """configs(seeds) returns a list of dicts = arguments for fn."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=5, help="number of seeds (default 5)")
    ap.add_argument("--procs", type=int, default=4, help="parallel processes (default 4)")
    ap.add_argument("--steps", type=int, default=STEPS, help="training steps")
    a = ap.parse_args()
    out = result_dir(here, a.steps)
    out.mkdir(exist_ok=True)
    jobs, skipped = [], 0
    for cfg in configs(range(a.seeds)):
        path = out / ("_".join(f"{k}={v}" for k, v in cfg.items()) + ".npz")
        if path.exists():
            skipped += 1
        else:
            jobs.append((fn, cfg, a.steps, path))
    print(f"{len(jobs)} runs to do, {skipped} already done -> {out}", flush=True)
    if not jobs:
        return
    start = time.time()
    with mp.get_context("spawn").Pool(min(a.procs, len(jobs))) as pool:
        for i, (name, res) in enumerate(pool.imap_unordered(_job, jobs), 1):
            print(f"[{i}/{len(jobs)}] {name}  error={float(res['err']):.3g}"
                  f"  ({time.time() - start:.0f} s)", flush=True)


def load(here):
    """All results as a list of dicts (for plot.py, optional --steps N)."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=STEPS)
    out = result_dir(here, ap.parse_args().steps)
    runs = []
    for p in sorted(out.glob("*.npz")):
        with np.load(p) as d:
            runs.append({k: d[k].item() if d[k].ndim == 0 else d[k] for k in d.files})
    if not runs:
        sys.exit(f"No results in {out}. Start run.py first.")
    print(f"{len(runs)} runs loaded from {out}")
    return runs, out


def select(runs, **kw):
    return [r for r in runs if all(r[k] == v for k, v in kw.items())]


def values(runs, key):
    """All values of a parameter that occur, sorted."""
    return sorted({r[key] for r in runs})
