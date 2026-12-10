"""
Pre-run encoder windows for every grid moment (stage 1b input; reused by the scorer in Phase 5).

    python scripts/build_windows.py [--workers 6] [--matches ...]

Writes data/grid/windows/<match_id>.pt: dict(index=LongTensor of moments.parquet row indices, stk=[stacked
graphs], start_pos=FloatTensor [N, 2]) with knn 6, hub_k 8, stride 2 (the A/B/C encoder settings).
About 37 KB per window, ~0.9 GB per match.
"""
import argparse
import os
import sys
import time
import warnings
from multiprocessing import Pool

import pandas as pd
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from obrdm.config import DATA

OUT = DATA / "grid" / "windows"


def build(mid):
    warnings.filterwarnings("ignore")
    torch.set_num_threads(1)
    from obrdm.graphs.windows import moment_windows
    path = OUT / f"{mid}.pt"
    if path.exists():
        return mid, "skip", 0, 0
    t0 = time.time()
    grid = pd.read_parquet(DATA / "grid" / "moments.parquet")
    grid = grid[grid.match_id == mid]
    idx, stk, sp = [], [], []
    for i, s, p in moment_windows(mid, grid):
        idx.append(i)
        stk.append(s)
        sp.append(p)
    tmp = path.with_suffix(".pt.tmp")
    torch.save(dict(index=torch.tensor(idx), stk=stk, start_pos=torch.tensor(sp, dtype=torch.float)), tmp)
    os.replace(tmp, path)
    return mid, "ok", len(idx), len(grid), time.time() - t0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--matches", nargs="*", default=None)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    mids = a.matches or sorted(pd.read_parquet(DATA / "grid" / "moments.parquet", columns=["match_id"]).match_id.unique())
    with Pool(a.workers) as pool:
        for r in pool.imap_unordered(build, mids):
            print(*r, flush=True)
