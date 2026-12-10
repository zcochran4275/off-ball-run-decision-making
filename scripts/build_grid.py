"""
Phase 1: build the 1 s moment grid over player possessions for every downloaded match.

    python scripts/build_grid.py [--matches 1927964 ...]

Writes
    data/grid/moments.parquet            one row per moment x eligible teammate, all matches, with a `split` column
    data/grid/coverage/<id>.json         per-match counts: moments kept/dropped, runs covered by type, why runs miss
    data/grid/coverage_summary.csv       runs and coverage share by run type and split
"""
import argparse
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from obrdm.config import DATA
from obrdm.data.grid import build_match_grid, coverage_json
from obrdm.data.split import get_split, split_of

OUT = DATA / "grid"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--matches", nargs="*", default=None)
    args = ap.parse_args()
    split = get_split()
    mids = args.matches or [m for ms in split.values() for m in ms]
    (OUT / "coverage").mkdir(parents=True, exist_ok=True)

    grids, cov_rows = [], []
    for mid in sorted(mids):
        g, c = build_match_grid(mid)
        s = split_of(mid, split)
        g["split"] = s
        grids.append(g)
        (OUT / "coverage" / f"{mid}.json").write_text(coverage_json(c), encoding="utf-8")
        for t, v in c["by_type"].items():
            cov_rows.append(dict(match_id=mid, split=s, run_type=t, **v))
        print(f"{mid} ({s}): {c['moments_kept']} moments, {len(g)} rows, "
              f"{c['runs_covered']}/{c['runs']} runs on the grid, missed {c['uncovered_reasons']}", flush=True)

    grid = pd.concat(grids, ignore_index=True)
    grid["run_event_id"] = grid.run_event_id.astype("string")
    grid["run_open_play"] = grid.run_open_play.astype("boolean")
    grid.to_parquet(OUT / "moments.parquet", index=False)

    cov = pd.DataFrame(cov_rows)
    by = lambda keys: cov.groupby(keys)[["runs", "covered"]].sum().assign(  # noqa: E731
        share=lambda d: (d.covered / d.runs).round(3))
    summary = pd.concat([by(["run_type"]).assign(split="all").reset_index(),
                         by(["split", "run_type"]).reset_index()], ignore_index=True)
    summary.to_csv(OUT / "coverage_summary.csv", index=False)
    print(f"\n{len(grid)} rows, {grid.run_starts_next_1s.mean():.4f} positive")
    print(by(["run_type"]).to_string())
    tot = cov[["runs", "covered"]].sum()
    print(f"all types: {tot.covered}/{tot.runs} = {tot.covered / tot.runs:.3f}")


if __name__ == "__main__":
    main()
