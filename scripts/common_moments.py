"""
Phase 4: common moments per run type, their outcomes, and the per-type calibration check.

    python scripts/common_moments.py

Thresholds: 95th percentile of p_X over all scored moments (all 20 matches), per type.
Calibration: on the 3 test matches, binned p_X against the observed rate of X starting in the next 1 s. This tests
the product p_run x p_type, not each stage on its own.

Writes runs/common_moments/: moments.parquet (every scored row with p_run, p_<type>, px_<type>, common_<type>,
outcome_<type>), thresholds.csv, calibration_by_type.csv, calibration_summary.csv, calibration.png.
"""
import os
import sys

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from obrdm.config import DATA, RUN_TYPES, RUNS
from obrdm.scoring.common import common_moments, two_stage, type_calibration

OUT = RUNS / "common_moments"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    grid = pd.read_parquet(DATA / "grid" / "moments.parquet")
    df = two_stage(grid, pd.read_parquet(RUNS / "stage1b" / "scores.parquet").drop(columns="split"),
                   pd.read_parquet(RUNS / "b1_runner" / "grid_p_type.parquet"))
    df, th = common_moments(df)
    df.to_parquet(OUT / "moments.parquet", index=False)
    th.to_csv(OUT / "thresholds.csv", index=False)

    te = df[df.split == "test"]
    cal = type_calibration(te)
    cal.to_csv(OUT / "calibration_by_type.csv", index=False)
    summ = []
    for t in RUN_TYPES:
        y = (te.run_type.astype(object) == t).astype(int)
        p = te[f"px_{t}"]
        top = p >= np.quantile(p, 0.95)
        c = cal[cal.run_type == t]
        summ.append(dict(run_type=t, test_runs=int(y.sum()), sum_p=float(p.sum()), expected_over_observed=float(p.sum() / max(y.sum(), 1)),
                         top_decile_mean_p=float(c.mean_p.iloc[-1]), top_decile_observed=float(c.observed.iloc[-1]),
                         top5_rate=float(y[top].mean()), base_rate=float(y.mean())))
    summ = pd.DataFrame(summ)
    summ.to_csv(OUT / "calibration_summary.csv", index=False)

    fig, axs = plt.subplots(2, 5, figsize=(16, 6.5))
    for ax, t in zip(axs.ravel(), RUN_TYPES):
        c = cal[cal.run_type == t]
        ax.plot(c.mean_p, c.observed, "o-")
        lim = max(c.mean_p.max(), c.observed.max()) * 1.05
        ax.plot([0, lim], [0, lim], "k--", lw=0.8)
        ax.set_title(t, fontsize=10)
    fig.supxlabel("mean predicted P(type X starts in next 1 s)")
    fig.supylabel("observed rate")
    fig.suptitle("Two-stage calibration per run type, test matches (deciles)")
    fig.tight_layout()
    fig.savefig(OUT / "calibration.png", dpi=120)

    print(th[["run_type", "threshold", "common_moments", "made_X", "made_other", "no_run", "made_X_rate",
              "share_of_type_runs_in_common"]].round(4).to_string(index=False))
    print()
    print(summ.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
