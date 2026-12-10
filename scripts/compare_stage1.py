"""
Compare stage 1a (GBM) and 1b (encoder head) on the same grid rows of the 3 test matches (and val).

    python scripts/compare_stage1.py

Rows: those scored by both (1b skips the ~0.3% of moments with no tracked pre-run frame).
Paired bootstrap: possessions resampled with replacement (moments within a possession are correlated), 1000 times;
reports the 1b - 1a difference with a 95% interval for each metric.
Writes runs/stage1_compare/: summary.json, calibration.png, per_match.csv.
"""
import json
import os
import sys

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from obrdm.config import DATA, RUNS
from obrdm.models.stage1_metrics import calibration_table, per_match_metrics, stage1_metrics

OUT = RUNS / "stage1_compare"
KEY = ["match_id", "frame_id", "player_id"]
METRICS = ["average_precision", "roc_auc", "brier", "log_loss", "top_5pct_run_rate"]


def bootstrap(df, n=1000, seed=0):
    rng = np.random.default_rng(seed)
    groups = df.groupby(["match_id", "possession_event_id"]).indices
    keys = list(groups)
    out = []
    for _ in range(n):
        pick = rng.integers(0, len(keys), len(keys))
        rows = np.concatenate([groups[keys[k]] for k in pick])
        d = df.iloc[rows]
        a, b = stage1_metrics(d.y, d.p_1a), stage1_metrics(d.y, d.p_1b)
        out.append({m: b[m] - a[m] for m in METRICS})
    out = pd.DataFrame(out)
    return {m: dict(mean=float(out[m].mean()), lo=float(out[m].quantile(0.025)), hi=float(out[m].quantile(0.975)))
            for m in METRICS}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    grid = pd.read_parquet(DATA / "grid" / "moments.parquet",
                           columns=KEY + ["split", "possession_event_id", "run_starts_next_1s"])
    a = pd.read_parquet(RUNS / "stage1a" / "scores.parquet").rename(columns={"p_run": "p_1a"})
    b = pd.read_parquet(RUNS / "stage1b" / "scores.parquet").rename(columns={"p_run": "p_1b"})
    df = grid.merge(a[KEY + ["p_1a"]], on=KEY).merge(b[KEY + ["p_1b"]], on=KEY)
    df["y"] = df.run_starts_next_1s.astype(int)
    summary = dict(rows_compared={s: int((df.split == s).sum()) for s in ("val", "test")})
    for s in ("val", "test"):
        d = df[df.split == s].reset_index(drop=True)
        summary[s] = {"1a": stage1_metrics(d.y, d.p_1a), "1b": stage1_metrics(d.y, d.p_1b),
                      "1b_minus_1a": bootstrap(d)}
    te = df[df.split == "test"]
    per = per_match_metrics(te, p="p_1a").add_prefix("1a_").rename(columns={"1a_match_id": "match_id"}).merge(
        per_match_metrics(te, p="p_1b").add_prefix("1b_").rename(columns={"1b_match_id": "match_id"}), on="match_id")
    per.to_csv(OUT / "per_match.csv", index=False)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2))

    fig, ax = plt.subplots(figsize=(5, 5))
    for col, lab in (("p_1a", "1a GBM"), ("p_1b", "1b encoder head")):
        c = calibration_table(te.y, te[col], bins=15)
        ax.plot(c.mean_p, c.observed, "o-", label=lab)
    lim = max(ax.get_xlim()[1], ax.get_ylim()[1])
    ax.plot([0, lim], [0, lim], "k--", lw=0.8)
    ax.set(xlabel="mean predicted P(run starts in next 1 s)", ylabel="observed rate", title="Test matches, 15 quantile bins")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / "calibration.png", dpi=130)

    for s in ("val", "test"):
        print(f"\n{s} ({summary['rows_compared'][s]} rows)")
        t = pd.DataFrame({k: summary[s][k] for k in ("1a", "1b")}).loc[METRICS]
        t["1b-1a [95% CI]"] = [f"{v['mean']:+.4f} [{v['lo']:+.4f}, {v['hi']:+.4f}]" for v in
                               (summary[s]["1b_minus_1a"][m] for m in METRICS)]
        print(t.round(4).to_string())


if __name__ == "__main__":
    main()
