"""
Stage 1a: gradient boosting on hand-built features, P(run starts in the next 1 s) at each grid moment.

    python scripts/train_stage1a.py

Model settings start from common-run-moments-modeling (HistGradientBoostingClassifier, max_iter 100, 15 leaves,
min 80 per leaf, l2 5). A small grid around them is tried; the one with the lowest log loss on the 3 val matches
is kept. Trained on the 14 train matches only; metrics are reported on val and the 3 test matches.

Writes runs/stage1a/: model.joblib, summary.json (settings, metrics), per_match.csv, calibration.csv and
scores.parquet (p_run for every grid row; in-sample on train matches). Features are cached in
data/grid/features_1a.parquet.
"""
import itertools
import json
import os
import sys
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from obrdm.config import DATA, RUNS
from obrdm.features.handbuilt import CATEGORICAL, NUMERIC, match_features
from obrdm.models.stage1_metrics import calibration_table, per_match_metrics, stage1_metrics

GRID = DATA / "grid"
OUT = RUNS / "stage1a"
KEY = ["match_id", "frame_id", "player_id"]
BASE = dict(max_iter=100, max_leaf_nodes=15, min_samples_leaf=80, l2_regularization=5, random_state=42)
SEARCH = dict(max_iter=[100, 200, 400], max_leaf_nodes=[15, 31], learning_rate=[0.05, 0.1])


def features(vel_end=10):
    path = GRID / ("features_1a.parquet" if vel_end == 10 else f"features_1a_vel{vel_end}.parquet")
    grid = pd.read_parquet(GRID / "moments.parquet")
    if path.exists():
        f = pd.read_parquet(path)
        if len(f) == len(grid):
            return f
    parts = []
    for mid, g in grid.groupby("match_id"):
        t0 = time.time()
        parts.append(match_features(mid, g, vel_end))
        print(f"features {mid}: {len(g)} rows, {time.time() - t0:.0f}s", flush=True)
    f = pd.concat(parts).sort_index()
    f["run_event_id"] = f.run_event_id.astype("string")
    f.to_parquet(path)
    return f


def design(df, columns=None):
    x = df[NUMERIC + CATEGORICAL].copy()
    x[CATEGORICAL] = x[CATEGORICAL].fillna("unknown").astype(str)
    x = pd.get_dummies(x, columns=CATEGORICAL, dtype=float)
    return x if columns is None else x.reindex(columns=columns, fill_value=0.0)


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--vel_end", type=int, default=10,
                    help="velocities from t-vel_end-10 to t-vel_end (10: original lag; 1: same span as stage 1b)")
    a = ap.parse_args()
    global OUT
    if a.vel_end != 10:
        OUT = RUNS / f"stage1a_vel{a.vel_end}"
    OUT.mkdir(parents=True, exist_ok=True)
    df = features(a.vel_end)
    y = df.run_starts_next_1s.astype(int)
    tr, va, te = (df.split == s for s in ("train", "val", "test"))
    x_tr = design(df[tr])
    cols = x_tr.columns.tolist()
    x_all = design(df, cols)
    print(f"train {tr.sum()} rows ({y[tr].mean():.4f} positive), val {va.sum()}, test {te.sum()}", flush=True)

    trials = []
    for values in itertools.product(*SEARCH.values()):
        params = dict(BASE, **dict(zip(SEARCH, values)))
        m = HistGradientBoostingClassifier(**params).fit(x_tr, y[tr])
        mv = stage1_metrics(y[va], m.predict_proba(x_all[va])[:, 1])
        trials.append(dict(params=params, val=mv))
        print({k: params[k] for k in SEARCH}, f"val log loss {mv['log_loss']:.5f} AP {mv['average_precision']:.4f}",
              flush=True)
    best = min(trials, key=lambda t: t["val"]["log_loss"])
    model = HistGradientBoostingClassifier(**best["params"]).fit(x_tr, y[tr])
    df["p_run"] = model.predict_proba(x_all)[:, 1]

    summary = dict(model="HistGradientBoostingClassifier", vel_end=a.vel_end, params=best["params"], search=trials,
                   features=dict(numeric=NUMERIC, categorical=CATEGORICAL, columns=cols),
                   train=stage1_metrics(y[tr], df.p_run[tr]), val=stage1_metrics(y[va], df.p_run[va]),
                   test=stage1_metrics(y[te], df.p_run[te]),
                   test_match_mean=per_match_metrics(df[te]).drop(columns="match_id").mean().to_dict())
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
    per = per_match_metrics(df).merge(df[["match_id", "split"]].drop_duplicates(), on="match_id")
    per.to_csv(OUT / "per_match.csv", index=False)
    pd.concat([calibration_table(y[s], df.p_run[s]).assign(split=n) for n, s in (("val", va), ("test", te))]
              ).to_csv(OUT / "calibration.csv", index=False)
    df[KEY + ["split", "p_run"]].to_parquet(OUT / "scores.parquet", index=False)
    joblib.dump(dict(model=model, columns=cols, numeric=NUMERIC, categorical=CATEGORICAL), OUT / "model.joblib")
    print("best", {k: best["params"][k] for k in SEARCH})
    for s in ("val", "test"):
        print(s, {k: round(v, 4) for k, v in summary[s].items()})


if __name__ == "__main__":
    main()
