"""
Baselines for the pre-run models (milestone 2).

    python scripts/baselines.py

A  trajectory: constant velocity, global mean path, per-type mean path (ADE/FDE in m, test matches)
B  run type:   class prior vs LightGBM on start-of-run features (group-CV over matches)
C  value:      base rate vs LightGBM (+ run type) for retention and danger>0 (group-CV)
Only start-of-run columns of run_features are used (no *_end columns, no xthreat/received).
"""
import os
import sys
import warnings

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import GroupKFold

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from obrdm.config import OPEN_V2
from obrdm.data.runs import H, build_light, match_split

warnings.filterwarnings("ignore")
FEATS = ["x_start", "y_start", "separation_start", "last_defensive_line_x_start",
         "delta_to_last_defensive_line_start", "last_defensive_line_height_start",
         "inside_defensive_shape_start", "distance_to_player_in_possession_start",
         "player_in_possession_x_start", "player_in_possession_y_start", "n_opponents_ahead_start",
         "game_state", "team_score", "opponent_team_score", "period", "minute_start"]
CAT = ["team_in_possession_phase_type", "team_out_of_possession_phase_type", "player_position"]


def pad(paths):
    out = np.full((len(paths), H, 2), np.nan)
    for i, p in enumerate(paths):
        out[i, :min(len(p), H)] = p[:H]
    return out


def traj_metrics(pred, tgt):
    err = np.linalg.norm(pred - tgt, axis=-1)            # nan beyond run end
    ade = np.nanmean(err, axis=1)
    fde = np.array([e[~np.isnan(e)][-1] for e in err])
    return ade.mean(), fde.mean()


def trajectory(light, train_m, test_m):
    tr = [r for r in light if r["match_id"] in train_m]
    te = [r for r in light if r["match_id"] in test_m]
    ytr, yte = pad([r["target"] for r in tr]), pad([r["target"] for r in te])
    t = np.arange(H)[None, :, None] / 10.0
    res = {"constant_velocity": traj_metrics(np.stack([r["vel"] for r in te])[:, None, :] * t, yte)}
    res["global_mean_path"] = traj_metrics(np.broadcast_to(np.nanmean(ytr, 0), yte.shape), yte)
    ttr = np.array([r["type_id"] for r in tr])
    tte = np.array([r["type_id"] for r in te])
    mean_by_type = {k: np.nanmean(ytr[ttr == k], 0) for k in np.unique(ttr)}
    res["per_type_mean_path (uses type)"] = traj_metrics(np.stack([mean_by_type[k] for k in tte]), yte)
    print(f"\nA. trajectory, {len(te)} test runs (m)")
    for k, (a, f) in res.items():
        print(f"  {k:32s} ADE {a:5.2f}  FDE {f:5.2f}")


def feature_table(light):
    lab = pd.read_pickle(OPEN_V2 / "run_labels.pkl")
    lab["match_id"] = lab["match_id"].astype(str)
    df = pd.DataFrame(light)[["match_id", "event_id", "type_id", "retained", "danger"]].merge(
        lab[["match_id", "event_id"] + FEATS + CAT], on=["match_id", "event_id"], how="left")
    for c in FEATS:
        df[c] = df[c].astype(float) if c != "game_state" else df[c].astype("category")
    for c in CAT:
        df[c] = df[c].astype("category")
    return df


def cv_predict(df, cols, target, multiclass=False, folds=5):
    """Out-of-fold predictions with matches kept together."""
    n_cls = df[target].nunique()
    oof = np.zeros((len(df), n_cls)) if multiclass else np.zeros(len(df))
    params = dict(n_estimators=200, learning_rate=0.05, num_leaves=15, min_child_samples=20,
                  subsample=0.8, subsample_freq=1, colsample_bytree=0.8, verbose=-1)
    for tr, te in GroupKFold(folds).split(df, groups=df["match_id"]):
        m = lgb.LGBMClassifier(**params)
        m.fit(df.iloc[tr][cols], df.iloc[tr][target])
        p = m.predict_proba(df.iloc[te][cols])
        oof[te] = p if multiclass else p[:, 1]
    return oof


def binary_report(name, y, p, base):
    print(f"  {name:28s} AUC {roc_auc_score(y, p):.3f}  logloss {log_loss(y, np.clip(p, 1e-4, 1-1e-4)):.4f}"
          f"  Brier {brier_score_loss(y, p):.4f}  (base-rate logloss {log_loss(y, np.full(len(y), base)):.4f})")


def classification(df):
    cols = FEATS + CAT
    y = df["type_id"].values
    oof = cv_predict(df, cols, "type_id", multiclass=True)
    prior = np.bincount(y) / len(y)
    print(f"\nB. run type, {len(df)} runs, 5-fold group CV")
    print(f"  prior   top1 {prior.max():.3f}  NLL {-np.log(prior[y]).mean():.3f}")
    top3 = (np.argsort(-oof, 1)[:, :3] == y[:, None]).any(1).mean()
    print(f"  LightGBM top1 {(oof.argmax(1) == y).mean():.3f}  top3 {top3:.3f}  "
          f"NLL {-np.log(np.clip(oof[np.arange(len(y)), y], 1e-6, 1)).mean():.3f}")

    print("\nC. value (features + run type), 5-fold group CV")
    d = df.copy()
    d["type_cat"] = d["type_id"].astype("category")
    vcols = cols + ["type_cat"]
    v = d[d["retained"].notna()].reset_index(drop=True)
    binary_report("retention", v["retained"].astype(int), cv_predict(v, vcols, "retained"), v["retained"].mean())
    d["danger_bin"] = (d["danger"] > 0).astype(int)
    binary_report("danger>0 (shot or goal)", d["danger_bin"], cv_predict(d, vcols, "danger_bin"), d["danger_bin"].mean())
    # how much of it is just the run type?
    binary_report("  danger>0, type only", d["danger_bin"], cv_predict(d, ["type_cat"], "danger_bin"), d["danger_bin"].mean())
    binary_report("  retention, type only", v["retained"].astype(int), cv_predict(v, ["type_cat"], "retained"), v["retained"].mean())


if __name__ == "__main__":
    light = build_light()
    train_m, val_m, test_m = match_split([r["match_id"] for r in light])
    print(f"{len(light)} runs; test matches {test_m}")
    trajectory(light, set(train_m + val_m), set(test_m))
    classification(feature_table(light))
