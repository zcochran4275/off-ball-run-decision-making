"""
Shape, length and direction of runs per run type: observed vs Model A predictions.

    python scripts/analyze_run_shapes.py [--traj a1_runner_s2]

Features describe a run's path (offsets from the runner's last pre-run position, attacking left to right,
lateral mirrored so + is toward the centre of the pitch):
  dur_s, path_len, disp, straightness, fwd, lat_in, abs_lat, heading_deg (0 forward, 90 toward centre, 180 back),
  mean_speed, turn_deg (heading change between the first and last third of the path).

Sources compared (predictions on the test matches only, observed on all matches and on test):
  observed_all, observed_test, pred (true type, predicted duration), pred_truedur (true type, true duration).
Also: the share of feature variance explained by run type (eta^2) for observed vs predicted, and how much the
predicted features move when only the run type is changed in the same situation (type sensitivity).
Outputs: runs/shape_analysis/<traj>/{features_by_type.csv, eta2.csv, type_sensitivity.csv, *.png}.
Caches under data/open_v2 are written by our own scripts, not untrusted input.
"""
import argparse
import os
import sys

import matplotlib
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from obrdm.data.runs import build_stacked, collate, match_split
from obrdm.scoring.scorer import load_traj

TYPES = sorted(["run_ahead_of_the_ball", "support", "coming_short", "dropping_off", "cross_receiver",
                "behind", "pulling_wide", "overlap", "pulling_half_space", "underlap"])
FEATS = ["dur_s", "path_len", "disp", "straightness", "fwd", "lat_in", "abs_lat", "heading_deg", "mean_speed",
         "turn_deg"]
OUT = "runs/shape_analysis"


def path_features(P, side):
    """P: [n, 2] offsets (x forward, y raw); side: +1/-1 so that side * y is toward the centre line."""
    n = len(P)
    Q = np.concatenate([np.zeros((1, 2)), P * np.array([1.0, side])])      # mirror so + y is toward the centre
    step = np.diff(Q, axis=0)
    plen = np.linalg.norm(step, axis=1).sum()
    end = Q[-1]
    disp = np.linalg.norm(end)
    k = max(n // 3, 1)
    a, b = Q[k] - Q[0], Q[-1] - Q[-1 - k]
    turn = np.degrees(np.arctan2(a[0] * b[1] - a[1] * b[0], a @ b)) if np.linalg.norm(a) > 1e-6 and np.linalg.norm(b) > 1e-6 else 0.0
    return dict(dur_s=n / 10, path_len=plen, disp=disp, straightness=disp / max(plen, 1e-6), fwd=end[0],
                lat_in=end[1], abs_lat=abs(end[1]), heading_deg=np.degrees(np.arctan2(end[1], end[0])),
                mean_speed=plen / (n / 10), turn_deg=abs(turn))


def runner_y(rec):
    x = rec["stk"]["x"][-int(rec["stk"]["n_nodes"][-1]):].numpy()
    return float(x[x[:, 8] > 0.5][0, 1])


def eta2(df, col):
    """Share of variance in `col` explained by run type."""
    g = df.groupby("type")[col]
    ss_b = (g.count() * (g.mean() - df[col].mean()) ** 2).sum()
    return ss_b / ((df[col] - df[col].mean()) ** 2).sum()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--traj", default="a1_runner_s2")
    a = ap.parse_args()
    global OUT
    OUT = os.path.join(OUT, a.traj.replace("/", "_"))
    os.makedirs(OUT, exist_ok=True)

    data = build_stacked(6, 8, 2)
    _, _, test_m = match_split([r["match_id"] for r in data])
    test_set = set(test_m)
    model = load_traj(a.traj)

    rows = []
    for r in data:
        n = int(np.clip(min(r["duration"], len(r["target"])), 2, 80))
        side = 1.0 if runner_y(r) < 0 else -1.0
        rows.append(dict(source="observed_all", type=TYPES[r["type_id"]], **path_features(r["target"].numpy()[:n], side)))
        if r["match_id"] in test_set:
            rows.append(dict(source="observed_test", type=TYPES[r["type_id"]], **path_features(r["target"].numpy()[:n], side)))

    test = [r for r in data if r["match_id"] in test_set]
    sens, mean_paths = [], {"observed": {t: [] for t in TYPES}, "pred": {t: [] for t in TYPES}}
    with torch.no_grad():
        for s in range(0, len(test), 64):
            recs = test[s:s + 64]
            b = collate(recs)
            B = len(recs)
            allp, alld = [], []
            for t in range(10):
                out = model(b["enc"], b["enc_lengths"], torch.full((B,), t))
                allp.append(out["paths"][:, 0].numpy())
                alld.append(out["log_dur"].exp().numpy())
            for i, r in enumerate(recs):
                side = 1.0 if runner_y(r) < 0 else -1.0
                n_true = int(np.clip(min(r["duration"], len(r["target"])), 2, 80))
                t = r["type_id"]
                n_pred = int(np.clip(round(float(alld[t][i])), 2, 80))
                rows.append(dict(source="pred", type=TYPES[t], **path_features(allp[t][i][:n_pred], side)))
                rows.append(dict(source="pred_truedur", type=TYPES[t], **path_features(allp[t][i][:n_true], side)))
                # same situation, every type: how much do the features move?
                per_type = pd.DataFrame([path_features(allp[u][i][:int(np.clip(round(float(alld[u][i])), 2, 80))], side)
                                         for u in range(10)])
                sens.append(per_type.std(ddof=0))
                for src, P, nn in (("observed", r["target"].numpy(), n_true), ("pred", allp[t][i], n_pred)):
                    Q = np.concatenate([np.zeros((1, 2)), (P[:nn] * np.array([1.0, side]))])
                    mean_paths[src][TYPES[t]].append(np.pad(Q, ((0, 81 - len(Q)), (0, 0)), mode="edge"))

    df = pd.DataFrame(rows)
    tab = df.groupby(["type", "source"])[FEATS].mean().round(2)
    tab["n"] = df.groupby(["type", "source"]).size()
    tab.to_csv(os.path.join(OUT, "features_by_type.csv"))
    pd.set_option("display.width", 200, "display.max_columns", 30)
    for f in FEATS:
        print(f"\n{f} (mean by type)")
        print(df.pivot_table(index="type", columns="source", values=f, aggfunc="mean")
              [["observed_all", "observed_test", "pred", "pred_truedur"]].round(2).to_string())

    e = pd.DataFrame({src: {f: eta2(d, f) for f in FEATS} for src, d in df.groupby("source")}).round(3)
    e = e[["observed_all", "observed_test", "pred", "pred_truedur"]]
    e.to_csv(os.path.join(OUT, "eta2.csv"))
    print("\nShare of feature variance explained by run type (eta^2)")
    print(e.to_string())

    ss = pd.DataFrame(sens).mean().round(3).to_frame("pred_std_across_types_same_situation")
    ss["observed_std_across_all_runs"] = [df[(df.source == "observed_test")][f].std() for f in FEATS]
    ss.to_csv(os.path.join(OUT, "type_sensitivity.csv"))
    print("\nType sensitivity (std over the 10 types in one situation, averaged) vs overall observed spread")
    print(ss.round(2).to_string())

    # mean paths per type, observed vs predicted
    fig, axes = plt.subplots(1, 2, figsize=(14, 6), sharex=True, sharey=True)
    cmap = plt.get_cmap("tab10")
    for ax, src in zip(axes, ("observed", "pred")):
        for k, t in enumerate(TYPES):
            m = np.mean(mean_paths[src][t], 0)
            ax.plot(m[:, 0], m[:, 1], color=cmap(k), lw=2.5, label=t)
            ax.scatter(*m[-1], color=cmap(k), s=25)
        ax.set_title(f"{src} mean path by run type (test matches)")
        ax.set_xlabel("forward (m)")
        ax.grid(alpha=0.3)
        ax.set_aspect("equal")
    axes[0].set_ylabel("toward centre (m)")
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "mean_paths.png"), dpi=110)
    plt.close(fig)

    # feature bars
    fig, axes = plt.subplots(2, 5, figsize=(22, 8))
    w = 0.27
    for ax, f in zip(axes.ravel(), FEATS):
        for j, src in enumerate(("observed_test", "pred", "pred_truedur")):
            v = df[df.source == src].groupby("type")[f].mean().reindex(TYPES)
            ax.bar(np.arange(10) + (j - 1) * w, v.values, w, label=src)
        ax.set_title(f)
        ax.set_xticks(range(10))
        ax.set_xticklabels([t[:8] for t in TYPES], rotation=60, fontsize=7)
    axes[0, 0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "feature_bars.png"), dpi=100)
    plt.close(fig)

    # forward/lateral endpoints
    fig, axes = plt.subplots(1, 2, figsize=(14, 6), sharex=True, sharey=True)
    for ax, src in zip(axes, ("observed_test", "pred")):
        d = df[df.source == src]
        for k, t in enumerate(TYPES):
            q = d[d.type == t]
            ax.scatter(q.fwd, q.lat_in, s=6, alpha=0.3, color=cmap(k))
            ax.scatter(q.fwd.mean(), q.lat_in.mean(), s=120, color=cmap(k), edgecolors="k", label=t)
        ax.set_title(f"{src}: end point of run")
        ax.set_xlabel("forward (m)")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("toward centre (m)")
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "endpoints.png"), dpi=110)
    plt.close(fig)
    print(f"\nwrote {OUT}")


if __name__ == "__main__":
    main()
