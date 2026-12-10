"""
Evaluate the combined scorer on the test matches and plot example situations.

    python scripts/score_runs.py [--n_plots 8]

Writes runs/scorer/summary.json and runs/scorer/situation_*.png.
Checks (all on the test matches):
  1. does the predicted value of the CHOSEN run type rank the real outcome? (AUC vs shot/goal, Spearman vs the
     realised xpass*xthreat)
  2. how often is the chosen type the top-ranked / top-3 by value, and how much value would the best type add
  3. predicted value of each type averaged over all situations vs the observed value of runs that chose it
     (the gap is the selection effect)
Caches under data/open_v2 are written by our own scripts, not untrusted input.
"""
import argparse
import json
import os
import sys

import matplotlib
import numpy as np
import torch
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.dirname(__file__))
from obrdm.viz.pitch import plot_soccer_pitch
from obrdm.data.runs import build_stacked, collate, match_split
from obrdm.scoring.scorer import RunScorer, xthreat_scale
from train_value import collate_v, target_table

TYPES = sorted(["run_ahead_of_the_ball", "support", "coming_short", "dropping_off", "cross_receiver",
                "behind", "pulling_wide", "overlap", "pulling_half_space", "underlap"])
OUT = "runs/scorer"


def plot_situation(rec, sc, i, path):
    """Last pre-run frame, top-3 types by value (predicted path to predicted duration) and the actual run."""
    x = rec["stk"]["x"][-int(rec["stk"]["n_nodes"][-1]):].numpy()
    runner = x[x[:, 8] > 0.5][0, :2]
    ball = x[x[:, 9] > 0.5][0, :2]
    others = x[(x[:, 8] < 0.5) & (x[:, 9] < 0.5), :2]
    fig, ax = plot_soccer_pitch()
    ax.scatter(others[:, 0], others[:, 1], c="dimgray", s=60, zorder=3)
    ax.scatter(*ball, c="white", edgecolors="k", s=80, zorder=4)
    ax.scatter(*runner, c="gold", edgecolors="k", s=160, zorder=5)
    tgt = rec["target"].numpy()[:80] + runner
    ax.plot(tgt[:, 0], tgt[:, 1], "k--", lw=2.5, zorder=6, label=f"actual: {TYPES[rec['type_id']]}")
    for rank, t in enumerate(np.argsort(-sc["plausible_value"][i].numpy())[:3]):
        n = int(np.clip(round(float(sc["duration"][i, t])), 5, 80))
        p = sc["paths"][i, t, :n].numpy() + runner
        ax.plot(p[:, 0], p[:, 1], lw=3 - rank * 0.6, zorder=6 - rank,
                label=f"#{rank + 1} {TYPES[t]}  ret {sc['retention'][i, t]:.2f}  xT {sc['xthreat'][i, t]:.3f}  "
                      f"p(type) {sc['p_type'][i, t]:.2f}")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.02), fontsize=8)
    fig.savefig(path, dpi=110, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_plots", type=int, default=8)
    ap.add_argument("--min_prob", type=float, default=0.15, help="plausible = Model B probability at least this")
    ap.add_argument("--top_k", type=int, default=0, help="if > 0, plausible = Model B's top-k types instead")
    ap.add_argument("--traj", default="a1_runner_s2", help="trajectory model (run name under runs/)")
    ap.add_argument("--knn", type=int, default=6)
    ap.add_argument("--stride", type=int, default=2)
    a = ap.parse_args()
    global OUT
    if a.traj != "a1_runner_s2":
        OUT = f"runs/scorer_{a.traj.replace('/', '_')}"
    os.makedirs(OUT, exist_ok=True)

    data = build_stacked(a.knn, 8, a.stride)
    train_m, _, test_m = match_split([r["match_id"] for r in data])
    tgt = target_table()
    for r in data:
        t = tgt.loc[(r["match_id"], r["event_id"])]
        r["xpass"], r["xt"] = float(t["xpass_completion"]), float(t["xthreat"])
    train = [r for r in data if r["match_id"] in set(train_m)]
    test = [r for r in data if r["match_id"] in set(test_m)]
    scorer = RunScorer(xthreat_scale(train), traj=a.traj, top_k=a.top_k, min_prob=None if a.top_k else a.min_prob)

    parts = []
    for b in DataLoader(test, batch_size=64, shuffle=False, collate_fn=collate_v):
        parts.append(scorer.score(b))
    sc = {k: torch.cat([p[k] for p in parts]) for k in parts[0]}
    chosen = torch.tensor([r["type_id"] for r in test])
    ar = torch.arange(len(test))
    val_ch = sc["value"][ar, chosen].numpy()
    danger = np.array([r["danger"] for r in test])
    realised = np.array([r["xpass"] * r["xt"] for r in test])
    ok = ~np.isnan(realised)

    pv = sc["plausible_value"]                                  # value among plausible types, -1 elsewhere
    in_set = sc["plausible"][ar, chosen].numpy()                # chosen type is among Model B's top-k
    rank = (pv > sc["value"][ar, chosen][:, None]).sum(1).numpy()      # 0 = chosen is the best plausible type
    best = pv.max(1).values.numpy()
    res = dict(
        n_test=len(test),
        outcome_check=dict(
            auc_chosen_value_vs_shot_or_goal=float(roc_auc_score(danger > 0, val_ch)),
            spearman_chosen_value_vs_realised=float(spearmanr(val_ch[ok], realised[ok])[0]),
            auc_typical_value_vs_shot_or_goal=float(roc_auc_score(danger > 0, sc["typical_value"].numpy())),
        ),
        recommendation=dict(
            rule=f"top-{a.top_k}" if a.top_k else f"p >= {a.min_prob}",
            mean_plausible_set_size=float(sc["plausible"].float().sum(1).mean()), chosen_in_plausible_set=float(in_set.mean()),
            # the rest are over the runs whose chosen type is in the plausible set
            chosen_is_best_plausible=float((rank[in_set] == 0).mean()),
            mean_value_chosen=float(val_ch[in_set].mean()), mean_value_best_plausible=float(best[in_set].mean()),
            mean_gain_best_vs_chosen=float((best - val_ch)[in_set].mean()),
            recommended_type_share={TYPES[t]: float((pv.argmax(1) == t).float().mean()) for t in range(10)},
            chosen_type_share={TYPES[t]: float((chosen == t).float().mean()) for t in range(10)},
        ),
        per_type=[dict(type=TYPES[t], n_chosen=int((chosen == t).sum()),
                       predicted_value_if_everyone_chose=float(sc["value"][:, t].mean()),
                       predicted_value_where_chosen=float(sc["value"][chosen == t, t].mean()),
                       realised_value_where_chosen=float(np.nanmean(realised[(chosen == t).numpy()])))
                  for t in range(10)],
    )
    json.dump(res, open(os.path.join(OUT, "summary.json"), "w"), indent=1)
    print(json.dumps(res, indent=1))

    gain = np.where(in_set, best - val_ch, -1)
    pick = list(np.argsort(-gain)[:a.n_plots // 2]) + list(np.random.default_rng(0).choice(len(test), a.n_plots // 2))
    for k, i in enumerate(pick):
        plot_situation(test[i], sc, int(i), os.path.join(OUT, f"situation_{k:02d}.png"))
    print(f"wrote {len(pick)} plots to {OUT}")


if __name__ == "__main__":
    main()
