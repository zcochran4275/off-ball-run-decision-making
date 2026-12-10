"""
Phase 6: player x run type summaries, reported separately for the 3 test matches (out-of-sample probabilities)
and for all 20 matches (in-sample on the 14 train matches) (decision Q1).

    python scripts/player_summaries.py [--min_common 20] [--plots 3]

Writes runs/players/:
    summary_test.csv, summary_all.csv   one row per player x run type (columns: obrdm.players.summary)
    missed_moments.parquet              every common-X moment with no run, with the optimal type and value and
                                        `route_row` into runs/scored_moments/optimal_routes.npy
    scatter_<scope>.html                actual / expected against mean value gap, one view per run type
    missed/<scope>_<type>_<player>.png  for the players with the most missed moments per type, their
                                        --per_plot highest-P(X) missed moments with the optimal route
"""
import argparse
import os
import sys

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import plotly.graph_objects as go

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from obrdm.config import RUN_TYPES, RUNS
from obrdm.players.summary import join_scores, missed_moments, summarize
from obrdm.viz.pitch import plot_soccer_pitch

OUT = RUNS / "players"
SCORED = RUNS / "scored_moments"
COLORS = dict(zip(RUN_TYPES, plt.get_cmap("tab10").colors))


def scatter(s, path, min_common):
    s = s[s.common_moments >= min_common]
    fig = go.Figure()
    for k, t in enumerate(RUN_TYPES):
        d = s[s.run_type == t]
        fig.add_trace(go.Scatter(
            x=d.actual_to_expected_ratio, y=d.mean_value_gap, mode="markers", visible=(k == 0), name=t,
            marker=dict(size=np.sqrt(d.common_moments) * 2, color=d.mean_run_xthreat.fillna(0), colorscale="Viridis",
                        showscale=True, colorbar=dict(title="mean xThreat<br>of runs made")),
            text=[f"{r.player_name} ({r.primary_position})<br>common {r.common_moments}, made {r.actual_runs}, "
                  f"expected {r.expected_runs:.1f}<br>made other {r.made_other}, missed {r.missed}<br>"
                  f"value gap {r.mean_value_gap:.4f}" for r in d.itertuples()], hoverinfo="text"))
    buttons = [dict(label=t, method="update", args=[{"visible": [i == k for i in range(len(RUN_TYPES))]},
                                                    {"title": f"{t}: players with >= {min_common} common moments"}])
               for k, t in enumerate(RUN_TYPES)]
    fig.update_layout(updatemenus=[dict(buttons=buttons, x=0, y=1.15, xanchor="left")],
                      title=f"{RUN_TYPES[0]}: players with >= {min_common} common moments",
                      xaxis_title="actual / expected runs in common moments",
                      yaxis_title="mean value gap (optimal - what was done)", height=650)
    fig.write_html(path, include_plotlyjs="cdn")


def missed_plot(m, routes, path, title):
    fig, ax = plot_soccer_pitch()
    for r in m.itertuples():
        route = routes[r.route_row].astype(float)
        route = route[np.isfinite(route).all(1)] + [r.origin_x, r.origin_y]
        ax.plot(route[:, 0], route[:, 1], color=COLORS[r.optimal_type], lw=1.6, alpha=0.85, zorder=5)
        ax.scatter(r.origin_x, r.origin_y, color=COLORS[r.optimal_type], edgecolors="k", s=35, zorder=6)
    for t in m.optimal_type.unique():
        ax.plot([], [], color=COLORS[t], lw=3, label=f"optimal: {t} ({(m.optimal_type == t).sum()})")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.02), ncol=2, fontsize=8)
    ax.set_title(title + "  (attacking left to right)", fontsize=10)
    fig.savefig(path, dpi=110, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--min_common", type=int, default=20, help="min common moments to appear in the scatter")
    ap.add_argument("--plots", type=int, default=3, help="players per run type and scope with missed-moment plots")
    ap.add_argument("--per_plot", type=int, default=40, help="missed moments drawn per plot (highest P(X))")
    a = ap.parse_args()
    (OUT / "missed").mkdir(parents=True, exist_ok=True)
    common = pd.read_parquet(RUNS / "common_moments" / "moments.parquet")
    scored = pd.read_parquet(SCORED / "moments.parquet").reset_index(names="route_row")
    runs = pd.read_parquet(SCORED / "runs.parquet")
    df = join_scores(common, scored, runs).merge(scored[["match_id", "frame_id", "player_id", "route_row"]],
                                                on=["match_id", "frame_id", "player_id"])
    routes = np.load(SCORED / "optimal_routes.npy", mmap_mode="r")

    missed = missed_moments(df).merge(df[["match_id", "frame_id", "player_id", "route_row"]],
                                      on=["match_id", "frame_id", "player_id"])
    missed.to_parquet(OUT / "missed_moments.parquet", index=False)
    for scope, rows in (("test", df.split == "test"), ("all", slice(None))):
        s = summarize(df[rows], scope)
        s.to_csv(OUT / f"summary_{scope}.csv", index=False)
        scatter(s, OUT / f"scatter_{scope}.html", a.min_common if scope == "all" else max(5, a.min_common // 6))
        ms = missed if scope == "all" else missed[missed.split == "test"]
        for t in RUN_TYPES:
            top = s[s.run_type == t].nlargest(a.plots, "missed")
            for r in top.itertuples():
                m = ms[(ms.run_type == t) & (ms.player_id == r.player_id)].nlargest(a.per_plot, "p_X")
                missed_plot(m, routes, OUT / "missed" / f"{scope}_{t}_{r.player_id}.png",
                            f"{r.player_name}: {len(m)} of {r.missed} missed common '{t}' moments, highest P(X) ({scope} matches)")
        print(f"\n{scope}: {len(s)} player x type rows")
        show = s[s.common_moments >= (a.min_common if scope == "all" else 5)]
        tab = show.groupby("run_type").agg(players=("player_id", "size"), common=("common_moments", "sum"),
                                           made_X=("actual_runs", "sum"), expected=("expected_runs", "sum"),
                                           made_other=("made_other", "sum"), missed=("missed", "sum"),
                                           median_ratio=("actual_to_expected_ratio", "median"),
                                           median_value_gap=("mean_value_gap", "median"))
        print(tab.round(3).to_string())


if __name__ == "__main__":
    main()
