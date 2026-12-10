"""
Phase 5: the optimal run at every grid moment, and the comparison with what was actually done.

    python scripts/score_moments.py

1. Every grid moment (window ending at the moment): RunScorer with the retrained models (A f2_early, B b1_runner,
   C c2_xthreat, plausible = Model B >= 0.15, the most likely type always counts). For each type: p_type,
   retention, xthreat, value = retention x xthreat, predicted duration; the optimal type (best value among the
   plausible ones), its value, typical_value (= sum over types of p_type x value) and its route.
2. Every actual run at its exact start (the prerun cache windows): the same quantities, plus Model A's route for the
   actual type against the actual route (ADE / FDE over the real run length, capped at 80 frames), and the
   optimal type's route against the actual route.
3. Shift check: for runs that land on a grid moment, the grid-moment scores against the exact-start scores.

Writes runs/scored_moments/: moments.parquet, runs.parquet, routes_common.npz (all 10 routes for every moment
that is common for some type, float16), optimal_routes.npy (optimal route for every scored moment, float16),
shift_check.json.
"""
import json
import os
import sys

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.dirname(__file__))
from obrdm.config import DATA, RUN_TYPES, RUNS
from obrdm.data.runs import H, build_stacked, collate, match_split
from obrdm.scoring.scorer import RunScorer, xthreat_scale
from train_stage1b import collate as collate_w, records
from train_value import target_table

OUT = RUNS / "scored_moments"
KEY = ["match_id", "frame_id", "player_id"]
T = len(RUN_TYPES)


def runner_last_pos(stk_list):
    """Runner (x, y) at the last frame of each window: routes are offsets from this point."""
    out = []
    for s in stk_list:
        n = int(s["n_nodes"][-1])
        x = s["x"][-n:]
        out.append(x[x[:, 8] > 0.5][0, :2])
    return torch.stack(out)


def cut(paths, duration):
    """Paths [N, T, H, 2] with frames after the predicted duration set to NaN."""
    n = duration.round().clamp(1, H).long()
    mask = torch.arange(H)[None, None, :] >= n[..., None]
    p = paths.clone()
    p[mask] = float("nan")
    return p


def table(sc, prefix_cols):
    cols = {}
    for k in ("p_type", "retention", "xthreat", "value", "duration"):
        for t, name in enumerate(RUN_TYPES):
            cols[f"{k}_{name}"] = sc[k][:, t].numpy()
    for t, name in enumerate(RUN_TYPES):
        cols[f"plausible_{name}"] = sc["plausible"][:, t].numpy()
    best = sc["plausible_value"].argmax(1)
    cols.update(optimal_type_id=best.numpy(), optimal_type=np.array(RUN_TYPES)[best.numpy()],
                optimal_value=sc["value"].gather(1, best[:, None])[:, 0].numpy(),
                typical_value=sc["typical_value"].numpy(), plausible_set_size=sc["plausible"].sum(1).numpy())
    return pd.DataFrame({**prefix_cols, **cols})


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    runs = build_stacked(6, 8, 2)
    train_m, _, _ = match_split([r["match_id"] for r in runs])
    tgt = target_table()
    for r in runs:
        t = tgt.loc[(r["match_id"], r["event_id"])]
        r["xpass"], r["xt"] = float(t["xpass_completion"]), float(t["xthreat"])
    scale = xthreat_scale([r for r in runs if r["match_id"] in set(train_m)])
    scorer = RunScorer(scale, device=device, traj="f2_early", typ="b1_runner", value="c2_xthreat", min_prob=0.15)
    print(f"xthreat scale {scale:.4f}", flush=True)
    (OUT / "scorer.json").write_text(json.dumps(dict(xt_scale=scale, traj="f2_early", typ="b1_runner", value="c2_xthreat",
                                                 min_prob=0.15, run_start="stage1b"), indent=2))

    # ---- 1. grid moments ----
    grid = pd.read_parquet(DATA / "grid" / "moments.parquet")
    common = pd.read_parquet(RUNS / "common_moments" / "moments.parquet",
                             columns=KEY + [f"common_{t}" for t in RUN_TYPES])
    common_any = common.set_index(KEY)[[f"common_{t}" for t in RUN_TYPES]].any(axis=1)
    labels = grid.run_starts_next_1s.astype(int)
    tables, opt_routes, common_routes, common_index = [], [], [], []
    for m in sorted(grid.match_id.unique()):
        recs = records(m, labels)
        for i in range(0, len(recs), 2048):
            chunk = recs[i:i + 2048]
            parts = [scorer.score(b) for b in DataLoader(chunk, batch_size=128, collate_fn=collate_w)]
            sc = {k: torch.cat([p[k] for p in parts]) for k in parts[0]}
            idx = np.array([r["index"] for r in chunk])
            pos = runner_last_pos([r["stk"] for r in chunk])
            tab = table(sc, dict(index=idx, origin_x=pos[:, 0].numpy(), origin_y=pos[:, 1].numpy()))
            paths = cut(sc["paths"], sc["duration"])                       # [n, T, H, 2]
            best = torch.as_tensor(tab.optimal_type_id.to_numpy())
            opt_routes.append(paths[torch.arange(len(best)), best].half().numpy())
            keys = pd.MultiIndex.from_frame(grid.loc[idx, KEY])
            is_common = common_any.reindex(keys).fillna(False).to_numpy()
            common_routes.append(paths[torch.as_tensor(is_common)].half().numpy())
            common_index.append(idx[is_common])
            tables.append(tab)
        print(m, len(recs), flush=True)
    mom = pd.concat(tables, ignore_index=True)
    mom = grid.loc[mom["index"], KEY + ["split", "run_starts_next_1s", "run_type", "run_event_id"]].reset_index(
        drop=True).join(mom)
    mom.to_parquet(OUT / "moments.parquet", index=False)
    np.save(OUT / "optimal_routes.npy", np.concatenate(opt_routes))
    np.savez_compressed(OUT / "routes_common.npz", index=np.concatenate(common_index),
                        paths=np.concatenate(common_routes))
    print(len(mom), "moments scored;", sum(len(c) for c in common_index), "common moments with all routes", flush=True)

    # ---- 2. actual runs at their exact start ----
    parts = [scorer.score(b) for b in DataLoader(runs, batch_size=64, collate_fn=collate)]
    sc = {k: torch.cat([p[k] for p in parts]) for k in parts[0]}
    n = len(runs)
    ar = torch.arange(n)
    actual = torch.tensor([r["type_id"] for r in runs])
    L = torch.tensor([min(len(r["target"]), H) for r in runs])
    target = torch.full((n, H, 2), float("nan"))
    for i, r in enumerate(runs):
        target[i, :L[i]] = r["target"][:L[i]]

    def ade_fde(pred):
        err = (pred - target).norm(dim=-1)                                 # NaN past the real length
        return torch.nanmean(err, 1).numpy(), err[ar, L - 1].numpy()

    tab = table(sc, dict(match_id=[r["match_id"] for r in runs], event_id=[r["event_id"] for r in runs],
                         actual_type=np.array(RUN_TYPES)[actual.numpy()], duration_actual=L.numpy(),
                         xpass=[r["xpass"] for r in runs], xthreat_event=[r["xt"] for r in runs]))
    tab["split"] = np.where(tab.match_id.isin(train_m), "train",
                            np.where(tab.match_id.isin(match_split(tab.match_id)[1]), "val", "test"))
    tab["actual_value"] = sc["value"][ar, actual].numpy()
    tab["actual_in_plausible"] = sc["plausible"][ar, actual].numpy()
    tab["value_gap"] = tab.optimal_value - tab.actual_value
    tab["actual_is_optimal"] = tab.optimal_type == tab.actual_type
    tab["route_ade_actual_type"], tab["route_fde_actual_type"] = ade_fde(sc["paths"][ar, actual])
    best = torch.as_tensor(tab.optimal_type_id.to_numpy())
    tab["route_ade_optimal_type"], tab["route_fde_optimal_type"] = ade_fde(sc["paths"][ar, best])
    tab.to_parquet(OUT / "runs.parquet", index=False)

    # ---- 3. grid moment vs exact start, for runs on the grid ----
    j = mom.dropna(subset=["run_event_id"]).merge(tab, left_on=["match_id", "run_event_id"],
                                                  right_on=["match_id", "event_id"], suffixes=("_grid", "_start"))
    pg = j[[f"p_type_{t}_grid" for t in RUN_TYPES]].to_numpy()
    ps = j[[f"p_type_{t}_start" for t in RUN_TYPES]].to_numpy()
    act = j.actual_type.map({t: i for i, t in enumerate(RUN_TYPES)}).to_numpy()
    rows = np.arange(len(j))
    shift = dict(
        runs_compared=int(len(j)),
        top1_actual_type_at_grid_moment=float((pg.argmax(1) == act).mean()),
        top1_actual_type_at_exact_start=float((ps.argmax(1) == act).mean()),
        same_argmax_type=float((pg.argmax(1) == ps.argmax(1)).mean()),
        mean_abs_diff_p_type=float(np.abs(pg - ps).sum(1).mean() / 2),       # total variation distance
        same_optimal_type=float((j.optimal_type_grid == j.optimal_type_start).mean()),
        value_actual_type_grid_vs_start_corr=float(np.corrcoef(
            j[[f"value_{t}_grid" for t in RUN_TYPES]].to_numpy()[rows, act],
            j[[f"value_{t}_start" for t in RUN_TYPES]].to_numpy()[rows, act])[0, 1]),
    )
    (OUT / "shift_check.json").write_text(json.dumps(shift, indent=2))
    te = tab[tab.split == "test"]
    print("runs scored", len(tab), "| test ADE actual type", round(np.nanmean(te.route_ade_actual_type), 3),
          "FDE", round(np.nanmean(te.route_fde_actual_type), 3),
          "| actual is optimal", round(te.actual_is_optimal.mean(), 3), "| mean value gap", round(te.value_gap.mean(), 4))
    print(json.dumps(shift, indent=2))


if __name__ == "__main__":
    main()
