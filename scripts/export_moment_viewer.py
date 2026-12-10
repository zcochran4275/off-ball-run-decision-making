"""
Phase 7: data for the common-moments viewer (viewer/moments.html).

    python scripts/export_moment_viewer.py [--scope test|all] [--step 3]

Reads runs/common_moments/moments.parquet, runs/scored_moments/{moments.parquet, routes_common.npz} and the raw
tracking, and writes viewer/moments_data/:
    index.json        players, matches, run types and one compact row per common moment (common for >= 1 type)
    m_<match>.json    scenes (one per frame, shared by the moments at it): everyone's position at frame t - 1
                      (attacking left to right; player id, x, y, attacking team, carrier, 1 s trail) and the ball.
                      moments: the scene, the player's path from the scene to the end of the run if one was made, Model A routes for the plausible types, the
                      types the moment is common for and the type made, and per type p_type / retention / xThreat /
                      value / predicted duration.
The default scope (the 3 test matches, ~23 MB) is committed so the viewer opens from a fresh clone.
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from obrdm.config import DATA, REPO_ROOT, RUN_TYPES, RUNS
from obrdm.data.download import load_inputs
from obrdm.data.tracking import read_frames

OUT = REPO_ROOT / "viewer" / "moments_data"
KEY = ["match_id", "frame_id", "player_id"]
SHOW = -1                                # the scene is drawn at frame t - 1: the last frame of the 2 s window,
                                         # where Model A's routes start
TRAIL = (-10, -8, -6, -4, -2)            # frames before the shown frame drawn as a trail
T = len(RUN_TYPES)
TID = {t: i for i, t in enumerate(RUN_TYPES)}
r1 = lambda v: None if v is None or not np.isfinite(v) else round(float(v), 1)


def pts(a):
    """[[x, y], ...] rounded to 0.1 m, NaN rows dropped."""
    a = np.asarray(a, dtype=float)
    a = a[np.isfinite(a).all(1)]
    return np.round(a, 1).tolist()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scope", default="test", choices=["test", "all"])
    ap.add_argument("--step", type=int, default=3, help="frames between route points")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    for f in OUT.glob("*.json"):
        f.unlink()

    cm = pd.read_parquet(RUNS / "common_moments" / "moments.parquet")
    common_cols = [f"common_{t}" for t in RUN_TYPES]
    cm = cm[cm[common_cols].any(axis=1)]
    if a.scope == "test":
        cm = cm[cm.split == "test"]
    grid = pd.read_parquet(DATA / "grid" / "moments.parquet", columns=KEY).reset_index(names="grid_index")
    sc = pd.read_parquet(RUNS / "scored_moments" / "moments.parquet")
    sc = sc.drop(columns=[c for c in sc.columns if c in ("split", "run_starts_next_1s", "run_type", "run_event_id")])
    sc = sc.drop(columns=["index"] + [c for c in sc.columns if c in cm.columns and c not in KEY])
    df = cm.merge(grid, on=KEY).merge(sc, on=KEY)
    assert {"attack_sign", "carrier_id", "origin_x", "optimal_type"} <= set(df.columns)
    rc = np.load(RUNS / "scored_moments" / "routes_common.npz")
    route_row = pd.Series(np.arange(len(rc["index"])), index=rc["index"])
    routes = rc["paths"]
    df["route_row"] = route_row.reindex(df.grid_index).to_numpy()
    assert df.route_row.notna().all()
    df = df.sort_values(["match_id", "frame_id", "player_id"]).reset_index(drop=True)

    players, matches, rows = {}, [], []
    for mid, d in df.groupby("match_id", sort=True):
        meta, events, _, _ = load_inputs(mid)
        for p in meta["players"]:
            players[int(p["id"])] = dict(name=p["short_name"], team=int(p["team_id"]),
                                         position=p["player_role"]["acronym"])
        teams = {int(meta["home_team"]["id"]): meta["home_team"]["short_name"],
                 int(meta["away_team"]["id"]): meta["away_team"]["short_name"]}
        matches.append(dict(id=mid, split=d.split.iloc[0], date=meta["date_time"][:10],
                            label=f"{meta['home_team']['short_name']} v {meta['away_team']['short_name']}",
                            teams={str(k): v for k, v in teams.items()}))
        ev = events.set_index("event_id")
        made = d.dropna(subset=["run_event_id"])
        spans = {e: (int(ev.at[e, "frame_start"]), int(ev.at[e, "frame_end"])) for e in made.run_event_id.unique()}
        need = {int(f) + SHOW + o for f in d.frame_id.unique() for o in TRAIL + (0,)}
        for f, e in zip(made.frame_id, made.run_event_id):                 # actual run: from the shown frame to its end
            need.update(range(int(f) + SHOW, spans[e][1] + 1, a.step))
        fr = read_frames(mid, need, meta)
        scenes, detail = {}, {}
        for r in d.itertuples():
            k = len(rows)
            sign = int(r.attack_sign)
            f0 = int(r.frame_id) + SHOW
            i = fr.row[f0]
            pos, ball = fr.oriented(i, sign)
            on = np.isfinite(pos).all(1)
            attackers = fr.team_ids == r.team_id
            trail = []
            for o in TRAIL:
                j = fr.row.get(f0 + o)
                trail.append(fr.oriented(j, sign)[0][on] if j is not None else np.full((on.sum(), 2), np.nan))
            trail = np.stack(trail, 1)                                     # [P_on, len(TRAIL), 2]
            ids = fr.player_ids[on]
            origin = np.array([r.origin_x, r.origin_y])
            here = pos[fr.col[int(r.player_id)]]
            assert np.linalg.norm(here - origin) < 0.01, (mid, r.frame_id, here, origin)
            common = [t for t in RUN_TYPES if getattr(r, f"common_{t}")]
            made_t = r.run_type if isinstance(r.run_type, str) else None
            plaus = [t for t in RUN_TYPES if getattr(r, f"plausible_{t}")]
            show = list(dict.fromkeys(plaus + common + ([made_t] if made_t else [])))
            paths = routes[int(r.route_row)].astype(float)                  # [T, H, 2] offsets, NaN past duration
            actual = None
            if made_t:
                col = fr.col[int(r.player_id)]
                actual = pts([fr.oriented(fr.row[f], sign)[0][col]
                              for f in range(f0, spans[r.run_event_id][1] + 1, a.step) if f in fr.row])
            if f0 not in scenes:                                            # shared by every moment at this frame
                scenes[f0] = dict(players=[[int(pid), r1(x), r1(y), int(at), int(pid) == int(r.carrier_id), pts(tr)]
                                           for (x, y), at, pid, tr in zip(pos[on], attackers[on], ids, trail)],
                                  ball=[r1(ball[0]), r1(ball[1])])
            detail[k] = dict(
                scene=f0, actual=actual,
                routes={t: pts(paths[TID[t], ::a.step] + origin) for t in show},
                types=[[round(float(getattr(r, f"{q}_{t}")), 4) for q in ("p_type", "retention", "xthreat", "value")]
                       + [round(float(getattr(r, f"duration_{t}")) / 10, 1), int(t in plaus)] for t in RUN_TYPES])
            done = getattr(r, f"value_{made_t}") if made_t else 0.0
            rows.append([k, mid, int(r.frame_id), int(r.period), int(r.player_id), int(r.team_id),
                         r.possession_event_id,
                         [[TID[t], round(float(getattr(r, f"px_{t}")), 4),
                           ["made_X", "made_other", "no_run"].index(str(getattr(r, f"outcome_{t}")))] for t in common],
                         TID[made_t] if made_t else -1, TID[r.optimal_type], round(float(r.optimal_value), 4),
                         round(float(r.optimal_value - done), 4)])
        (OUT / f"m_{mid}.json").write_text(json.dumps(dict(scenes=scenes, moments=detail), separators=(",", ":")))
        print(mid, len(d), flush=True)

    used = {r[4] for r in rows}
    index = dict(types=RUN_TYPES, scope=a.scope, matches=matches,
                 players={str(p): v for p, v in players.items() if p in used},
                 fields=["k", "match", "frame", "period", "player", "team", "possession",
                         "common [[type, p_X, outcome 0 made X / 1 made other / 2 no run]]", "made_type",
                         "optimal_type", "optimal_value", "value_gap"],
                 rows=rows)
    (OUT / "index.json").write_text(json.dumps(index, separators=(",", ":")))
    size = sum(f.stat().st_size for f in OUT.glob("*.json")) / 1e6
    print(f"{len(rows)} moments, {len(used)} players, {size:.1f} MB in {OUT}")


if __name__ == "__main__":
    main()
