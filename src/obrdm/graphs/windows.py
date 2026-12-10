"""Pre-run encoder windows for grid moments, built the way prerun-models builds them for runs, but in bulk.

For a moment at frame t and a teammate p, the window is what prerun-models builds for a run by p starting at t:
frames [t-20, t-1] in the runner team's attacking-left-to-right coordinates, node features from
obrdm.data.skillcorner.add_velocity_acceleration_to_tracking (dx, dy, s, d, acceleration, acc_direction and the
ball's), one graph per frame (players sorted by id, then the ball), then stack_enc_graphs (stride, kNN pruning).

All teammates of one moment share the frames; only the runner flag and the runner-centred edge pruning differ,
so node features are computed once per moment. tests/test_windows.py checks the result against the original
per-run path (Seq2SeqRunnerDataset + build_graph_from_frame).
"""
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

from obrdm.data.coordinates import attacking_signs
from obrdm.data.download import load_inputs
from obrdm.data.skillcorner import add_velocity_acceleration_to_tracking
from obrdm.data.tracking import read_frames
from obrdm.graphs.build import edges_from_nodes, stack_enc_graphs

PRE = 20
PLAYER_FEATS = ["x", "y", "dx", "dy", "s", "d", "acceleration", "acc_direction"]
BALL_FEATS = ["ball_x", "ball_y", "ball_dx", "ball_dy", "ball_speed", "ball_speed_direction", "ball_acceleration",
              "ball_acc_direction"]


def moment_long_tracking(fr, moments, signs, pre=PRE):
    """Long tracking rows (one per moment x frame x player) for frames [t-pre, t], like prerun's run_tracking.

    moments: DataFrame with frame_id, team_id (one row per moment); the moment's row position is its run_id.
    Rows without a player position or ball position are dropped, as collect_data_from_matches does.
    """
    P = len(fr.player_ids)
    offs = np.arange(-pre, 1)
    t = moments.frame_id.to_numpy()
    frames = (t[:, None] + offs[None, :]).ravel()                        # [M*(pre+1)]
    run_id = np.repeat(np.arange(len(t)), len(offs))
    team = np.repeat(moments.team_id.to_numpy(), len(offs))
    rows = np.array([fr.row.get(int(f), -1) for f in frames])
    ok = rows >= 0
    frames, run_id, team, rows = frames[ok], run_id[ok], team[ok], rows[ok]
    period = fr.period[rows]
    sign = np.array([signs.get((int(a), int(b)), np.nan) for a, b in zip(team, period)])
    pos = fr.positions[rows] * sign[:, None, None]                        # [R, P, 2]
    ball = fr.ball[rows, :2] * sign[:, None]
    df = pd.DataFrame({
        "match_id": 0, "run_id": np.repeat(run_id, P), "timestamp": np.repeat(frames, P),
        "frame_id": np.repeat(frames, P), "period_id": np.repeat(period, P),
        "player": np.tile(fr.player_ids, len(rows)),
        "x": pos[:, :, 0].ravel(), "y": pos[:, :, 1].ravel(),
        "ball_x": np.repeat(ball[:, 0], P), "ball_y": np.repeat(ball[:, 1], P)})
    df = df[df[["x", "y"]].notna().all(axis=1) & df[["ball_x", "ball_y"]].notna().all(axis=1)]
    return df


def moment_windows(match_id, grid, knn=6, hub_k=8, stride=2, pre=PRE, legacy=False):
    """Yields (grid index, stk dict, start_pos [x, y] normalised) for every grid row of one match.

    grid: rows of moments.parquet for this match (frame_id, team_id, period, player_id).
    """
    meta, events, _, _ = load_inputs(match_id)
    signs = attacking_signs(events)
    moments = grid.drop_duplicates("frame_id")[["frame_id", "team_id"]].reset_index(drop=True)
    need = {int(t) + o for t in moments.frame_id for o in range(-pre, 1)}
    fr = read_frames(match_id, need, meta)
    long = add_velocity_acceleration_to_tracking(moment_long_tracking(fr, moments, signs, pre),
                                                 legacy=legacy)
    # Moments 1-2 frames after tracking resumes (period start) have no later frame to bfill acceleration from;
    # prerun's run tables continued past the run start, so this never came up there. Use 0.
    long[PLAYER_FEATS + BALL_FEATS] = long[PLAYER_FEATS + BALL_FEATS].fillna(0.0)
    long = long.sort_values(["run_id", "frame_id", "player"])
    team_of = dict(zip(fr.player_ids.tolist(), fr.team_ids.tolist()))
    rows_by_frame = grid.groupby("frame_id")
    groups = {k: g for k, g in long.groupby("run_id", sort=False)}
    for k, m in moments.iterrows():
        g = groups.get(k)
        t = int(m.frame_id)
        if g is None:
            continue
        enc = g[(g.frame_id >= t - pre) & (g.frame_id <= t - 1)]
        fids = np.sort(enc.frame_id.unique())[-pre:]
        if stride > 1:
            fids = fids[::-1][::stride][::-1]                          # same frames stack_enc_graphs keeps
        per_frame = []
        for f in fids:
            fd = enc[enc.frame_id == f]
            pids = fd.player.to_numpy()
            xp = fd[PLAYER_FEATS].to_numpy(dtype=np.float32)
            xb = fd[BALL_FEATS].iloc[0].to_numpy(dtype=np.float32)[None]
            x = np.concatenate([xp, xb])
            x = np.concatenate([x, np.zeros((len(x), 1), np.float32),
                                np.r_[np.zeros(len(pids)), 1.0].astype(np.float32)[:, None]], 1)
            teams = torch.tensor([team_of[int(p)] for p in pids] + [-1])
            per_frame.append((pids, torch.from_numpy(x), teams))
        start = g[(g.frame_id == t)]
        for idx, r in rows_by_frame.get_group(t).iterrows():
            graphs = []
            for pids, x, teams in per_frame:
                where = np.flatnonzero(pids == r.player_id)
                if len(where) == 0:
                    continue                                       # runner missing from this frame
                xr = x.clone()
                xr[where[0], 8] = 1.0
                graphs.append(SimpleNamespace(x=xr, edge_attr=edges_from_nodes(xr, teams)))
            if not graphs:
                continue
            sp = start[start.player == r.player_id]
            start_pos = ([float(sp.x.iloc[0]) / 52.5, float(sp.y.iloc[0]) / 34] if len(sp) else [np.nan, np.nan])
            # stride already applied above
            yield idx, stack_enc_graphs(graphs, max_enc_len=pre, stride=1, knn=knn, hub_k=hub_k), start_pos
