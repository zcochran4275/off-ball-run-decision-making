"""Stage 1a hand-built features for grid moments (ported from common-run-moments-modeling).

Same definitions as run_opportunities.make_snapshots plus the notebook's derived pitch-location features; the only
change is that features are computed at each 1 s grid moment rather than at possession midpoints.
Velocities are "lagged" as before: positions at t-10 minus t-20 (m/s), so nothing after t-10 is used for them.
"""

import numpy as np
import pandas as pd

from obrdm.data.coordinates import attacking_signs
from obrdm.data.download import load_inputs
from obrdm.data.tracking import read_frames

CENTRAL_CHANNEL_HALF_WIDTH = 9.16
PENALTY_AREA_HALF_WIDTH = 20.16
PENALTY_AREA_DEPTH = 16.5

NUMERIC = [
    "carrier_x", "carrier_width", "carrier_speed_lagged", "carrier_forward_speed_lagged", "carrier_nearest_defender",
    "carrier_defenders_5m", "runner_x", "runner_width", "runner_speed_lagged", "runner_forward_speed_lagged",
    "runner_lateral_speed_lagged", "relative_x", "relative_y", "carrier_distance", "passing_lane_defenders",
    "runner_nearest_defender", "runner_defenders_5m", "defenders_ahead", "space_ahead", "defensive_line_x",
    "distance_to_defensive_line", "defensive_width", "defensive_depth", "offside_margin", "estimated_offside",
    "teammates_ahead", "runner_penalty_area", "carrier_penalty_area", "runner_own_penalty_area",
    "carrier_own_penalty_area", "runner_distance_to_goal", "carrier_distance_to_goal",
]
CATEGORICAL = ["position", "phase", "opposition_phase", "runner_channel", "carrier_channel", "runner_third",
               "carrier_third"]


def _phase_lookup(phases, frame_id, period, team):
    starts = phases.frame_start.to_numpy()
    k = np.searchsorted(starts, frame_id, side="right") - 1
    if k < 0:
        return "unknown", "unknown"
    p = phases.iloc[k]
    if frame_id <= p.frame_end and int(p.period) == period and int(p.team_in_possession_id) == team:
        return p.team_in_possession_phase_type, p.team_out_of_possession_phase_type
    return "unknown", "unknown"


def match_features(match_id, grid, vel_end=10):
    """Hand-built features for the grid rows of one match (rows keep grid's index).

    Velocities are positions at t-vel_end minus t-vel_end-10. vel_end=10 is the original lagged definition;
    vel_end=1 matches the last frame stage 1b's window sees.
    """
    meta, events, phases, _ = load_inputs(match_id)
    phases = phases.sort_values("frame_start").reset_index(drop=True)
    signs = attacking_signs(events)
    moments = grid.drop_duplicates("frame_id")[["frame_id", "period", "team_id", "carrier_id"]]
    need = set(moments.frame_id) | set(moments.frame_id - vel_end) | set(moments.frame_id - vel_end - 10)
    fr = read_frames(match_id, need, meta)
    out = []
    for m in moments.itertuples(index=False):
        sign = signs[(m.team_id, m.period)]
        i = fr.row[m.frame_id]
        cur, ball = fr.oriented(i, sign)
        valid = np.isfinite(cur).all(axis=1)
        own, opp = (fr.team_ids == m.team_id) & valid, (fr.team_ids != m.team_id) & valid
        ci = fr.col[m.carrier_id]
        carrier = cur[ci]
        i10, i20 = fr.row.get(m.frame_id - vel_end), fr.row.get(m.frame_id - vel_end - 10)
        hist = (i10 is not None and i20 is not None and fr.period[i10] == m.period and fr.period[i20] == m.period)
        vel = (fr.positions[i10] - fr.positions[i20]) * sign if hist else np.full_like(cur, np.nan)
        defenders, outfield = cur[opp], cur[opp & ~fr.is_gk]
        line = np.median(np.sort(outfield[:, 0])[-3:])
        second_last = np.sort(defenders[:, 0])[-2]
        offside_line = max(second_last, ball[0]) if np.isfinite(ball[0]) else second_last
        car_d = np.linalg.norm(defenders - carrier, axis=1)
        phase, opp_phase = _phase_lookup(phases, m.frame_id, m.period, m.team_id)
        base = dict(frame_id=m.frame_id, phase=phase, opposition_phase=opp_phase,
                    carrier_speed_lagged=np.linalg.norm(vel[ci]), carrier_forward_speed_lagged=vel[ci, 0],
                    carrier_nearest_defender=car_d.min(), carrier_defenders_5m=int((car_d < 5).sum()),
                    defensive_line_x=line, defensive_width=np.ptp(outfield[:, 1]),
                    defensive_depth=np.ptp(outfield[:, 0]), motion_history_available=int(hist))
        for j in np.flatnonzero(own & ~fr.is_gk):
            if j == ci:
                continue
            runner = cur[j]
            vec = runner - carrier
            run_d = np.linalg.norm(defenders - runner, axis=1)
            ahead = defenders[:, 0] > runner[0]
            ahead_d = np.linalg.norm(defenders[ahead] - runner, axis=1)
            length = np.linalg.norm(vec)
            frac = (defenders - carrier) @ vec / max(length ** 2, 1e-6)
            lateral = np.abs(vec[0] * (defenders - carrier)[:, 1] - vec[1] * (defenders - carrier)[:, 0]) / max(length, 1e-6)
            margin = offside_line - runner[0]
            out.append(dict(base, player_id=int(fr.player_ids[j]),
                            runner_speed_lagged=np.linalg.norm(vel[j]), runner_forward_speed_lagged=vel[j, 0],
                            runner_lateral_speed_lagged=vel[j, 1], runner_nearest_defender=run_d.min(),
                            runner_defenders_5m=int((run_d < 5).sum()), defenders_ahead=int(ahead.sum()),
                            space_ahead=ahead_d.min() if len(ahead_d) else 50.0,
                            offside_margin=margin, estimated_offside=int(margin < -0.5),
                            passing_lane_defenders=int(((frac > 0) & (frac < 1) & (lateral < 2)).sum()),
                            teammates_ahead=int((cur[own, 0] > runner[0]).sum())))
    f = pd.DataFrame(out)
    df = grid.reset_index().merge(f, on=["frame_id", "player_id"], how="left", validate="one_to_one")
    df["relative_x"], df["relative_y"] = df.runner_x - df.carrier_x, df.runner_y - df.carrier_y
    df["carrier_distance"] = np.hypot(df.relative_x, df.relative_y)
    df["distance_to_defensive_line"] = df.defensive_line_x - df.runner_x
    goal_x = meta["pitch_length"] / 2
    for role in ("runner", "carrier"):
        x, y = df[f"{role}_x"], df[f"{role}_y"]
        df[f"{role}_width"] = y.abs()
        df[f"{role}_channel"] = np.select(
            [y > PENALTY_AREA_HALF_WIDTH, y > CENTRAL_CHANNEL_HALF_WIDTH, y >= -CENTRAL_CHANNEL_HALF_WIDTH,
             y >= -PENALTY_AREA_HALF_WIDTH], ["wide_left", "half_space_left", "center", "half_space_right"],
            default="wide_right")
        df[f"{role}_third"] = np.select([x < -meta["pitch_length"] / 6, x > meta["pitch_length"] / 6],
                                        ["defensive_third", "attacking_third"], default="middle_third")
        df[f"{role}_penalty_area"] = (x.between(goal_x - PENALTY_AREA_DEPTH, goal_x)
                                      & y.abs().le(PENALTY_AREA_HALF_WIDTH)).astype(int)
        df[f"{role}_own_penalty_area"] = (x.between(-goal_x, -goal_x + PENALTY_AREA_DEPTH)
                                          & y.abs().le(PENALTY_AREA_HALF_WIDTH)).astype(int)
        df[f"{role}_distance_to_goal"] = np.hypot(goal_x - x, y)
    return df.set_index("index")
