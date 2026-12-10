"""Phase 1: the 1 s moment grid over player possessions, with run-start labels and a coverage report.

Moments    For each `player_possession` event: frames frame_start, frame_start + GRID_STEP, ... <= frame_end.
           Only possessions (decision Q2, 2026-12-09): time while the ball travels between possessions has no moments.
Rows       One per moment x eligible teammate: outfield, not the carrier, with a position in the frame. A moment is
           kept only if, as in common-run-moments-modeling's make_snapshots, the frame belongs to the possession's
           period, the carrier has a position, and at least 2 opponents (1 outfield) have positions.
Label      run_starts_next_1s = the player starts an off_ball_run of one of the 10 types at frame f with
           t <= f < t + LABEL_WINDOW. Possessions are not aligned to one another, so two moments of the same player
           can both cover f (end of one possession, start of the next); the run goes to the latest such moment, so
           every run labels at most one row.
"""
import json

import numpy as np
import pandas as pd

from obrdm.config import GRID_STEP, LABEL_WINDOW, RUN_TYPE_TO_INT, RUN_TYPES
from obrdm.data.coordinates import attacking_signs
from obrdm.data.download import load_inputs
from obrdm.data.tracking import read_frames

NOT_OPEN_PLAY = {"set_play", "chaotic"}   # prerun-models trains A/B/C on runs outside these phases only


def possession_moments(events, step=GRID_STEP):
    """One row per (possession, grid frame)."""
    pos = events.loc[events.event_type.eq("player_possession")].sort_values("frame_start")
    rows = []
    for p in pos.itertuples(index=False):
        for k, t in enumerate(range(int(p.frame_start), int(p.frame_end) + 1, step)):
            rows.append(dict(possession_event_id=p.event_id, period=int(p.period), team_id=int(p.team_id),
                             carrier_id=int(p.player_id), frame_id=t, moment_index=k,
                             possession_start_frame=int(p.frame_start), possession_end_frame=int(p.frame_end),
                             possession_phase=getattr(p, "team_in_possession_phase_type", None)))
    return pd.DataFrame(rows)


def run_table(events):
    """Off-ball runs of the 10 types, with the fields the grid and later phases join on."""
    r = events.loc[events.event_type.eq("off_ball_run") & events.event_subtype.isin(RUN_TYPES)].copy()
    r = r[["event_id", "player_id", "team_id", "period", "frame_start", "frame_end", "event_subtype",
           "team_in_possession_phase_type", "xthreat"]].rename(columns={"event_subtype": "run_type",
                                                                         "team_in_possession_phase_type": "run_phase"})
    r["run_type_id"] = r.run_type.map(RUN_TYPE_TO_INT)
    r["open_play"] = ~r.run_phase.isin(NOT_OPEN_PLAY)
    r["xthreat"] = pd.to_numeric(r.xthreat, errors="coerce")
    return r.reset_index(drop=True)


def build_match_grid(match_id, step=GRID_STEP, window=LABEL_WINDOW):
    """(rows DataFrame, coverage dict) for one match."""
    meta, events, _, _ = load_inputs(match_id)
    moments = possession_moments(events, step)
    frames = read_frames(match_id, moments.frame_id.unique(), meta)
    signs = attacking_signs(events)
    names = {int(p["id"]): p["short_name"] for p in meta["players"]}
    roles = {int(p["id"]): p["player_role"]["acronym"] for p in meta["players"]}
    c = dict(possessions=int(events.event_type.eq("player_possession").sum()), moments=len(moments),
             moments_missing_frame=0, moments_wrong_period=0, moments_unknown_carrier=0,
             moments_poor_coverage=0, moments_kept=0, rows=0)

    rows = []
    for m in moments.itertuples(index=False):
        i = frames.row.get(m.frame_id)
        if i is None:
            c["moments_missing_frame"] += 1
            continue
        if frames.period[i] != m.period:
            c["moments_wrong_period"] += 1
            continue
        ci = frames.col.get(m.carrier_id)
        sign = signs.get((m.team_id, m.period))
        if ci is None or sign is None:
            c["moments_unknown_carrier"] += 1
            continue
        pos, ball = frames.oriented(i, sign)
        valid = np.isfinite(pos).all(axis=1)
        own, opp = (frames.team_ids == m.team_id) & valid, (frames.team_ids != m.team_id) & valid
        if not valid[ci] or opp.sum() < 2 or (opp & ~frames.is_gk).sum() < 1:
            c["moments_poor_coverage"] += 1
            continue
        c["moments_kept"] += 1
        for j in np.flatnonzero(own & ~frames.is_gk):
            if j == ci:
                continue
            pid = int(frames.player_ids[j])
            rows.append(dict(
                match_id=str(match_id), **m._asdict(), attack_sign=sign, player_id=pid,
                player_name=names[pid], position=roles[pid],
                runner_detected=bool(frames.detected[i, j]), carrier_detected=bool(frames.detected[i, ci]),
                teammates_tracked=int(own.sum()), opponents_tracked=int(opp.sum()),
                runner_x=pos[j, 0], runner_y=pos[j, 1], carrier_x=pos[ci, 0], carrier_y=pos[ci, 1],
                ball_x=ball[0], ball_y=ball[1]))
    grid = pd.DataFrame(rows)
    grid, cov = label_grid(grid, run_table(events), window)
    c["rows"] = len(grid)
    c.update(cov)
    return grid, c


def label_grid(grid, runs, window=LABEL_WINDOW):
    """Adds run_starts_next_1s and the run's id, type, frame, phase and xthreat; returns (grid, coverage)."""
    grid = grid.copy()
    for col, val in dict(run_starts_next_1s=0, run_count=0, run_event_id=None, run_type=None, run_type_id=-1,
                         run_frame_start=np.nan, run_open_play=None, run_xthreat=np.nan).items():
        grid[col] = val
    grid["run_event_id"] = grid.run_event_id.astype(object)
    by_player = {k: g for k, g in grid.groupby(["player_id", "period"])} if len(grid) else {}
    moments_by_period = {p: np.sort(g.frame_id.unique()) for p, g in grid.groupby("period")} if len(grid) else {}
    team_moments = {k: np.sort(g.frame_id.unique()) for k, g in grid.groupby(["team_id", "period"])} if len(grid) else {}

    def any_in_window(frames_, f):
        if frames_ is None or len(frames_) == 0:
            return False
        k = np.searchsorted(frames_, f, side="right") - 1
        return k >= 0 and f < frames_[k] + window

    status, doubles = [], 0
    runs = runs.sort_values(["period", "frame_start"]).reset_index(drop=True)
    for r in runs.itertuples(index=False):
        g = by_player.get((int(r.player_id), int(r.period)))
        f = int(r.frame_start)
        hit = None
        if g is not None:
            cand = g[(g.frame_id <= f) & (f < g.frame_id + window)]
            doubles += len(cand) > 1
            if len(cand):
                hit = cand.frame_id.idxmax()
        if hit is not None and grid.at[hit, "run_count"] > 0:
            grid.at[hit, "run_count"] += 1             # a second run in the same 1 s window: keep the first's details
            status.append("covered")
        elif hit is not None:
            grid.at[hit, "run_count"] = 1
            grid.loc[hit, ["run_starts_next_1s", "run_event_id", "run_type", "run_type_id", "run_frame_start",
                           "run_open_play", "run_xthreat"]] = [1, r.event_id, r.run_type, r.run_type_id, f,
                                                               bool(r.open_play), r.xthreat]
            status.append("covered")
        elif not any_in_window(moments_by_period.get(int(r.period)), f):
            status.append("between_possessions")       # no grid moment of either team covers f
        elif not any_in_window(team_moments.get((int(r.team_id), int(r.period))), f):
            status.append("opponent_possession")       # only the other team's possession covers f
        else:
            status.append("runner_not_eligible")       # own team's moment, but no row for the runner (e.g. carrier)
    runs = runs.assign(coverage=status)
    cov = dict(runs=len(runs), runs_covered=int(runs.coverage.eq("covered").sum()),
               runs_with_two_moments=int(doubles),
               rows_with_two_runs=int((grid.run_count > 1).sum()),
               uncovered_reasons=runs.loc[runs.coverage.ne("covered")].coverage.value_counts().to_dict(),
               by_type={t: dict(runs=int(len(g)), covered=int(g.coverage.eq("covered").sum()))
                        for t, g in runs.groupby("run_type")},
               open_play=dict(runs=int(runs.open_play.sum()),
                              covered=int((runs.open_play & runs.coverage.eq("covered")).sum())))
    assert grid.run_count.sum() == cov["runs_covered"]
    return grid, cov


def coverage_json(cov):
    return json.dumps(cov, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o))
