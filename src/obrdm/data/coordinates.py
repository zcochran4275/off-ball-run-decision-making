"""Attacking-left-to-right coordinates, built the two ways the source projects did it.

common-run-moments-modeling  raw SkillCorner coordinates (no kloppy orientation transform), multiplied by +1/-1
                             from the team's `attacking_side` in the dynamic events, per (team, period)
prerun-models                kloppy `to_orientation="static_home_away"` (home attacks left to right in every period),
                             then x and y negated for the away team

Both should put every team attacking left to right. tests/test_coordinates.py checks that they agree player by
player and frame by frame before anything downstream relies on either.
"""
import json

import numpy as np
import pandas as pd
from kloppy import skillcorner

from obrdm.data.download import match_paths


def attacking_signs(events):
    """{(team_id, period): +1 if the team attacks left to right in that period, else -1} (common-run rule)."""
    sides = events.dropna(subset=["attacking_side"]).groupby(["team_id", "period"]).attacking_side.agg(
        lambda s: s.mode().iloc[0])
    return {(int(t), int(p)): (1 if side == "left_to_right" else -1) for (t, p), side in sides.items()}


def _subset_jsonl(src, dst, frame_ids):
    wanted, n = set(int(f) for f in frame_ids), 0
    with open(src, encoding="utf-8") as fin, open(dst, "w", encoding="utf-8") as fout:
        for line in fin:
            if json.loads(line)["frame"] in wanted:
                fout.write(line)
                n += 1
    return n


def load_tracking(match_id, frame_ids=None, orientation=None, tmp_dir=None):
    """kloppy wide tracking DataFrame for one match, optionally only `frame_ids` (much faster) and optionally
    transformed `to_orientation`. Returns (df, metadata dict)."""
    paths = match_paths(match_id)
    meta = json.loads(paths["metadata"].read_text(encoding="utf-8"))
    raw = paths["tracking"]
    subset = None
    if frame_ids is not None:
        subset = (tmp_dir or raw.parent) / f"{match_id}_subset_{len(frame_ids)}.jsonl"
        _subset_jsonl(raw, subset, frame_ids)
        raw = subset
    try:
        ds = skillcorner.load(meta_data=str(paths["metadata"]), raw_data=str(raw), coordinates="skillcorner")
        if orientation is not None:
            ds = ds.transform(to_orientation=orientation)
        df = ds.to_df(engine="pandas")
    finally:
        if subset is not None:
            subset.unlink(missing_ok=True)
    return df, meta


def _long(df, meta):
    """Wide kloppy frame -> long [frame_id, period_id, player_id, team_id, x, y]."""
    team_of = {int(p["id"]): int(p["team_id"]) for p in meta["players"]}
    parts = []
    for pid, team in team_of.items():
        if f"{pid}_x" not in df:
            continue
        parts.append(pd.DataFrame({"frame_id": df.frame_id.to_numpy(), "period_id": df.period_id.to_numpy(),
                                   "player_id": pid, "team_id": team,
                                   "x": df[f"{pid}_x"].to_numpy(dtype=float),
                                   "y": df[f"{pid}_y"].to_numpy(dtype=float)}))
    return pd.concat(parts, ignore_index=True)


def common_run_coords(raw_df, meta, events):
    """common-run convention: raw coordinates times the team's attacking sign for that period."""
    out = _long(raw_df, meta)
    signs = attacking_signs(events)
    sign = np.array([signs.get((t, int(p)), np.nan) for t, p in zip(out.team_id, out.period_id)])
    out["x"] *= sign
    out["y"] *= sign
    return out


def prerun_coords(static_df, meta):
    """prerun-models convention: static_home_away coordinates, negated for the away team."""
    out = _long(static_df, meta)
    away = out.team_id.to_numpy() != int(meta["home_team"]["id"])
    out.loc[away, ["x", "y"]] *= -1
    return out
