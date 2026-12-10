"""Pre-run outcome labels: retention from the possession table, danger from timed shot events."""
import os
import numpy as np
import pandas as pd

FPS = 10
from obrdm.config import OPEN_V2
from obrdm.data.download import match_paths

SHOT_DIR = str(OPEN_V2 / "shots")


def load_shots(match_id):
    """Shot events (player_possession ending in a shot) with team, period, frame and goal flag. Cached on disk."""
    path = os.path.join(SHOT_DIR, f"{match_id}.csv")
    if os.path.exists(path):
        return pd.read_csv(path)
    e = pd.read_csv(match_paths(match_id)["events"], low_memory=False)
    s = e[(e.event_type == "player_possession") & (e.end_type == "shot")]
    s = s[["period", "team_id", "frame_end", "lead_to_goal"]].rename(columns={"lead_to_goal": "goal"})
    os.makedirs(SHOT_DIR, exist_ok=True)
    s.to_csv(path, index=False)
    return s


def possession_team_at(possessions, period, frame):
    """Team in possession at `frame` of `period` (None if no possession covers it)."""
    p = possessions[(possessions["period"] == period)
                    & (possessions["frame_start"] <= frame)
                    & (possessions["frame_end"] >= frame)]
    return None if p.empty else p.iloc[0]["team_id_possession"]


def add_outcome_labels(run_features, possessions, shots, retain_s=5.0, danger_s=10.0,
                       shot_w=1, goal_w=3):
    """Adds `retained` (same team in possession retain_s after frame_start; NaN if unknown) and
    `danger` (goal_w if the runner's team scores, else shot_w if it shoots, within danger_s of frame_start)."""
    rf = run_features.copy()
    retained, danger = [], []
    for r in rf.itertuples():
        t = possession_team_at(possessions, r.period, r.frame_start + int(retain_s * FPS))
        retained.append(np.nan if t is None else float(t == r.team_id))
        s = shots[(shots.team_id == r.team_id) & (shots.period == r.period)
                  & (shots.frame_end > r.frame_start) & (shots.frame_end <= r.frame_start + danger_s * FPS)]
        danger.append(0 if s.empty else (goal_w if s.goal.any() else shot_w))
    rf["retained"], rf["danger"] = retained, danger
    return rf
