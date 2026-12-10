"""Fast reader for selected frames of the raw SkillCorner tracking, in attacking-left-to-right coordinates.

Reads the extrapolated JSONL directly (no kloppy), keeping only the frames asked for. Coordinates are the raw
SkillCorner ones, which kloppy's `coordinates="skillcorner"` leaves unchanged (tests/test_tracking.py), and are
flipped per team and period with `attacking_signs`, the convention tests/test_coordinates.py checks against
prerun-models.
"""
import json
from dataclasses import dataclass

import numpy as np

from obrdm.data.download import match_paths

PREFIX = '{"frame": '


@dataclass
class Frames:
    """Positions for a set of frames. Raw (unflipped) coordinates; use `oriented` for a team's view."""
    frame_ids: np.ndarray          # [F]
    period: np.ndarray             # [F] (0 when the frame has no period)
    positions: np.ndarray          # [F, P, 2] raw coordinates, NaN when the player is not in the frame
    detected: np.ndarray           # [F, P] bool, SkillCorner is_detected
    ball: np.ndarray               # [F, 3] raw x, y, z (NaN when missing)
    player_ids: np.ndarray         # [P]
    team_ids: np.ndarray           # [P]
    is_gk: np.ndarray              # [P] bool

    def __post_init__(self):
        self.row = {int(f): i for i, f in enumerate(self.frame_ids)}
        self.col = {int(p): j for j, p in enumerate(self.player_ids)}

    def oriented(self, i, sign):
        """(positions [P, 2], ball [3]) of frame row i, multiplied by sign (x and y; z unchanged)."""
        ball = self.ball[i].copy()
        ball[:2] *= sign
        return self.positions[i] * sign, ball


def read_frames(match_id, frame_ids, meta):
    """Frames object for the requested frame ids that exist in the match's tracking file."""
    players = meta["players"]
    pids = np.array([int(p["id"]) for p in players])
    col = {p: j for j, p in enumerate(pids)}
    wanted = {int(f) for f in frame_ids}
    fids, periods, pos, det, ball = [], [], [], [], []
    with open(match_paths(match_id)["tracking"], encoding="utf-8") as f:
        for line in f:
            # frame number is the first field: skip unwanted lines without parsing the whole JSON
            d = None
            if line.startswith(PREFIX):
                fr = int(line[len(PREFIX):line.index(",", len(PREFIX))])
            else:
                d = json.loads(line)
                fr = int(d["frame"])
            if fr not in wanted:
                continue
            d = d or json.loads(line)
            p = np.full((len(pids), 2), np.nan)
            dt = np.zeros(len(pids), dtype=bool)
            for pd_ in d["player_data"]:
                j = col.get(int(pd_["player_id"]))
                if j is not None and pd_["x"] is not None:
                    p[j] = pd_["x"], pd_["y"]
                    dt[j] = bool(pd_["is_detected"])
            b = d["ball_data"]
            fids.append(fr)
            periods.append(d["period"] or 0)
            pos.append(p)
            det.append(dt)
            ball.append([np.nan if b[k] is None else b[k] for k in ("x", "y", "z")])
    return Frames(frame_ids=np.array(fids, dtype=int), period=np.array(periods, dtype=int),
                  positions=np.array(pos).reshape(-1, len(pids), 2), detected=np.array(det).reshape(-1, len(pids)),
                  ball=np.array(ball, dtype=float).reshape(-1, 3), player_ids=pids,
                  team_ids=np.array([int(p["team_id"]) for p in players]),
                  is_gk=np.array([p["player_role"]["acronym"] == "GK" for p in players]))
