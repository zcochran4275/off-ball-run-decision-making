"""Phase 0 check: the common-run and prerun coordinate conventions give identical attacking-left-to-right coordinates.

Needs one downloaded match (scripts/download_data.py --matches <id> --raw-only). Uses the match in OBRDM_TEST_MATCH,
otherwise the first match folder under data/skillcorner/matches. Skipped when no match is on disk.
"""
import os

import numpy as np
import pandas as pd
import pytest

from obrdm.config import RAW
from obrdm.data.coordinates import attacking_signs, common_run_coords, load_tracking, prerun_coords

STEP = 25   # every 25th frame (2.5 s) keeps the test fast but covers both halves


def _match_id():
    mid = os.environ.get("OBRDM_TEST_MATCH")
    if mid:
        return mid
    folders = sorted(p.name for p in (RAW / "matches").glob("*") if (p / f"{p.name}_tracking_extrapolated.jsonl").exists())
    return folders[0] if folders else None


@pytest.fixture(scope="module")
def coords():
    mid = _match_id()
    if mid is None:
        pytest.skip("no downloaded match; run scripts/download_data.py --matches <id> --raw-only")
    events = pd.read_csv(RAW / "matches" / mid / f"{mid}_dynamic_events.csv", low_memory=False)
    frames = range(0, 200_000, STEP)                      # frame numbers that are absent are simply not found
    raw, meta = load_tracking(mid, frame_ids=frames)
    static, _ = load_tracking(mid, frame_ids=frames, orientation="static_home_away")
    a = common_run_coords(raw, meta, events)
    b = prerun_coords(static, meta)
    m = a.merge(b, on=["frame_id", "player_id"], suffixes=("_common", "_prerun"), validate="one_to_one")
    return dict(mid=mid, meta=meta, events=events, merged=m)


@pytest.mark.data
def test_same_rows(coords):
    m = coords["merged"]
    assert len(m) > 0
    assert (m.period_id_common == m.period_id_prerun).all()


@pytest.mark.data
def test_attacking_side_constant_within_team_period(coords):
    """common-run takes the mode of attacking_side; check there is nothing to take a mode over."""
    e = coords["events"].dropna(subset=["attacking_side"])
    assert (e.groupby(["team_id", "period"]).attacking_side.nunique() == 1).all()
    signs = attacking_signs(coords["events"])
    for period in {p for _, p in signs}:
        teams = [s for (t, p), s in signs.items() if p == period]
        assert sorted(teams) == [-1, 1], f"both teams attack the same way in period {period}"


@pytest.mark.data
def test_coordinates_identical(coords):
    m = coords["merged"]
    both = m[np.isfinite(m[["x_common", "y_common", "x_prerun", "y_prerun"]]).all(axis=1)]
    assert len(both) > 0.5 * len(m)
    # same NaN pattern: a player missing under one convention is missing under the other
    assert (m.x_common.isna() == m.x_prerun.isna()).all()
    dx = np.abs(both.x_common - both.x_prerun).max()
    dy = np.abs(both.y_common - both.y_prerun).max()
    assert dx < 1e-3 and dy < 1e-3, (dx, dy)


@pytest.mark.data
def test_goalkeepers_defend_left_goal(coords):
    """Attacking left to right means each team's goalkeeper stays in the left half (x < 0) in every period."""
    gk = {int(p["id"]) for p in coords["meta"]["players"] if p["player_role"]["acronym"] == "GK"}
    m = coords["merged"]
    keep = m[m.player_id.isin(gk)].dropna(subset=["x_common"])
    mean_x = keep.groupby(["player_id", "period_id_common"]).x_common.mean()
    assert len(mean_x) > 0 and (mean_x < -20).all(), mean_x
