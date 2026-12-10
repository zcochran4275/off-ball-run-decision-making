"""Phase 1 checks: grid moments, label assignment (synthetic, no data) and the raw tracking reader (needs data)."""
import numpy as np
import pandas as pd
import pytest

from obrdm.data.grid import label_grid, possession_moments


def _events():
    return pd.DataFrame([
        dict(event_type="player_possession", event_id="p1", period=1, team_id=1, player_id=10,
             frame_start=100, frame_end=125, team_in_possession_phase_type="build_up"),
        dict(event_type="player_possession", event_id="p2", period=1, team_id=1, player_id=11,
             frame_start=128, frame_end=128, team_in_possession_phase_type="build_up"),
    ])


def test_possession_moments():
    m = possession_moments(_events())
    assert m.frame_id.tolist() == [100, 110, 120, 128]
    assert m.moment_index.tolist() == [0, 1, 2, 0]


def _grid():
    m = possession_moments(_events())
    rows = [dict(**r, player_id=pid) for r in m.to_dict("records") for pid in (20, 21) if pid != r["carrier_id"]]
    return pd.DataFrame(rows)


def _runs(*specs):
    return pd.DataFrame([dict(event_id=f"r{i}", player_id=p, team_id=1, period=1, frame_start=f, frame_end=f + 20,
                              run_type="behind", run_type_id=0, run_phase="build_up", open_play=True, xthreat=0.1)
                         for i, (p, f) in enumerate(specs)])


def test_label_window_and_latest_moment():
    # 105 -> moment 100; 129 is covered by 120 ([120,130)) and 128 ([128,138)) -> latest (128); 140 -> nothing
    g, cov = label_grid(_grid(), _runs((20, 105), (20, 129), (20, 140)))
    hits = g.loc[g.run_starts_next_1s.eq(1) & g.player_id.eq(20)].frame_id.tolist()
    assert hits == [100, 128]
    assert cov["runs_covered"] == 2 and cov["runs_with_two_moments"] == 1
    assert cov["uncovered_reasons"] == {"between_possessions": 1}


def test_two_runs_one_moment():
    g, cov = label_grid(_grid(), _runs((21, 101), (21, 108)))
    row = g.loc[g.run_count.gt(0)]
    assert len(row) == 1 and row.run_count.iloc[0] == 2 and row.run_event_id.iloc[0] == "r0"
    assert cov["rows_with_two_runs"] == 1 and cov["runs_covered"] == 2


@pytest.mark.data
def test_reader_matches_kloppy():
    """read_frames gives the same raw coordinates as kloppy with coordinates='skillcorner'."""
    from tests.test_coordinates import _match_id
    from obrdm.data.coordinates import load_tracking
    from obrdm.data.tracking import read_frames

    mid = _match_id()
    if mid is None:
        pytest.skip("no downloaded match")
    frames = range(0, 200_000, 50)
    kl, meta = load_tracking(mid, frame_ids=frames)
    fr = read_frames(mid, frames, meta)
    # kloppy skips frames with no players and no ball (camera cuts); the reader keeps them as all-NaN
    in_kl = np.isin(fr.frame_ids, kl.frame_id.to_numpy())
    assert np.isnan(fr.positions[~in_kl]).all() and np.isnan(fr.ball[~in_kl, :2]).all()
    fr.positions, fr.ball = fr.positions[in_kl], fr.ball[in_kl]
    kl = kl.set_index("frame_id").loc[fr.frame_ids[in_kl]]
    assert len(kl) > 500
    for j, pid in enumerate(fr.player_ids):
        if f"{pid}_x" not in kl:
            assert np.isnan(fr.positions[:, j]).all()
            continue
        np.testing.assert_allclose(fr.positions[:, j, 0], kl[f"{pid}_x"].to_numpy(float), atol=1e-6)
        np.testing.assert_allclose(fr.positions[:, j, 1], kl[f"{pid}_y"].to_numpy(float), atol=1e-6)
    np.testing.assert_allclose(fr.ball[:, 0], kl.ball_x.to_numpy(float), atol=1e-6)
