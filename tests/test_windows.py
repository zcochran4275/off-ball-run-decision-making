"""Grid-moment windows (obrdm.graphs.windows) equal the original per-run pre-run windows.

For real runs, a window built by moment_windows at t = the run's frame_start for its runner must equal what
prepare_cache.py builds for that run (Seq2SeqRunnerDataset -> build_graph_from_frame -> stack_enc_graphs).
Needs data/open_v2/<id>.pkl for the test match (scripts/download_data.py --matches <id>).
"""
import pickle

import numpy as np
import pandas as pd
import pytest
import torch

from obrdm.config import OPEN_V2, RUN_TYPE_TO_INT, RUN_TYPES
from obrdm.graphs.build import Seq2SeqRunnerDataset, stack_enc_graphs, validate_seq2seq_run
from obrdm.graphs.windows import moment_windows

N_RUNS = 40
ANGLES = [5, 7]   # d, acc_direction (players and ball)


@pytest.fixture(scope="module")
def pairs():
    paths = sorted(OPEN_V2.glob("[0-9]*.pkl"))
    if not paths:
        pytest.skip("no open_v2 cache; run scripts/download_data.py --matches <id>")
    mid = paths[0].stem
    with open(paths[0], "rb") as f:          # our own cache from scripts/download_data.py, not external input
        d = pickle.load(f)
    merged, tracking, player_team = d["merged"], d["tracking"], d["player_team"]
    runs = merged[merged["event_subtype"].isin(RUN_TYPES)].copy()
    groups = {k: g for k, g in tracking.groupby(["match_id", "run_id"])}
    runs = runs[runs.apply(lambda r: validate_seq2seq_run(r, groups), axis=1)]
    runs = runs.iloc[np.linspace(0, len(runs) - 1, N_RUNS).astype(int)]
    ds = Seq2SeqRunnerDataset(groups, runs, player_team[~player_team.index.duplicated()], RUN_TYPE_TO_INT, 20)
    orig = {}
    for i in range(len(ds)):
        enc, _, _, _, _, start = ds[i]
        orig[i] = (stack_enc_graphs(enc, knn=6, hub_k=8, stride=2), start)
    grid = pd.DataFrame(dict(frame_id=runs.frame_start_run.astype(int).to_numpy(),
                             team_id=runs.team_id_run.astype(int).to_numpy() if "team_id_run" in runs
                             else runs.team_id.astype(int).to_numpy(),
                             player_id=runs.player_id.astype(int).to_numpy()), index=np.arange(len(runs)))
    # one team per moment frame in the grid; drop rare frames where both teams' runs start together
    grid = grid[~grid.duplicated("frame_id", keep=False) | ~grid.groupby("frame_id").team_id.transform("nunique").gt(1)]
    new = {idx: (stk, sp) for idx, stk, sp in moment_windows(mid, grid)}
    return orig, new


@pytest.mark.data
def test_windows_match_prerun(pairs):
    orig, new = pairs
    assert len(new) >= 0.9 * N_RUNS
    worst = 0.0
    for i, (stk, sp) in new.items():
        o, osp = orig[i]
        assert torch.equal(o["n_nodes"], stk["n_nodes"]), i
        assert torch.equal(o["edge_index"], stk["edge_index"]), i
        assert torch.allclose(o["x"][:, :2], stk["x"][:, :2], atol=1e-4), i
        dx = (o["x"] - stk["x"]).abs()
        dx[:, ANGLES] = torch.minimum(dx[:, ANGLES], (2 * np.pi - dx[:, ANGLES]).abs())   # +-pi wrap
        worst = max(worst, float(dx.max()), float((o["edge_attr"] - stk["edge_attr"]).abs().max()))
        np.testing.assert_allclose(osp, sp, atol=1e-5)
    # float32 storage of the open_v2 tracking vs float64 here: differences only in rounding
    assert worst < 1e-3, worst
