"""
Phase 4, stage 2: Model B's P(type | run) at every grid moment.

    python scripts/score_type.py [--model b1_runner]

Model B was trained on windows ending at a run's frame_start; here it reads the window ending at each grid moment
(the shift accepted in PLAN.md §5). Writes runs/<model>/grid_p_type.parquet: match_id, frame_id, player_id and
p_<type> for the 10 run types, for every grid row with a window.
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.dirname(__file__))
from obrdm.config import DATA, RUN_TYPES, RUNS
from obrdm.models.heads import TypeModel
from obrdm.scoring.scorer import _encoder
from train_stage1b import collate, records

KEY = ["match_id", "frame_id", "player_id"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="b1_runner")
    a = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = TypeModel(_encoder())
    model.load_state_dict(torch.load(RUNS / a.model / "best.pth", weights_only=True, map_location=device))
    model = model.to(device).eval()
    grid = pd.read_parquet(DATA / "grid" / "moments.parquet")
    labels = grid.run_starts_next_1s.astype(int)
    out = []
    with torch.no_grad():
        for m in sorted(grid.match_id.unique()):
            recs = records(m, labels)
            idx, ps = [], []
            for b in DataLoader(recs, batch_size=512, collate_fn=collate):
                ps.append(model(b["enc"].to(device), b["enc_lengths"]).softmax(-1).cpu())
                idx.append(b["index"])
            p = torch.cat(ps).numpy()
            out.append(pd.DataFrame(p, columns=[f"p_{t}" for t in RUN_TYPES], index=torch.cat(idx).numpy()))
            print(m, len(p), flush=True)
    p = pd.concat(out)
    df = grid.loc[p.index, KEY].join(p)
    assert np.allclose(df[[f"p_{t}" for t in RUN_TYPES]].sum(1), 1, atol=1e-4)
    df.to_parquet(RUNS / a.model / "grid_p_type.parquet", index=False)
    print(len(df), "rows")


if __name__ == "__main__":
    main()
