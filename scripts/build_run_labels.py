"""
Build data/open_v2/run_labels.pkl: one row per run with the run features plus pre-run outcome labels.
Read by scripts/baselines.py, scripts/train_value.py and scripts/export_viewer_data.py.

    python scripts/build_run_labels.py

Needs data/open_v2/<id>.pkl (scripts/download_data.py).
"""
import glob
import os
import pickle
import sys

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from obrdm.config import OPEN_V2
from obrdm.data.labels import add_outcome_labels, load_shots

DATA = str(OPEN_V2)

if __name__ == "__main__":
    out = []
    for path in sorted(glob.glob(os.path.join(DATA, "[0-9]*.pkl"))):
        mid = int(os.path.basename(path)[:-4])
        with open(path, "rb") as f:     # cache written by our own download script
            d = pickle.load(f)
        out.append(add_outcome_labels(d["run_features"], d["possessions"], load_shots(mid)))
    df = pd.concat(out)
    df.to_pickle(os.path.join(DATA, "run_labels.pkl"))
    print(len(df), "runs; retained NaN", round(df.retained.isna().mean(), 3))
