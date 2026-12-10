"""
Join pre-run outcome labels onto the existing per-match sample cache.

    python scripts/build_prerun_cache.py [--retain_s 5] [--danger_s 10] [--goal_w 3]

Reads  data/open_v2/<id>.pkl and data/open_v2/cache/<id>.pkl (pre-run graphs, run path, type),
writes data/open_v2/prerun/<id>.pkl with extra keys: duration, retained, danger, xthreat, received.
Prints per-type label rates as a sanity check.
"""
import argparse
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
    ap = argparse.ArgumentParser()
    ap.add_argument("--retain_s", type=float, default=5.0)
    ap.add_argument("--danger_s", type=float, default=10.0)
    ap.add_argument("--goal_w", type=float, default=3)
    args = ap.parse_args()

    os.makedirs(os.path.join(DATA, "prerun"), exist_ok=True)
    rows = []
    for path in sorted(glob.glob(os.path.join(DATA, "cache", "*.pkl"))):
        mid = os.path.basename(path)[:-4]
        with open(os.path.join(DATA, f"{mid}.pkl"), "rb") as f:
            d = pickle.load(f)
        with open(path, "rb") as f:
            samples = pickle.load(f)
        rf = add_outcome_labels(d["run_features"], d["possessions"], load_shots(mid),
                                args.retain_s, args.danger_s, goal_w=args.goal_w)
        lab = rf.set_index("event_id")[["retained", "danger", "xthreat", "received"]]
        for s in samples:
            l = lab.loc[s["event_id"]]
            if isinstance(l, pd.DataFrame):
                l = l.iloc[0]
            s.update(duration=len(s["target"]), retained=float(l["retained"]), danger=int(l["danger"]),
                     xthreat=float(l["xthreat"]), received=float(l["received"]))
        with open(os.path.join(DATA, "prerun", f"{mid}.pkl"), "wb") as f:
            pickle.dump(samples, f)
        rows += [{k: s[k] for k in ("type_id", "retained", "danger", "duration")} for s in samples]
        print(mid, len(samples), flush=True)
    df = pd.DataFrame(rows)
    print(len(df), "samples; retained NaN", round(df.retained.isna().mean(), 3))
    print(df.groupby("type_id").agg(n=("danger", "size"), retained=("retained", "mean"),
                                    danger=("danger", "mean"), dur=("duration", "mean")))
    print("duration pctiles (frames):", df.duration.quantile([.5, .9, .99]).tolist())
