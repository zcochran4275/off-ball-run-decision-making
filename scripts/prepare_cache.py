"""
Turn each cached match (data/open_v2/<id>.pkl) into ready-to-train samples
(data/open_v2/cache/<id>.pkl): pre-run graphs, target path, labels, run type.

    python scripts/prepare_cache.py [--workers 8]

Building graphs per frame with pandas is the slow part of training, so it is
done once, in parallel across matches.
"""
import argparse
import glob
import os
import pickle
import sys
from multiprocessing import Pool

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from obrdm.config import OPEN_V2, RUN_TYPES, RUN_TYPE_TO_INT
from obrdm.graphs.build import Seq2SeqRunnerDataset, validate_seq2seq_run

DATA = str(OPEN_V2)


def process_match(path):
    torch.set_num_threads(1)
    mid = os.path.basename(path)[:-4]
    out = os.path.join(DATA, "cache", f"{mid}.pkl")
    if os.path.exists(out):
        return mid, "skip", 0
    with open(path, "rb") as f:
        d = pickle.load(f)
    merged, tracking, player_team = d["merged"], d["tracking"], d["player_team"]
    runs = merged[merged["event_subtype"].notna()].copy()
    runs = runs[runs["event_subtype"].isin(RUN_TYPES)]
    groups = {k: g for k, g in tracking.groupby(["match_id", "run_id"])}
    ok = runs.apply(lambda r: validate_seq2seq_run(r, groups), axis=1)
    runs = runs[ok]
    ds = Seq2SeqRunnerDataset(groups, runs, player_team[~player_team.index.duplicated()],
                              RUN_TYPE_TO_INT, pre_run_frames=20)
    samples = []
    for i in range(len(ds)):
        try:
            enc, tgt, shot, goal, tid, sp = ds[i]
        except Exception:
            continue
        if len(enc) == 0 or len(tgt) < 2:
            continue
        r = runs.iloc[i]
        samples.append(dict(enc=enc, target=tgt, shot=shot, goal=goal, type_id=tid,
                            start_pos=sp, match_id=mid, event_id=r["event_id"],
                            player_id=r["player_id"], x_start=float(r["x_start"]),
                            y_start=float(r["y_start"])))
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out + ".tmp", "wb") as f:
        pickle.dump(samples, f)
    os.replace(out + ".tmp", out)
    return mid, "ok", len(samples)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    paths = sorted(glob.glob(os.path.join(DATA, "*.pkl")))
    with Pool(args.workers) as p:
        for mid, status, n in p.imap_unordered(process_match, paths):
            print(f"{mid}: {status} {n} samples", flush=True)
