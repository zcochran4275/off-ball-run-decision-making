"""
Stage 1b: PreRunEncoder head for P(run starts in the next 1 s), on the same pre-run windows as A/B/C.

    python scripts/train_stage1b.py [--neg_rate 0.1] [--epochs 12]

Train matches: every positive moment plus negatives kept at rate neg_rate (decision Q4); the logit is shifted by
log(neg_rate) afterwards so probabilities refer to all moments. The best epoch is chosen on log loss over every
val moment (no subsampling). Encoder config as Model B (hidden 64, runner readout, kNN 6, stride 2).

Reads data/grid/windows/<id>.pt (scripts/build_windows.py). Writes runs/stage1b/: best.pth, summary.json,
per_match.csv, calibration.csv and scores.parquet (p_run for every grid row with a window).
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.dirname(__file__))
from obrdm.config import DATA, RUNS
from obrdm.data.split import get_split
from obrdm.graphs.build import StackedGraphs
from obrdm.models.encoders import PreRunEncoder
from obrdm.models.heads import RunStartModel
from obrdm.models.stage1_metrics import calibration_table, per_match_metrics, stage1_metrics
from train_traj import norm_stats

WIN = DATA / "grid" / "windows"
OUT = RUNS / "stage1b"
KEY = ["match_id", "frame_id", "player_id"]


def load_match(mid):
    return torch.load(WIN / f"{mid}.pt", weights_only=True, map_location="cpu")      # tensors, lists and dicts only


def records(mid, labels, keep=None):
    d = load_match(mid)
    idx = d["index"].numpy()
    y = labels.loc[idx].to_numpy()
    sel = np.ones(len(idx), bool) if keep is None else keep(y)
    out = []
    for i in np.flatnonzero(sel):
        stk = d["stk"][i]
        stk["x"] = torch.nan_to_num(stk["x"])    # 0.3% of windows were built before the fillna in windows.py
        out.append(dict(stk=stk, y=float(y[i]), index=int(idx[i])))
    return out


def collate(batch):
    xs, eas, eis, bvec, lens = [], [], [], [], []
    node_off = frame_off = 0
    for r in batch:
        s = r["stk"]
        nf = len(s["n_nodes"])
        lens.append(nf)
        eis.append(s["edge_index"].long() + node_off)
        bvec.append(torch.repeat_interleave(torch.arange(frame_off, frame_off + nf), s["n_nodes"]))
        node_off += int(s["n_nodes"].sum())
        frame_off += nf
        xs.append(s["x"])
        eas.append(s["edge_attr"])
    return dict(enc=StackedGraphs(torch.cat(xs), torch.cat(eis, 1), torch.cat(eas), torch.cat(bvec)),
                enc_lengths=lens, y=torch.tensor([r["y"] for r in batch]),
                index=torch.tensor([r["index"] for r in batch]))


@torch.no_grad()
def predict(model, recs, device, bs=256):
    model.eval()
    out, idx = [], []
    for b in DataLoader(recs, batch_size=bs, collate_fn=collate):
        out.append(torch.sigmoid(model.calibrated_logit(b["enc"].to(device), b["enc_lengths"])).cpu())
        idx.append(b["index"])
    return torch.cat(idx).numpy(), torch.cat(out).numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--neg_rate", type=float, default=0.1)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    OUT.mkdir(parents=True, exist_ok=True)

    grid = pd.read_parquet(DATA / "grid" / "moments.parquet")
    labels = grid.run_starts_next_1s.astype(int)
    split = get_split()
    t0 = time.time()
    train = [r for m in split["train"] for r in records(m, labels, lambda y: (y == 1) | (rng.random(len(y)) < a.neg_rate))]
    val = [r for m in split["val"] for r in records(m, labels)]
    print(f"train {len(train)} windows ({np.mean([r['y'] for r in train]):.3f} positive), val {len(val)} "
          f"({time.time() - t0:.0f}s to load)", flush=True)

    mean, std, escale = norm_stats(train)
    model = RunStartModel(PreRunEncoder(mean, std, escale, a.hidden, "runner", max_enc_len=10),
                          prior_shift=math.log(a.neg_rate)).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.epochs)
    loader = DataLoader(train, batch_size=a.bs, shuffle=True, collate_fn=collate)
    yv = labels.loc[[r["index"] for r in val]].to_numpy()

    best, history = 1e9, []
    for ep in range(a.epochs):
        model.train()
        t0, losses = time.time(), []
        for b in loader:
            loss = F.binary_cross_entropy_with_logits(model(b["enc"].to(device), b["enc_lengths"]), b["y"].to(device))
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            losses.append(loss.item())
        sched.step()
        _, pv = predict(model, val, device)
        mv = stage1_metrics(yv, pv)
        history.append(dict(epoch=ep, train_loss=float(np.mean(losses)), **{f"val_{k}": v for k, v in mv.items()}))
        print(f"ep {ep:2d} loss {np.mean(losses):.4f} val log loss {mv['log_loss']:.5f} AP {mv['average_precision']:.4f} "
              f"AUC {mv['roc_auc']:.4f} mean p {mv['mean_p']:.4f} ({time.time() - t0:.0f}s)", flush=True)
        if mv["log_loss"] < best:
            best = mv["log_loss"]
            torch.save(model.state_dict(), OUT / "best.pth")

    model.load_state_dict(torch.load(OUT / "best.pth", weights_only=True, map_location="cpu"))
    del train, val
    scores = []
    for m in sorted(grid.match_id.unique()):
        idx, p = predict(model, records(m, labels), device)
        scores.append(pd.DataFrame(dict(index=idx, p_run=p)))
    s = pd.concat(scores).set_index("index")
    df = grid.join(s, how="inner")
    y = df.run_starts_next_1s.astype(int)
    summary = dict(args=vars(a), best_val_log_loss=best, history=history,
                   rows_scored=len(df), rows_without_window=int(len(grid) - len(df)),
                   **{sp: stage1_metrics(y[df.split == sp], df.p_run[df.split == sp]) for sp in ("train", "val", "test")},
                   test_match_mean=per_match_metrics(df[df.split == "test"]).drop(columns="match_id").mean().to_dict())
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
    per_match_metrics(df).merge(df[["match_id", "split"]].drop_duplicates(), on="match_id").to_csv(
        OUT / "per_match.csv", index=False)
    pd.concat([calibration_table(y[df.split == sp], df.p_run[df.split == sp]).assign(split=sp)
               for sp in ("val", "test")]).to_csv(OUT / "calibration.csv", index=False)
    df[KEY + ["split", "p_run"]].to_parquet(OUT / "scores.parquet", index=False)
    for sp in ("val", "test"):
        print(sp, {k: round(v, 4) for k, v in summary[sp].items()})


if __name__ == "__main__":
    main()
