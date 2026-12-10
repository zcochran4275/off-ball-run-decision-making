"""
Model B: run-type policy from the pre-run window (single match split).

    python scripts/train_type.py --name b1_runner

Reports test top-1 / top-3 / NLL next to the class prior and a LightGBM on start-of-run features trained on
the same train matches. Caches under data/open_v2 are written by our own scripts, not untrusted input.
"""
import argparse
import json
import os
import sys
import time

import lightgbm as lgb
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.dirname(__file__))
from baselines import CAT, FEATS, feature_table
from obrdm.data.runs import build_light, build_stacked, collate, match_split, to_device
from obrdm.models.encoders import PreRunEncoder
from obrdm.models.heads import TypeModel
from train_traj import norm_stats


def evaluate(model, loader, device):
    model.eval()
    lp, y = [], []
    with torch.no_grad():
        for b in loader:
            b = to_device(b, device)
            lp.append(F.log_softmax(model(b["enc"], b["enc_lengths"]), -1).cpu())
            y.append(b["type_id"].cpu())
    return torch.cat(lp).numpy(), torch.cat(y).numpy()


def metrics(logp, y):
    nll = -logp[np.arange(len(y)), y].mean()
    top3 = (np.argsort(-logp, 1)[:, :3] == y[:, None]).any(1).mean()
    pred = logp.argmax(1)
    recall = np.mean([(pred[y == k] == k).mean() for k in np.unique(y)])
    return dict(top1=float((pred == y).mean()), top3=float(top3), nll=float(nll), macro_recall=float(recall))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--readout", default="runner", choices=["pool", "runner"])
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--knn", type=int, default=6)
    ap.add_argument("--stride", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    data = build_stacked(a.knn, 8, a.stride)
    train_m, val_m, test_m = match_split([r["match_id"] for r in data])
    pick = lambda ms: [r for r in data if r["match_id"] in ms]
    train, val, test = pick(set(train_m)), pick(set(val_m)), pick(set(test_m))
    mean, std, escale = norm_stats(train)
    mk = lambda d, sh: DataLoader(d, batch_size=a.bs, shuffle=sh, collate_fn=collate)
    tr_l, va_l, te_l = mk(train, True), mk(val, False), mk(test, False)
    model = TypeModel(PreRunEncoder(mean, std, escale, a.hidden, a.readout, max_enc_len=20 // a.stride)).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.epochs)
    out_dir = os.path.join("runs", a.name)
    os.makedirs(out_dir, exist_ok=True)

    best = 1e9
    for ep in range(a.epochs):
        model.train()
        t0, tot = time.time(), []
        for b in tr_l:
            b = to_device(b, device)
            loss = F.cross_entropy(model(b["enc"], b["enc_lengths"]), b["type_id"])
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            tot.append(loss.item())
        sched.step()
        m = metrics(*evaluate(model, va_l, device))
        print(f"ep {ep:2d} loss {np.mean(tot):.3f} val top1 {m['top1']:.3f} top3 {m['top3']:.3f} nll {m['nll']:.3f} "
              f"({time.time() - t0:.0f}s)", flush=True)
        if m["nll"] < best:
            best = m["nll"]
            torch.save(model.state_dict(), os.path.join(out_dir, "best.pth"))
    model.load_state_dict(torch.load(os.path.join(out_dir, "best.pth"), weights_only=True, map_location="cpu"))
    test_m_ = metrics(*evaluate(model, te_l, device))

    # baselines on the same matches
    df = feature_table(build_light())
    tr_df = df[df.match_id.isin(train_m)]
    te_df = df[df.match_id.isin(test_m)]
    prior = np.bincount(tr_df.type_id, minlength=10) / len(tr_df)
    y = te_df.type_id.values
    prior_m = metrics(np.tile(np.log(prior), (len(y), 1)), y)
    gbm = lgb.LGBMClassifier(n_estimators=200, learning_rate=0.05, num_leaves=15, subsample=0.8,
                             subsample_freq=1, colsample_bytree=0.8, verbose=-1)
    gbm.fit(tr_df[FEATS + CAT], tr_df.type_id)
    gbm_m = metrics(np.log(np.clip(gbm.predict_proba(te_df[FEATS + CAT]), 1e-6, 1)), y)
    summary = dict(args=vars(a), best_val_nll=best, test=test_m_, test_prior=prior_m, test_lightgbm=gbm_m)
    json.dump(summary, open(os.path.join(out_dir, "summary.json"), "w"), indent=1)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
