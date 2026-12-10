"""
Model C2: per-run-type value heads (single match split).

    python scripts/train_value.py --name c2_xthreat

retention = xpass_completion   expected pass completion to the runner (continuous, soft-target BCE)
danger    = xthreat            threat of receiving the ball at the run's end point (continuous, Huber)

Test R^2 / MAE are reported next to a train-mean predictor and a LightGBM (start-of-run features + run type)
trained on the same matches. Caches under data/open_v2 are written by our own scripts, not untrusted input.
"""
import argparse
import json
import os
import sys
import time

import lightgbm as lgb
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from obrdm.config import OPEN_V2
sys.path.insert(0, os.path.dirname(__file__))
from baselines import CAT, FEATS, feature_table
from obrdm.data.runs import build_light, build_stacked, collate, match_split, to_device
from obrdm.models.encoders import PreRunEncoder
from obrdm.models.heads import ValueModel
from train_traj import norm_stats


def target_table():
    """(match_id, event_id) -> xpass_completion, xthreat."""
    lab = pd.read_pickle(OPEN_V2 / "run_labels.pkl")     # written by our own scripts
    lab["match_id"] = lab["match_id"].astype(str)
    for c in ("xpass_completion", "xthreat"):
        lab[c] = pd.to_numeric(lab[c], errors="coerce")
    return lab.drop_duplicates(["match_id", "event_id"]).set_index(["match_id", "event_id"])[
        ["xpass_completion", "xthreat"]]


def collate_v(batch):
    b = collate(batch)
    b["xpass"] = torch.tensor([r["xpass"] for r in batch], dtype=torch.float)
    b["xt"] = torch.tensor([r["xt"] for r in batch], dtype=torch.float)
    return b


def losses(model, b, scale):
    ret, xt = model(b["enc"], b["enc_lengths"])
    ar = torch.arange(len(b["type_id"]), device=ret.device)
    ok_r, ok_e = ~torch.isnan(b["xpass"]), ~torch.isnan(b["xt"])
    l_ret = F.binary_cross_entropy_with_logits(ret[ar, b["type_id"]][ok_r], b["xpass"][ok_r])
    l_xt = F.smooth_l1_loss(xt[ar, b["type_id"]][ok_e], (b["xt"] / scale)[ok_e])
    return l_ret, l_xt


def predict(model, loader, device, scale):
    model.eval()
    out = {k: [] for k in ("ret", "xt_pred", "xpass", "xt", "danger", "all_ret", "all_xt")}
    with torch.no_grad():
        for b in loader:
            b = to_device(b, device)
            ret, xt = model(b["enc"], b["enc_lengths"])
            ar = torch.arange(len(b["type_id"]), device=device)
            out["ret"].append(ret[ar, b["type_id"]].sigmoid().cpu())
            out["xt_pred"].append((xt[ar, b["type_id"]] * scale).cpu())
            out["xpass"].append(b["xpass"].cpu())
            out["xt"].append(b["xt"].cpu())
            out["danger"].append(b["danger"].cpu())
            out["all_ret"].append(ret.sigmoid().cpu())
            out["all_xt"].append((xt * scale).cpu())
    return {k: torch.cat(v).numpy() for k, v in out.items()}


def reg(y, p, mean_pred):
    ok = ~np.isnan(y)
    y, p = y[ok], p[ok]
    ss = ((y - y.mean()) ** 2).sum()
    return dict(r2=float(1 - ((y - p) ** 2).sum() / ss), mae=float(np.abs(y - p).mean()),
                mae_train_mean=float(np.abs(y - mean_pred).mean()), pearson=float(np.corrcoef(y, p)[0, 1]),
                spearman=float(spearmanr(y, p)[0]))


def calibration(y, p, bins=5):
    ok = ~np.isnan(y)
    y, p = y[ok], p[ok]
    edges = np.quantile(p, np.linspace(0, 1, bins + 1))
    idx = np.clip(np.searchsorted(edges, p, side="right") - 1, 0, bins - 1)
    return [dict(mean_pred=float(p[idx == i].mean()), obs_mean=float(y[idx == i].mean()), n=int((idx == i).sum()))
            for i in range(bins)]


def report(pr, means):
    return dict(retention=reg(pr["xpass"], pr["ret"], means[0]), xthreat=reg(pr["xt"], pr["xt_pred"], means[1]),
                xthreat_auc_vs_shot_or_goal=float(roc_auc_score(pr["danger"] > 0, pr["xt_pred"])))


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
    tgt = target_table()
    for r in data:
        t = tgt.loc[(r["match_id"], r["event_id"])]
        r["xpass"], r["xt"] = float(t["xpass_completion"]), float(t["xthreat"])
    pick = lambda ms: [r for r in data if r["match_id"] in ms]
    train, val, test = pick(set(train_m)), pick(set(val_m)), pick(set(test_m))
    xt_tr = np.array([r["xt"] for r in train])
    xp_tr = np.array([r["xpass"] for r in train])
    scale = float(np.nanstd(xt_tr))
    means = (float(np.nanmean(xp_tr)), float(np.nanmean(xt_tr)))
    print(f"xthreat train mean {means[1]:.4f} std {scale:.4f}; xpass mean {means[0]:.3f}", flush=True)

    mean, std, escale = norm_stats(train)
    mk = lambda d, sh: DataLoader(d, batch_size=a.bs, shuffle=sh, collate_fn=collate_v)
    tr_l, va_l, te_l = mk(train, True), mk(val, False), mk(test, False)
    model = ValueModel(PreRunEncoder(mean, std, escale, a.hidden, a.readout, max_enc_len=20 // a.stride)).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=a.lr, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.epochs)
    out_dir = os.path.join("runs", a.name)
    os.makedirs(out_dir, exist_ok=True)

    best = -1e9
    for ep in range(a.epochs):
        model.train()
        t0, tot = time.time(), []
        for b in tr_l:
            b = to_device(b, device)
            l_ret, l_xt = losses(model, b, scale)
            opt.zero_grad()
            (l_ret + l_xt).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            tot.append([l_ret.item(), l_xt.item()])
        sched.step()
        v = report(predict(model, va_l, device, scale), means)
        score = v["retention"]["r2"] + v["xthreat"]["r2"]
        print(f"ep {ep:2d} loss ret {np.mean(tot, 0)[0]:.3f} xt {np.mean(tot, 0)[1]:.3f} | val xpass R2 "
              f"{v['retention']['r2']:.3f} MAE {v['retention']['mae']:.3f} | xthreat R2 {v['xthreat']['r2']:.3f} "
              f"MAE {v['xthreat']['mae']:.4f} ({time.time() - t0:.0f}s)", flush=True)
        if score > best:
            best = score
            torch.save(model.state_dict(), os.path.join(out_dir, "best.pth"))
    model.load_state_dict(torch.load(os.path.join(out_dir, "best.pth"), weights_only=True, map_location="cpu"))
    pr = predict(model, te_l, device, scale)
    test_res = report(pr, means)
    test_res["calibration_retention"] = calibration(pr["xpass"], pr["ret"])
    test_res["calibration_xthreat"] = calibration(pr["xt"], pr["xt_pred"])
    # spread across run types for the same situation (is the type actually used?)
    test_res["cf_spread"] = dict(retention=float(pr["all_ret"].std(1).mean()), xthreat=float(pr["all_xt"].std(1).mean()))

    df = feature_table(build_light())
    df["type_cat"] = df["type_id"].astype("category")
    df = df.join(tgt, on=["match_id", "event_id"])
    cols = FEATS + CAT + ["type_cat"]
    tr_df, te_df = df[df.match_id.isin(train_m)], df[df.match_id.isin(test_m)]
    prm = dict(n_estimators=200, learning_rate=0.05, num_leaves=15, subsample=0.8, subsample_freq=1,
               colsample_bytree=0.8, verbose=-1)
    gbm = {}
    for name, col, m in (("retention", "xpass_completion", means[0]), ("xthreat", "xthreat", means[1])):
        ok = tr_df[col].notna()
        g = lgb.LGBMRegressor(**prm).fit(tr_df.loc[ok, cols], tr_df.loc[ok, col])
        gbm[name] = reg(te_df[col].values, g.predict(te_df[cols]), m)
    summary = dict(args=vars(a), best_val_r2_sum=best, test=test_res, test_lightgbm=gbm)
    json.dump(summary, open(os.path.join(out_dir, "summary.json"), "w"), indent=1)
    print(json.dumps({k: v for k, v in summary.items() if k != "args"}, indent=1))


if __name__ == "__main__":
    main()
