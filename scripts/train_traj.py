"""
Model A: pre-run trajectory forecaster.

    python scripts/train_traj.py --name a1_runner --readout runner --use_type 1
    python scripts/train_traj.py --name a3_k6 --K 6

Inputs are only frames before frame_start. Run length is never an input (duration head instead).
Best epoch is chosen on val ADE; test metrics go to runs/<name>/summary.json together with the
constant-velocity baseline on the same runs. Caches under data/open_v2 are written by our own scripts
(build_prerun_cache.py / obrdm.data.runs.build_stacked), not untrusted input.
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from obrdm.data.runs import H, build_stacked, collate, match_split, to_device
from obrdm.models.encoders import PreRunEncoder
from obrdm.models.heads import TrajectoryModel
from obrdm.models.losses import fit_path_classifier, traj_loss, traj_metrics


def norm_stats(train):
    x = torch.cat([r["stk"]["x"][:, :8] for r in train[::5]])
    ea = torch.cat([r["stk"]["edge_attr"] for r in train[::5]])
    return x.mean(0), x.std(0), ea.std(0)


def run_eval(model, loader, device):
    model.eval()
    acc = {}
    with torch.no_grad():
        for b in loader:
            b = to_device(b, device)
            out = model(b["enc"], b["enc_lengths"], b["type_id"])
            for k, v in traj_metrics(out, b).items():
                acc.setdefault(k, []).append(v.cpu())
    return {k: torch.cat(v).float().mean().item() for k, v in acc.items()}


def cv_baseline(loader, device):
    """Constant-velocity extrapolation of the runner's last pre-run velocity, same runs."""
    ade, fde = [], []
    for b in loader:
        x, bv = b["enc"].x, b["enc"].batch
        last = torch.cumsum(torch.tensor(b["enc_lengths"]), 0) - 1
        runner = (x[:, 8] > 0.5)
        vel = torch.zeros(int(sum(b["enc_lengths"])), 2)
        vel[bv[runner]] = x[runner, 2:4] * 10
        vel = vel[last]
        t = torch.arange(H)[None, :, None] / 10.0
        err = (vel[:, None] * t - b["target"]).norm(dim=-1)
        L = b["dec_len"]
        m = (torch.arange(H)[None] < L[:, None]).float()
        ade.append((err * m).sum(1) / m.sum(1))
        fde.append(err[torch.arange(len(L)), L - 1])
    return torch.cat(ade).mean().item(), torch.cat(fde).mean().item()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--readout", default="runner", choices=["pool", "runner"])
    ap.add_argument("--use_type", type=int, default=1)
    ap.add_argument("--K", type=int, default=1)
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--knn", type=int, default=6)
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--no_cv", action="store_true", help="drop the constant-velocity residual")
    ap.add_argument("--per_type_head", action="store_true", help="one output head per run type")
    ap.add_argument("--film_init", type=float, default=0.0, help="std of FiLM weight init (0 = zeros)")
    ap.add_argument("--lam_end", type=float, default=0.0, help="weight of the end-point squared error")
    ap.add_argument("--dur_asym", type=float, default=1.0, help="extra weight on under-predicted duration")
    ap.add_argument("--early_w", type=float, default=1.0, help="position-error weight on the first 15 frames")
    ap.add_argument("--lam_v0", type=float, default=0.0, help="weight of the start position/velocity term")
    ap.add_argument("--cv_gate", action="store_true", help="learned per-type scale on the velocity residual")
    ap.add_argument("--cv_scale", type=float, default=1.0, help="fraction of the pre-run velocity in the CV residual")
    ap.add_argument("--type_drop", type=float, default=0.0, help="prob. of replacing the type by a null type")
    ap.add_argument("--type_token", action="store_true", help="type embedding as an extra decoder memory token")
    ap.add_argument("--lam_con", type=float, default=0.0, help="weight of the type-recovery loss on predicted paths")
    ap.add_argument("--huber", action="store_true", help="Huber instead of squared position error")
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--wd", type=float, default=0.0, help="Adam weight decay")
    ap.add_argument("--balance", action="store_true", help="sample runs with weight 1/sqrt(type frequency)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max_runs", type=int, default=0, help="debug: limit training runs")
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    data = build_stacked(a.knn, 8, a.stride)
    train_m, val_m, test_m = match_split([r["match_id"] for r in data])
    pick = lambda ms: [r for r in data if r["match_id"] in ms]
    train, val, test = pick(set(train_m)), pick(set(val_m)), pick(set(test_m))
    if a.max_runs:
        train = train[:a.max_runs]
    mean, std, escale = norm_stats(train)
    mk = lambda d, sh: DataLoader(d, batch_size=a.bs, shuffle=sh, collate_fn=collate)
    tr_l, va_l, te_l = mk(train, True), mk(val, False), mk(test, False)
    if a.balance:
        cnt = np.bincount([r["type_id"] for r in train], minlength=10)
        w = torch.tensor([1.0 / np.sqrt(cnt[r["type_id"]]) for r in train], dtype=torch.double)
        tr_l = DataLoader(train, batch_size=a.bs, collate_fn=collate,
                          sampler=torch.utils.data.WeightedRandomSampler(w, len(train), replacement=True))
    print(f"train {len(train)} val {len(val)} test {len(test)} runs on {device}", flush=True)

    enc = PreRunEncoder(mean, std, escale, a.hidden, a.readout, max_enc_len=20 // a.stride, dropout=a.dropout)
    model = TrajectoryModel(enc, K=a.K, use_type=bool(a.use_type), cv_residual=not a.no_cv,
                            per_type_head=a.per_type_head, film_init=a.film_init, cv_gate=a.cv_gate,
                            cv_scale=a.cv_scale, dropout=a.dropout, type_drop=a.type_drop,
                            type_token=a.type_token).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=a.lr, weight_decay=a.wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.epochs)
    out_dir = os.path.join("runs", a.name)
    os.makedirs(out_dir, exist_ok=True)

    clf = None
    if a.lam_con > 0:
        assert a.K == 1 and not a.type_drop, "type-recovery loss: single path, no null type"
        side = lambda r: 1.0 if float(r["stk"]["x"][-int(r["stk"]["n_nodes"][-1]):][
            r["stk"]["x"][-int(r["stk"]["n_nodes"][-1]):, 8] > 0.5][0, 1]) < 0 else -1.0
        tb = collate(train)
        clf, acc = fit_path_classifier(tb["target"], tb["dec_len"], torch.tensor([side(r) for r in train]),
                                       tb["type_id"])
        clf = clf.to(device)
        print(f"path-type classifier on real train paths: top-1 {acc:.3f}", flush=True)

    key = "ade_min" if a.K == 1 else "ade_top"
    best, hist = 1e9, []
    for ep in range(a.epochs):
        model.train()
        t0, tot = time.time(), []
        for b in tr_l:
            b = to_device(b, device)
            out = model(b["enc"], b["enc_lengths"], b["type_id"])
            loss, parts = traj_loss(out, b, dur_asym=a.dur_asym, lam_end=a.lam_end, early_w=a.early_w,
                                    lam_v0=a.lam_v0, huber=a.huber, clf=clf, lam_con=a.lam_con)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            tot.append(loss.item())
        sched.step()
        v = run_eval(model, va_l, device)
        hist.append(dict(epoch=ep, train_loss=float(np.mean(tot)), **{f"val_{k}": x for k, x in v.items()}))
        print(f"ep {ep:2d} loss {np.mean(tot):.3f} val ADE {v[key]:.2f} FDE {v[key.replace('ade', 'fde')]:.2f} "
              f"dur_ae {v['dur_ae']:.1f} ({time.time() - t0:.0f}s)", flush=True)
        if v[key] < best:
            best = v[key]
            torch.save(model.state_dict(), os.path.join(out_dir, "best.pth"))

    model.load_state_dict(torch.load(os.path.join(out_dir, "best.pth"), weights_only=True, map_location="cpu"))
    test_res = run_eval(model, te_l, device)
    cv_ade, cv_fde = cv_baseline(te_l, device)
    sens = None
    if a.use_type:      # how much the endpoint moves when only the run type is changed
        model.eval()
        ends = []
        with torch.no_grad():
            for b in te_l:
                b = to_device(b, device)
                e = torch.stack([model(b["enc"], b["enc_lengths"], torch.full_like(b["type_id"], t))["paths"][:, 0, 40]
                                 for t in range(10)], 1)
                ends.append((e - e.mean(1, keepdim=True)).norm(dim=-1).mean(1).cpu())
        sens = torch.cat(ends).mean().item()
    summary = dict(args=vars(a), best_val=best, test=test_res, test_cv_baseline=dict(ade=cv_ade, fde=cv_fde),
                   type_sensitivity_m_at_4s=sens)
    json.dump(summary, open(os.path.join(out_dir, "summary.json"), "w"), indent=1)
    with open(os.path.join(out_dir, "history.json"), "w") as f:
        json.dump(hist, f)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
