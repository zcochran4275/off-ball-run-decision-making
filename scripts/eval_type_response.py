"""
How much do Model A's predicted paths respond to the run type? (test matches, val-selected checkpoints)

    python scripts/eval_type_response.py a1_runner_s2 a2_notype_s2 [--diag]

Per model:
  accuracy     ADE / FDE / duration error (true type given)
  swap_gap     ADE with a random wrong type minus ADE with the true type
  spread_ratio predicted std across the 10 types in one situation / observed std of the 10 type means
               (forward, lateral toward the centre, heading, path length)
  recognise    a LightGBM on path features trained on REAL train paths recovers the requested type from the
               predicted path (true type; and every one of the 10 types requested for the same situation)
  len_ratio    predicted / observed mean path length (true type)
--diag also prints how well the type is predictable from pre-run features alone (LightGBM), overall and from
the runner's velocity only.
Results go to runs/<name>/type_response.json and runs/shape_analysis/ablations.csv.
Caches under data/open_v2 are written by our own scripts, not untrusted input.
"""
import argparse
import json
import os
import sys

import lightgbm as lgb
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.dirname(__file__))
from analyze_run_shapes import FEATS, TYPES, path_features, runner_y
from obrdm.data.runs import build_light, build_stacked, collate, match_split
from obrdm.models.encoders import PreRunEncoder
from obrdm.models.heads import TrajectoryModel
from train_traj import norm_stats

RUNS = "runs"
SPREAD = ["fwd", "lat_in", "heading_deg", "path_len"]


def load_model(name, train):
    a = json.load(open(os.path.join(RUNS, name, "summary.json")))["args"]
    mean, std, escale = norm_stats(train)
    enc = PreRunEncoder(mean, std, escale, a["hidden"], a["readout"], max_enc_len=20 // a["stride"])
    m = TrajectoryModel(enc, K=a["K"], use_type=bool(a["use_type"]), cv_residual=not a["no_cv"],
                        per_type_head=a.get("per_type_head", False), film_init=a.get("film_init", 0.0),
                        cv_gate=a.get("cv_gate", False), cv_scale=a.get("cv_scale", 1.0),
                        type_drop=a.get("type_drop", 0.0), type_token=a.get("type_token", False))
    m.load_state_dict(torch.load(os.path.join(RUNS, name, "best.pth"), weights_only=True, map_location="cpu"))
    return m.eval(), a


def obs_n(r):
    return int(np.clip(min(r["duration"], len(r["target"])), 2, 80))


def feats_of(r, P, n, side):
    return path_features(P[:n], side)


def evaluate(name, data, train, test, clf, rng, w=1.0):
    model, args = load_model(name, train)
    rows = []                                   # one dict per (run, requested type)
    ade_true, fde_true, ade_swap, dur_ae = [], [], [], []
    with torch.no_grad():
        for s in range(0, len(test), 64):
            recs = test[s:s + 64]
            b = collate(recs)
            B = len(recs)
            P, D = [], []
            for t in range(10):
                out = model(b["enc"], b["enc_lengths"], torch.full((B,), t))
                top = out["mode_logits"].argmax(1)
                p = out["paths"][torch.arange(B), top]
                if w != 1.0:        # guidance: move from the no-type path toward the typed one (needs --type_drop)
                    null = model(b["enc"], b["enc_lengths"], torch.full((B,), 10))["paths"][:, 0]
                    p = null + w * (p - null)
                P.append(p.numpy())
                D.append(out["log_dur"].exp().numpy())
            for i, r in enumerate(recs):
                side = 1.0 if runner_y(r) < 0 else -1.0
                tgt, n = r["target"].numpy(), obs_n(r)
                t = r["type_id"]
                wrong = int(rng.choice([u for u in range(10) if u != t]))
                for u, tag in ((t, "true"), (wrong, "swap")):
                    err = np.linalg.norm(P[u][i][:n] - tgt[:n], axis=1)
                    if tag == "true":
                        ade_true.append(err.mean())
                        fde_true.append(err[-1])
                        dur_ae.append(abs(D[t][i] - r["duration"]))
                    else:
                        ade_swap.append(err.mean())
                for u in range(10):
                    npred = int(np.clip(round(float(D[u][i])), 2, 80))
                    rows.append(dict(run=s + i, req=u, true=t, **path_features(P[u][i][:npred], side)))
    pr = pd.DataFrame(rows)

    # spread ratio
    obs = pd.DataFrame([dict(type=r["type_id"], **path_features(r["target"].numpy()[:obs_n(r)],
                                                               1.0 if runner_y(r) < 0 else -1.0)) for r in test])
    obs_std = obs.groupby("type")[SPREAD].mean().std(ddof=0)
    pred_std = pr.groupby("run")[SPREAD].apply(lambda g: g.std(ddof=0)).mean()
    spread = {f: float(pred_std[f] / obs_std[f]) for f in SPREAD}

    # requested-type recognisability
    hit = clf.predict(pr[FEATS]) == pr["req"].values
    own = pr["req"].values == pr["true"].values
    recog = dict(true_type=float(hit[own].mean()), all_requested=float(hit.mean()),
                 real_test_paths=float((clf.predict(obs[FEATS]) == obs["type"].values).mean()))

    # length bias per type
    plen = pr[own].groupby("true")["path_len"].mean().values / obs.groupby("type")["path_len"].mean().values
    res = dict(ade=float(np.mean(ade_true)), fde=float(np.mean(fde_true)), dur_ae=float(np.mean(dur_ae)),
               swap_gap=float(np.mean(ade_swap) - np.mean(ade_true)), spread_ratio=spread, recognise=recog,
               len_ratio_mean=float(plen.mean()), len_ratio_by_type=dict(zip(TYPES, plen.round(3).tolist())))
    json.dump(res, open(os.path.join(RUNS, name, "type_response.json" if w == 1.0 else f"type_response_w{w}.json"), "w"),
              indent=1)
    return res


def type_predictability(train, test):
    """LightGBM type classifier from pre-run features: all features, and runner velocity only."""
    from baselines import CAT, FEATS as BF, feature_table
    light = build_light()
    df = feature_table(light)
    df["vx"] = [r["vel"][0] for r in light]
    df["vy"] = [r["vel"][1] for r in light]
    df["speed"] = np.hypot(df.vx, df.vy)
    df["heading_in"] = np.degrees(np.arctan2(df.vy * np.where(df.y_start < 0, 1, -1), df.vx))
    tr, te = df.match_id.isin({r["match_id"] for r in train}), df.match_id.isin({r["match_id"] for r in test})
    prm = dict(n_estimators=200, learning_rate=0.05, num_leaves=15, subsample=0.8, subsample_freq=1,
               colsample_bytree=0.8, verbose=-1)
    out = {}
    for tag, cols in (("pre-run velocity only", ["speed", "heading_in"]),
                      ("velocity + position", ["speed", "heading_in", "x_start", "y_start"]),
                      ("all start-of-run features + velocity", BF + CAT + ["speed", "heading_in"])):
        g = lgb.LGBMClassifier(**prm).fit(df.loc[tr, cols], df.loc[tr, "type_id"])
        pred = g.predict(df.loc[te, cols])
        y = df.loc[te, "type_id"].values
        out[tag] = dict(top1=float((pred == y).mean()), per_type={TYPES[t]: round(float((pred[y == t] == t).mean()), 2)
                                                               for t in range(10)})
    print("\nType predictability from pre-run features (test)")
    for k, v in out.items():
        print(f"  {k:40s} top-1 {v['top1']:.3f}  {v['per_type']}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("names", nargs="+")
    ap.add_argument("--diag", action="store_true")
    ap.add_argument("--guidance", default="1", help="comma-separated guidance weights (models trained with --type_drop)")
    a = ap.parse_args()

    data = build_stacked(6, 8, 2)
    train_m, _, test_m = match_split([r["match_id"] for r in data])
    train = [r for r in data if r["match_id"] in set(train_m)]
    test = [r for r in data if r["match_id"] in set(test_m)]
    if a.diag:
        type_predictability(train, test)

    # path-feature classifier trained on real train paths
    X = pd.DataFrame([path_features(r["target"].numpy()[:obs_n(r)], 1.0 if runner_y(r) < 0 else -1.0) for r in train])
    clf = lgb.LGBMClassifier(n_estimators=200, learning_rate=0.05, num_leaves=15, subsample=0.8,
                             subsample_freq=1, colsample_bytree=0.8, verbose=-1).fit(X[FEATS], [r["type_id"] for r in train])

    table = {}
    runs = [(n, float(w)) for n in a.names for w in a.guidance.split(",")]
    for name, w in runs:
        res = evaluate(name, data, train, test, clf, np.random.default_rng(0), w)
        table[name if w == 1.0 else f"{name}@w{w:g}"] = {"ade": res["ade"], "fde": res["fde"], "dur_ae": res["dur_ae"], "swap_gap": res["swap_gap"],
                       **{f"spread_{k}": v for k, v in res["spread_ratio"].items()},
                       "recog_true": res["recognise"]["true_type"], "recog_all": res["recognise"]["all_requested"],
                       "len_ratio": res["len_ratio_mean"]}
    df = pd.DataFrame(table).T
    pd.set_option("display.width", 200, "display.max_columns", 30)
    print(f"\nreal test paths recognised by the classifier: {res['recognise']['real_test_paths']:.3f}")
    print(df.round(3).to_string())
    out = "runs/shape_analysis/ablations.csv"
    os.makedirs(os.path.dirname(out), exist_ok=True)
    old = pd.read_csv(out, index_col=0) if os.path.exists(out) else pd.DataFrame()
    pd.concat([old.drop(index=df.index, errors="ignore"), df]).to_csv(out)


if __name__ == "__main__":
    main()
