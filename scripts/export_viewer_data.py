"""
Export every run's scene and model outputs for the local viewer (viewer/).

    python scripts/export_viewer_data.py --traj gpu/f2_early [--base a1_runner_s2] [--out viewer/data]

Per run: the last pre-run frame (players, ball, runner, team), the runner's trail, the observed run, the labels,
and for all 10 run types: Model A paths (final and baseline), Model B probabilities, Model C retention / xthreat and
the combined value. Writes <out>/index.json and one <out>/m_<match>.json per match.
Raw pre-run samples and caches under data/open_v2 are written by our own scripts, not untrusted input.
"""
import argparse
import glob
import json
import os
import pickle
import sys

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from obrdm.config import OPEN_V2
sys.path.insert(0, os.path.dirname(__file__))
from obrdm.data.runs import build_stacked, match_split
from obrdm.scoring.scorer import NUM_TYPES, RunScorer, load_traj, xthreat_scale
from train_value import collate_v, target_table

TYPES = sorted(["run_ahead_of_the_ball", "support", "coming_short", "dropping_off", "cross_receiver",
                "behind", "pulling_wide", "overlap", "pulling_half_space", "underlap"])
META = ["player_name", "player_position", "team_shortname", "period", "minute_start", "second_start", "game_state",
        "team_score", "opponent_team_score", "team_in_possession_phase_type", "team_out_of_possession_phase_type",
        "distance_to_player_in_possession_start", "delta_to_last_defensive_line_start"]


def r1(a):
    return np.round(np.asarray(a, dtype=float), 1).tolist()


def r3(a):
    return np.round(np.asarray(a, dtype=float), 3).tolist()


@torch.no_grad()
def traj_paths(model, batch):
    """Paths [B, 10, H, 2] (offsets from the runner's last pre-run position) and durations [B, 10] in frames."""
    enc, lens = batch["enc"], batch["enc_lengths"]
    B = len(lens)
    paths, dur = [], []
    for t in range(NUM_TYPES):
        out = model(enc, lens, torch.full((B,), t))
        paths.append(out["paths"][:, 0])
        dur.append(out["log_dur"].exp())
    return torch.stack(paths, 1), torch.stack(dur, 1)


def cut(path, dur):
    n = int(np.clip(round(float(dur)), 5, 80))
    return r1(path[:n])


def scene(sample):
    """Players / ball of the last pre-run frame and the trail of every node over the pre-run window."""
    g = sample["enc"][-1]
    x = g.x.numpy()
    team = g.team_ids.numpy()
    ri = int(g.runner_idx)
    nodes = []
    for i in range(len(x)):
        kind = "ball" if bool(g.is_ball[i]) else ("runner" if i == ri else ("mate" if team[i] == team[ri] else "opp"))
        nodes.append([kind, *r1(x[i, :2]), *r1(x[i, 2:4] * 10), round(float(x[i, 4]), 1)])
    frames = sample["enc"][::-1][::2][::-1]                 # every 2nd pre-run frame, ending at the last one
    trail = None
    if all(len(f.x) == len(x) for f in frames):
        trail = [r1(f.x[:, :2].numpy()) for f in frames]
    return nodes, trail, ri


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--traj", required=True, help="final trajectory model, run name under runs/")
    ap.add_argument("--base", default="a1_runner_s2", help="baseline trajectory model shown next to it")
    ap.add_argument("--out", default="viewer/data")
    ap.add_argument("--min_prob", type=float, default=0.15, help="plausible = Model B probability at least this")
    ap.add_argument("--matches", type=int, default=0, help="debug: only the first N matches")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    data = build_stacked(6, 8, 2)
    train_m, val_m, test_m = match_split([r["match_id"] for r in data])
    split_of = {**{m: "train" for m in train_m}, **{m: "val" for m in val_m}, **{m: "test" for m in test_m}}
    tgt = target_table()
    for r in data:
        t = tgt.loc[(r["match_id"], r["event_id"])]
        r["xpass"], r["xt"] = float(t["xpass_completion"]), float(t["xthreat"])
    train = [r for r in data if r["match_id"] in set(train_m)]
    sc = RunScorer(xthreat_scale(train), traj=a.traj, min_prob=a.min_prob)
    base = load_traj(a.base)
    lab = pd.read_pickle(OPEN_V2 / "run_labels.pkl")
    lab["match_id"] = lab["match_id"].astype(str)
    lab = lab.drop_duplicates(["match_id", "event_id"]).set_index(["match_id", "event_id"])

    matches = sorted({r["match_id"] for r in data}, key=lambda m: (["test", "val", "train"].index(split_of[m]), m))
    if a.matches:
        matches = matches[:a.matches]
    index = []
    for mi, m in enumerate(matches):
        recs = [r for r in data if r["match_id"] == m]
        raw = {}
        with open(os.path.join(OPEN_V2, "prerun", f"{m}.pkl"), "rb") as f:
            for s in pickle.load(f):
                raw[s["event_id"]] = s
        parts, bpaths, bdur = [], [], []
        for b in DataLoader(recs, batch_size=64, shuffle=False, collate_fn=collate_v):
            parts.append(sc.score(b))
            p, d = traj_paths(base, b)
            bpaths.append(p)
            bdur.append(d)
        S = {k: torch.cat([p[k] for p in parts]) for k in parts[0]}
        BP, BD = torch.cat(bpaths), torch.cat(bdur)
        out = []
        for i, r in enumerate(recs):
            nodes, trail, ri = scene(raw[r["event_id"]])
            runner_xy = np.array(nodes[ri][1:3])
            n_obs = int(np.clip(min(r["duration"], len(r["target"])), 2, 80))
            row = lab.loc[(m, r["event_id"])]
            top3 = S["p_type"][i].topk(3).indices.tolist()
            rec_t = int(S["plausible_value"][i].argmax())
            t_true = r["type_id"]
            obs = r["target"].numpy()[:n_obs]
            e_new = np.linalg.norm(S["paths"][i, t_true].numpy()[:n_obs] - obs, axis=1)
            e_base = np.linalg.norm(BP[i, t_true].numpy()[:n_obs] - obs, axis=1)
            gain = float(S["plausible_value"][i].max() - S["value"][i, t_true]) if bool(S["plausible"][i, t_true]) else None
            ex = dict(
                id=f"{m}_{r['event_id']}", match=m, split=split_of[m], event=r["event_id"], type=r["type_id"],
                meta={k: (None if pd.isna(row[k]) else (row[k].item() if hasattr(row[k], "item") else row[k]))
                      for k in META},
                labels=dict(xpass=None if np.isnan(r["xpass"]) else round(r["xpass"], 3), xthreat=round(r["xt"], 4),
                            shot_goal=int(r["danger"]), duration=int(r["duration"]), retained=None
                            if r["retained"] != r["retained"] else float(r["retained"])),
                nodes=nodes, trail=trail, runner=ri, vel=r1(nodes[ri][3:5]),
                observed=r1(r["target"].numpy()[:n_obs] + runner_xy),
                p_type=r3(S["p_type"][i]), retention=r3(S["retention"][i]), xthreat=r3(S["xthreat"][i]),
                value=r3(S["value"][i]), plausible=S["plausible"][i].int().tolist(),
                dur=r1(S["duration"][i]), dur_base=r1(BD[i]),
                paths=[cut(S["paths"][i, t].numpy() + runner_xy, S["duration"][i, t]) for t in range(NUM_TYPES)],
                paths_base=[cut(BP[i, t].numpy() + runner_xy, BD[i, t]) for t in range(NUM_TYPES)],
                top3=top3, recommended=rec_t, hit=bool(top3[0] == r["type_id"]), gain=None if gain is None else round(gain, 4),
                err=dict(ade=round(float(e_new.mean()), 2), fde=round(float(e_new[-1]), 2),
                         ade_base=round(float(e_base.mean()), 2), fde_base=round(float(e_base[-1]), 2)))
            out.append(ex)
            index.append(dict(id=ex["id"], match=m, k=i, split=ex["split"], type=ex["type"], hit=ex["hit"],
                              top1=top3[0], rec=rec_t, p_true=round(ex["p_type"][r["type_id"]], 3),
                              player=ex["meta"]["player_name"], minute=ex["meta"]["minute_start"],
                              xthreat=ex["labels"]["xthreat"], shot_goal=ex["labels"]["shot_goal"], gain=ex["gain"],
                              ade=ex["err"]["ade"], ade_base=ex["err"]["ade_base"]))
        json.dump(out, open(os.path.join(a.out, f"m_{m}.json"), "w"), separators=(",", ":"))
        print(f"[{mi + 1}/{len(matches)}] match {m} ({split_of[m]}) {len(recs)} runs", flush=True)
    meta = dict(min_prob=a.min_prob, types=TYPES, matches=[dict(id=m, split=split_of[m]) for m in matches], traj=a.traj, base=a.base,
                n=len(index))
    json.dump(dict(meta=meta, runs=index), open(os.path.join(a.out, "index.json"), "w"), separators=(",", ":"))
    print("wrote", a.out)


if __name__ == "__main__":
    main()
