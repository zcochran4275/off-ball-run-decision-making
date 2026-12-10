"""Light per-run table for pre-run models (no graphs) and the shared match-level split."""
import glob
import os
import pickle

import numpy as np

from obrdm.config import OPEN_V2
from obrdm.data.split import match_split  # noqa: F401  (re-exported for the scripts)

DATA = str(OPEN_V2)
LIGHT = os.path.join(DATA, "prerun_light.pkl")
H = 80   # trajectory horizon in frames (99th pct of run duration is 77)


def build_light():
    """Per-run dict with target path, runner velocity at the last pre-run frame, type and labels."""
    if os.path.exists(LIGHT):
        with open(LIGHT, "rb") as f:
            return pickle.load(f)
    out = []
    for p in sorted(glob.glob(os.path.join(DATA, "prerun", "*.pkl"))):
        with open(p, "rb") as f:
            for s in pickle.load(f):
                g = s["enc"][-1]                      # last pre-run frame; runner kinematics unmasked
                v = g.x[int(g.runner_idx)][2:4].numpy() * 10.0   # dx,dy per frame -> m/s
                out.append(dict(match_id=str(s["match_id"]), event_id=s["event_id"], type_id=s["type_id"],
                                target=s["target"].numpy(), vel=v, start_pos=np.asarray(s["start_pos"]),
                                retained=s["retained"], danger=s["danger"], duration=s["duration"]))
    with open(LIGHT, "wb") as f:
        pickle.dump(out, f)
    return out




# ---------------------------------------------------------------------------
# Stacked encoder tensors (fast path) + collate
# ---------------------------------------------------------------------------
import torch

from obrdm.graphs.build import StackedGraphs, stack_enc_graphs


def stacked_path(knn, stride):
    return os.path.join(DATA, f"prerun_stk_k{knn}_s{stride}.pt")


def build_stacked(knn=6, hub_k=8, stride=1):
    """One dict per run: stk (x, edge_index, edge_attr, n_nodes), target, type_id, labels. Cached on disk."""
    path = stacked_path(knn, stride)
    if os.path.exists(path):
        return torch.load(path, weights_only=False, map_location="cpu")   # our own cache, plain dicts of tensors
    out = []
    for p in sorted(glob.glob(os.path.join(DATA, "prerun", "*.pkl"))):
        with open(p, "rb") as f:
            for s in pickle.load(f):
                out.append(dict(stk=stack_enc_graphs(s["enc"], knn=knn, hub_k=hub_k, stride=stride),
                                target=s["target"], type_id=int(s["type_id"]), match_id=str(s["match_id"]),
                                event_id=s["event_id"], duration=int(s["duration"]), retained=s["retained"],
                                danger=int(s["danger"]), xthreat=s["xthreat"], received=s["received"]))
    torch.save(out, path)
    return out


def collate(batch, horizon=H):
    xs, eas, eis, bvec, enc_lengths = [], [], [], [], []
    node_off = frame_off = 0
    for r in batch:
        s = r["stk"]
        nf = len(s["n_nodes"])
        enc_lengths.append(nf)
        eis.append(s["edge_index"].long() + node_off)
        bvec.append(torch.repeat_interleave(torch.arange(frame_off, frame_off + nf), s["n_nodes"]))
        node_off += int(s["n_nodes"].sum())
        frame_off += nf
        xs.append(s["x"])
        eas.append(s["edge_attr"])
    dec_len = torch.tensor([min(len(r["target"]), horizon) for r in batch])
    target = torch.zeros(len(batch), horizon, 2)
    for i, r in enumerate(batch):
        target[i, :dec_len[i]] = r["target"][:dec_len[i]]
    return dict(
        enc=StackedGraphs(torch.cat(xs), torch.cat(eis, dim=1), torch.cat(eas), torch.cat(bvec)),
        enc_lengths=enc_lengths, target=target, dec_len=dec_len,
        duration=torch.tensor([r["duration"] for r in batch], dtype=torch.float),
        type_id=torch.tensor([r["type_id"] for r in batch]),
        retained=torch.tensor([r["retained"] for r in batch], dtype=torch.float),
        danger=torch.tensor([r["danger"] for r in batch]))


def to_device(b, device):
    return {k: (v.to(device) if hasattr(v, "to") else v) for k, v in b.items()}
