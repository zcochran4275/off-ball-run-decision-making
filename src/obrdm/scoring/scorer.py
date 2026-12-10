"""
Combined run scorer: for one pre-run situation, rank every run type by expected value.

    p_type     Model B   how often this run type is chosen in this situation
    retention  Model C   expected pass completion to the runner if the run is made as that type
    xthreat    Model C   threat of receiving the ball where that run ends
    value      = retention * xthreat   (threat only counts if the pass is completed)
    plausible  the types with p_type >= min_prob (always including the most likely one), or the top-k types by
               p_type when min_prob is None; recommendations rank only these by value
    path       Model A   expected path under that run type, cut at the predicted duration

All three models read the same frames before frame_start; none sees anything from the run itself.
Values for run types the player did not choose are counterfactual and not validated by the data
(selection bias: players pick types that suit the situation).
"""
import json
import os

import numpy as np
import torch

from obrdm.data.runs import H
from obrdm.models.encoders import PreRunEncoder
from obrdm.models.heads import TrajectoryModel, TypeModel, ValueModel

from obrdm.config import NUM_TYPES, RUNS as _RUNS

RUNS = str(_RUNS)


def _encoder(hidden=64, stride=2):
    # normalisation buffers are overwritten by load_state_dict
    return PreRunEncoder(np.zeros(8), np.ones(8), np.ones(4), hidden, "runner", max_enc_len=20 // stride)


def load_traj(name, device="cpu"):
    """TrajectoryModel built from the saved args of runs/<name>/summary.json, with its best.pth loaded."""
    d = os.path.join(RUNS, name)
    a = json.load(open(os.path.join(d, "summary.json")))["args"]
    enc = PreRunEncoder(np.zeros(8), np.ones(8), np.ones(4), a["hidden"], a["readout"], max_enc_len=20 // a["stride"])
    m = TrajectoryModel(enc, K=a["K"], use_type=bool(a["use_type"]), cv_residual=not a["no_cv"],
                        per_type_head=a.get("per_type_head", False), film_init=a.get("film_init", 0.0),
                        cv_gate=a.get("cv_gate", False), cv_scale=a.get("cv_scale", 1.0),
                        type_drop=a.get("type_drop", 0.0), type_token=a.get("type_token", False))
    m.load_state_dict(torch.load(os.path.join(d, "best.pth"), weights_only=True, map_location=device))
    return m.to(device).eval()


def xthreat_scale(train_records):
    """Std of the xthreat training target that ValueModel's danger head is expressed in (see train_value.py)."""
    return float(np.nanstd([r["xt"] for r in train_records]))


class RunScorer:
    def __init__(self, xt_scale, device="cpu", traj="f2_early", typ="b1_runner", value="c2_xthreat", top_k=3,
                 min_prob=0.15):
        self.device, self.xt_scale, self.top_k, self.min_prob = device, xt_scale, top_k, min_prob
        def load(m, name):
            m.load_state_dict(torch.load(os.path.join(RUNS, name, "best.pth"), weights_only=True, map_location="cpu"))
            return m.to(device).eval()

        self.traj = load_traj(traj, device)
        self.type = load(TypeModel(_encoder()), typ)
        self.value = load(ValueModel(_encoder()), value)

    @torch.no_grad()
    def score(self, batch):
        enc, lens = batch["enc"].to(self.device), batch["enc_lengths"]
        p_type = self.type(enc, lens).softmax(-1)
        ret, xt = self.value(enc, lens)
        ret, xt = ret.sigmoid(), (xt * self.xt_scale).clamp(min=0)
        B = len(lens)
        paths, dur = [], []
        for t in range(NUM_TYPES):
            out = self.traj(enc, lens, torch.full((B,), t, device=self.device))
            paths.append(out["paths"][:, 0])
            dur.append(out["log_dur"].exp())
        value = ret * xt
        typical = (p_type * value).sum(-1)                      # what the typical choice is worth here
        # Ranking by value alone always picks the most advanced runs, whether or not they are realistic.
        # plausible = the types Model B finds likely here: p_type >= min_prob (the most likely type always counts),
        # or the top_k types when min_prob is None.
        if self.min_prob is not None:
            plausible = p_type >= self.min_prob
            plausible.scatter_(1, p_type.argmax(-1, keepdim=True), True)
        else:
            plausible = torch.zeros_like(p_type, dtype=torch.bool)
            plausible.scatter_(1, p_type.topk(self.top_k, dim=-1).indices, True)
        return dict(p_type=p_type.cpu(), retention=ret.cpu(), xthreat=xt.cpu(), value=value.cpu(),
                    plausible=plausible.cpu(), plausible_value=value.masked_fill(~plausible, -1.0).cpu(),
                    typical_value=typical.cpu(), paths=torch.stack(paths, 1).cpu(),
                    duration=torch.stack(dur, 1).cpu())
