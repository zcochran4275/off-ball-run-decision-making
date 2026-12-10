import torch
import torch.nn as nn
import torch.nn.functional as F


def path_loss(paths, target, dec_len, lam_vel=1.0, lam_speed=0.5, v_max=9.5, lam_end=0.0,
              early_w=1.0, early_n=15, lam_v0=0.0, huber=False):
    """paths [B, K, H, 2], target [B, H, 2], dec_len [B] -> per-hypothesis loss [B, K].
    Masked position + velocity MSE and a speed-limit penalty (same terms as seq2seq_loss_batched),
    plus optional terms: end point (lam_end * squared error at each run's last frame / 2), a weight early_w
    on the position error of the first early_n frames, a start term (lam_v0 * first position and first
    velocity error) and Huber instead of squared position error."""
    B, K, T, _ = paths.shape
    m = (torch.arange(T, device=paths.device)[None] < dec_len[:, None]).float()[:, None]      # [B,1,T]
    tg = target[:, None]
    e2 = ((paths - tg) ** 2).sum(-1)
    if huber:       # quadratic below 1 m, linear above
        d = (e2 + 1e-8).sqrt()
        e2 = 2 * torch.where(d < 1.0, 0.5 * d ** 2, d - 0.5)
    w = torch.ones(T, device=paths.device)
    w[:early_n] = early_w
    mw = m * w
    pos = (e2 * mw).sum(-1) / (2 * mw.sum(-1)).clamp(min=1)
    pv, tv = paths[:, :, 1:] - paths[:, :, :-1], tg[:, :, 1:] - tg[:, :, :-1]
    mv = m[:, :, 1:] * m[:, :, :-1]
    vel = (((pv - tv) ** 2).sum(-1) * mv).sum(-1) / (2 * mv.sum(-1)).clamp(min=1)
    speed = torch.relu(pv.norm(dim=-1) / 0.1 - v_max) ** 2
    spd = (speed * mv).sum(-1) / mv.sum(-1).clamp(min=1)
    loss = pos + lam_vel * vel + lam_speed * spd
    if lam_v0 > 0:
        ok = (dec_len >= 2).float()[:, None]
        p0, v0 = paths[:, :, 0] - tg[:, :, 0], (paths[:, :, 1] - paths[:, :, 0]) - (tg[:, :, 1] - tg[:, :, 0])
        loss = loss + lam_v0 * ok * ((p0 ** 2).sum(-1) + ((v0 / 0.1) ** 2).sum(-1)) / 2
    if lam_end > 0:
        last = (dec_len - 1).clamp(min=0)[:, None, None, None].expand(-1, K, 1, 2)
        end = (paths.gather(2, last) - tg.gather(2, last[:, :1])).squeeze(2)                # [B, K, 2]
        loss = loss + lam_end * (end ** 2).sum(-1) / 2
    return loss


def path_feats(paths, dec_len, side):
    """paths [B, H, 2] offsets, dec_len [B], side [B] (+1/-1 so that side*y points to the centre line) -> [B, 7]
    features of each path cut at dec_len: end point, path length and heading (cos, sin). The cut length is not a
    feature, so the classifier has to read the shape of the path."""
    B, T, _ = paths.shape
    P = paths * torch.stack([torch.ones_like(side), side], -1)[:, None]
    P = torch.cat([torch.zeros(B, 1, 2, device=P.device), P], 1)
    n = dec_len.clamp(min=1, max=T)
    m = (torch.arange(T, device=P.device)[None] < n[:, None]).float()
    plen = ((((P[:, 1:] - P[:, :-1]) ** 2).sum(-1) + 1e-8).sqrt() * m).sum(1)
    end = P[torch.arange(B, device=P.device), n]
    disp = ((end ** 2).sum(-1) + 1e-6).sqrt()
    return torch.stack([end[:, 0] / 10, end[:, 1] / 10, end[:, 1].abs() / 10, disp / 10, plen / 10,
                        end[:, 0] / disp, end[:, 1] / disp], -1)


def fit_path_classifier(target, dec_len, side, type_id, steps=600, seed=0):
    """MLP that recovers the run type from path_feats of REAL paths; returned frozen for use as a loss.
    Fitted on 80% of the runs; the accuracy returned is on the other 20%."""
    g = torch.Generator().manual_seed(seed)
    clf = nn.Sequential(nn.Linear(7, 32), nn.ReLU(), nn.Linear(32, 32), nn.ReLU(), nn.Linear(32, 10))
    x = path_feats(target, dec_len, side).detach()
    perm = torch.randperm(len(x), generator=g)
    fit, hold = perm[:int(0.8 * len(x))], perm[int(0.8 * len(x)):]
    opt = torch.optim.Adam(clf.parameters(), lr=3e-3, weight_decay=1e-3)
    for _ in range(steps):
        i = fit[torch.randint(0, len(fit), (256,), generator=g)]
        loss = F.cross_entropy(clf(x[i]), type_id[i])
        opt.zero_grad()
        loss.backward()
        opt.step()
    acc = (clf(x[hold]).argmax(1) == type_id[hold]).float().mean().item()
    for q in clf.parameters():
        q.requires_grad_(False)
    return clf.eval(), acc


def traj_loss(out, batch, lam_dur=0.1, lam_mode=0.1, eps=0.05, dur_asym=1.0, clf=None, lam_con=0.0, **path_kw):
    """Relaxed winner-takes-all over hypotheses + mode CE (K>1) + log-duration Smooth-L1
    (dur_asym > 1 weights under-prediction of the duration more). path_kw goes to path_loss.
    lam_con > 0: a frozen classifier fitted on real paths (clf) must recover the run type from the predicted
    path (first hypothesis), which pushes paths for different types apart."""
    per = path_loss(out["paths"], batch["target"], batch["dec_len"], **path_kw)         # [B, K]
    best = per.argmin(1)
    wta = (1 - eps) * per.min(1).values + eps * per.mean(1)
    loss = wta.mean()
    if per.size(1) > 1:
        loss = loss + lam_mode * F.cross_entropy(out["mode_logits"], best)
    if clf is not None and lam_con > 0:
        logits = clf(path_feats(out["paths"][:, 0], batch["dec_len"], out["side"]))
        loss = loss + lam_con * F.cross_entropy(logits, batch["type_id"])
    tgt_dur = batch["duration"].clamp(min=1).log()
    d = F.smooth_l1_loss(out["log_dur"], tgt_dur, reduction="none")
    dur = (torch.where(out["log_dur"] < tgt_dur, dur_asym, 1.0) * d).mean()
    return loss + lam_dur * dur, dict(path=wta.mean().item(), dur=dur.item())


@torch.no_grad()
def traj_metrics(out, batch):
    """ADE / FDE (m) over each run's true length; min over K and with the top-mode hypothesis."""
    paths, tg, L = out["paths"], batch["target"][:, None], batch["dec_len"]
    T = paths.size(2)
    err = (paths - tg).norm(dim=-1)                                                 # [B, K, T]
    m = (torch.arange(T, device=paths.device)[None] < L[:, None]).float()[:, None]
    ade = (err * m).sum(-1) / m.sum(-1)
    fde = err.gather(2, (L - 1).clamp(min=0)[:, None, None].expand(-1, err.size(1), 1)).squeeze(-1)
    top = out["mode_logits"].argmax(1)
    ar = torch.arange(len(L), device=paths.device)
    return dict(ade_min=ade.min(1).values, fde_min=fde.min(1).values, ade_top=ade[ar, top],
                fde_top=fde[ar, top], dur_ae=(out["log_dur"].exp() - batch["duration"]).abs())
