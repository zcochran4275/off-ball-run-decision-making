"""Task models on top of PreRunEncoder."""
import torch
import torch.nn as nn

from obrdm.data.runs import H


class TrajectoryModel(nn.Module):
    """
    Model A: non-autoregressive path forecaster. Neither the run length nor the run start is an
    input: queries are positional, the start is the runner's last pre-run position. Predicts
    K hypotheses [B, K, H, 2] (offsets from the start), mode logits and log duration (frames).
    use_type=True conditions the decoder (FiLM) and heads on the run type.
    cv_residual=True adds the constant-velocity extrapolation of the last pre-run velocity.
    """

    def __init__(self, encoder, num_types=10, horizon=H, K=1, use_type=True, film=True,
                 cv_residual=True, dec_layers=2, nhead=4, dropout=0.1, out_scale=10.0,
                 per_type_head=False, film_init=0.0, cv_gate=False, cv_scale=1.0,
                 type_drop=0.0, type_token=False):
        super().__init__()
        D = encoder.hidden_dim
        self.encoder, self.horizon, self.K = encoder, horizon, K
        self.use_type, self.cv_residual, self.out_scale = use_type, cv_residual, out_scale
        self.per_type_head, self.num_types = per_type_head and use_type, num_types
        self.cv_scale = cv_scale      # fixed fraction of the pre-run velocity used in the constant-velocity residual
        # per-type scale (0..2, starts at 1) on the constant-velocity residual
        self.cv_gate = nn.Parameter(torch.zeros(num_types)) if cv_gate and cv_residual and use_type else None
        # type_drop > 0 adds a learned "no type" slot (index num_types) that replaces the type with that
        # probability in training; type_token also gives the decoder the type embedding as an extra memory token
        self.type_drop = type_drop if use_type else 0.0
        self.n_emb = num_types + (1 if self.type_drop > 0 else 0)
        self.type_token = type_token and use_type
        self.type_embed = nn.Embedding(self.n_emb, D)
        self.start_mlp = nn.Sequential(nn.Linear(2, D), nn.ReLU(), nn.Linear(D, D))
        self.dec_pe = nn.Parameter(torch.randn(1, horizon, D) * 0.01)
        self.hyp_embed = nn.Parameter(torch.randn(K, D) * 0.1)
        layer = nn.TransformerDecoderLayer(D, nhead, 4 * D, dropout, batch_first=True)
        self.decoder = nn.TransformerDecoder(layer, dec_layers)
        self.pos_head = nn.Linear(D, 2 * self.n_emb if self.per_type_head else 2)
        if cv_residual:     # start exactly at the constant-velocity path
            nn.init.zeros_(self.pos_head.weight)
            nn.init.zeros_(self.pos_head.bias)
        self.film = None
        if use_type and film:
            self.film = nn.ModuleList([nn.Linear(D, 2 * D) for _ in range(dec_layers)])
            for f in self.film:
                if film_init > 0:
                    nn.init.normal_(f.weight, std=film_init)
                else:
                    nn.init.zeros_(f.weight)
                nn.init.zeros_(f.bias)
        self.dur_head = nn.Sequential(nn.Linear(D, D), nn.ReLU(), nn.Linear(D, 1))
        self.mode_head = nn.Linear(D, K)

    def forward(self, enc, enc_lengths, type_id=None):
        memory, key_pad, summary, vel, pos = self.encoder(enc, enc_lengths)
        B, K, D = memory.size(0), self.K, memory.size(-1)
        pos_n = torch.stack([pos[:, 0] / 52.5, pos[:, 1] / 34.0], -1)
        cond = summary + self.start_mlp(pos_n)
        if self.training and self.type_drop > 0:
            type_id = torch.where(torch.rand(B, device=memory.device) < self.type_drop,
                                  torch.full_like(type_id, self.num_types), type_id)
        temb = self.type_embed(type_id) if self.use_type else None
        if temb is not None:
            cond = cond + temb
            if self.type_token:
                memory = torch.cat([memory, temb[:, None]], 1)
                key_pad = torch.cat([key_pad, torch.zeros(B, 1, dtype=key_pad.dtype, device=key_pad.device)], 1)
        q = self.dec_pe[:, :self.horizon] + cond[:, None, :]                      # [B, H, D]
        q = (q[:, None] + self.hyp_embed[None, :, None, :]).reshape(B * K, self.horizon, D)
        mem = memory.repeat_interleave(K, 0)
        pad = key_pad.repeat_interleave(K, 0)
        x = q
        for l, layer in enumerate(self.decoder.layers):
            x = layer(x, mem, memory_key_padding_mask=pad)
            if self.film is not None:
                g, b = self.film[l](temb.repeat_interleave(K, 0)).chunk(2, -1)
                x = x * (1 + g[:, None]) + b[:, None]
        out = self.pos_head(x)
        if self.per_type_head:      # pick the head of the requested type
            out = out.reshape(B * K, self.horizon, self.n_emb, 2)
            out = out[torch.arange(B * K, device=out.device), :, type_id.repeat_interleave(K, 0)]
        out = out.reshape(B, K, self.horizon, 2) * self.out_scale
        if self.cv_residual:
            t = torch.arange(self.horizon, device=out.device).float() / 10.0
            vel = vel * self.cv_scale
            if self.cv_gate is not None:
                vel = vel * (2 * torch.sigmoid(self.cv_gate))[type_id][:, None]
            out = out + vel[:, None, None, :] * t[None, None, :, None]
        return dict(paths=out, mode_logits=self.mode_head(cond), log_dur=self.dur_head(cond).squeeze(-1),
                    side=torch.where(pos[:, 1] < 0, 1.0, -1.0))


class TypeModel(nn.Module):
    """Model B: run-type policy. Softmax over run types from the runner-centric summary + start position."""

    def __init__(self, encoder, num_types=10, dropout=0.2):
        super().__init__()
        D = encoder.hidden_dim
        self.encoder = encoder
        self.start_mlp = nn.Sequential(nn.Linear(2, D), nn.ReLU(), nn.Linear(D, D))
        self.head = nn.Sequential(nn.Linear(D, D), nn.ReLU(), nn.Dropout(dropout), nn.Linear(D, num_types))

    def forward(self, enc, enc_lengths, type_id=None):
        _, _, summary, _, pos = self.encoder(enc, enc_lengths)
        pos_n = torch.stack([pos[:, 0] / 52.5, pos[:, 1] / 34.0], -1)
        return self.head(summary + self.start_mlp(pos_n))


class ValueModel(nn.Module):
    """
    Model C2: per-run-type outcome heads. One forward pass gives, for every run type, the retention
    logit [B, T] (expected pass completion to the runner) and the danger value [B, T] (xthreat).
    Training uses only the observed type.
    """

    def __init__(self, encoder, num_types=10, dropout=0.3):
        super().__init__()
        D = encoder.hidden_dim
        self.encoder, self.num_types = encoder, num_types
        self.start_mlp = nn.Sequential(nn.Linear(2, D), nn.ReLU(), nn.Linear(D, D))
        self.trunk = nn.Sequential(nn.Linear(D, D), nn.ReLU(), nn.Dropout(dropout))
        self.ret_head = nn.Linear(D, num_types)
        self.xt_head = nn.Linear(D, num_types)

    def forward(self, enc, enc_lengths, type_id=None):
        _, _, summary, _, pos = self.encoder(enc, enc_lengths)
        pos_n = torch.stack([pos[:, 0] / 52.5, pos[:, 1] / 34.0], -1)
        h = self.trunk(summary + self.start_mlp(pos_n))
        return self.ret_head(h), self.xt_head(h)


class RunStartModel(TypeModel):
    """Stage 1b: P(the runner starts a run in the next 1 s) from the same pre-run window as A/B/C.

    TypeModel's architecture with one logit. When negatives were subsampled at rate r for training,
    log(r) is added to the logit (`prior_shift`) so probabilities refer to the full moment population.
    """

    def __init__(self, encoder, dropout=0.2, prior_shift=0.0):
        super().__init__(encoder, num_types=1, dropout=dropout)
        self.register_buffer("prior_shift", torch.tensor(float(prior_shift)))

    def forward(self, enc, enc_lengths, type_id=None):
        return super().forward(enc, enc_lengths).squeeze(-1)

    def calibrated_logit(self, enc, enc_lengths):
        return self.forward(enc, enc_lengths) + self.prior_shift
