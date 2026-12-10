"""Shared pre-run encoder: per-frame GNN -> (runner / pooled) readout -> temporal Transformer."""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GlobalAttention, TransformerConv

FPS = 10
NODE_STD_COLS = 8      # x,y,dx,dy,s,d,acceleration,acc_direction; cols 8/9 are is_runner / is_ball


class PreRunEncoder(nn.Module):
    """
    Input is a StackedGraphs of the frames before frame_start (runner kinematics NOT masked).
    readout="pool"    E1: attention pooling over all nodes (what Seq2SeqRunnerGNN does)
    readout="runner"  E2: runner-node embedding concatenated with the pooled context
    Node features get fixed standardisation plus runner- and ball-relative offsets.

    forward returns memory [B, T, D], key_pad [B, T], summary [B, D] (memory at the last frame),
    runner_vel [B, 2] (m/s) and runner_pos [B, 2] (m) at the last pre-run frame.
    """

    def __init__(self, node_mean, node_std, edge_scale, hidden=64, readout="runner", enc_layers=2,
                 nhead=4, max_enc_len=20, dropout=0.1):
        super().__init__()
        assert readout in ("pool", "runner")
        self.readout, self.hidden_dim = readout, hidden
        self.register_buffer("node_mean", torch.as_tensor(node_mean, dtype=torch.float))
        self.register_buffer("node_std", torch.as_tensor(node_std, dtype=torch.float).clamp(min=1e-6))
        self.register_buffer("edge_scale", torch.as_tensor(edge_scale, dtype=torch.float).clamp(min=1e-6))
        in_dim = 10 + 4
        self.gnn1 = TransformerConv(in_dim, hidden, heads=4, concat=False, edge_dim=4, dropout=dropout)
        self.gnn2 = TransformerConv(hidden, hidden, heads=4, concat=False, edge_dim=4, dropout=dropout)
        self.pool = GlobalAttention(nn.Sequential(nn.Linear(hidden, hidden // 2), nn.ReLU(),
                                                  nn.Linear(hidden // 2, 1)))
        self.merge = nn.Linear(2 * hidden, hidden) if readout == "runner" else nn.Identity()
        self.enc_pe = nn.Parameter(torch.randn(1, max_enc_len, hidden) * 0.01)
        layer = nn.TransformerEncoderLayer(hidden, nhead, 4 * hidden, dropout, batch_first=True)
        self.temporal = nn.TransformerEncoder(layer, enc_layers)

    def forward(self, enc, enc_lengths):
        x, batch = enc.x, enc.batch
        n_frames = sum(enc_lengths)
        is_run, is_ball = x[:, 8] > 0.5, x[:, 9] > 0.5
        run_pos = x.new_zeros(n_frames, 2)
        run_vel = x.new_zeros(n_frames, 2)
        ball_pos = x.new_zeros(n_frames, 2)
        run_pos[batch[is_run]] = x[is_run, :2]
        run_vel[batch[is_run]] = x[is_run, 2:4] * FPS      # dx, dy are per-frame displacements
        ball_pos[batch[is_ball]] = x[is_ball, :2]
        rel = torch.cat([x[:, :2] - run_pos[batch], x[:, :2] - ball_pos[batch]], dim=-1) / 30.0

        xn = x.clone()
        xn[:, :NODE_STD_COLS] = (x[:, :NODE_STD_COLS] - self.node_mean) / self.node_std
        h = torch.cat([xn, rel], dim=-1)
        ea = enc.edge_attr / self.edge_scale
        h = F.relu(self.gnn1(h, enc.edge_index, ea))
        h = F.relu(self.gnn2(h, enc.edge_index, ea))

        frame = self.pool(h, batch)
        if self.readout == "runner":
            run_h = h.new_zeros(n_frames, self.hidden_dim)
            run_h[batch[is_run]] = h[is_run]
            frame = F.relu(self.merge(torch.cat([run_h, frame], dim=-1)))

        B, T = len(enc_lengths), max(enc_lengths)
        lens = torch.as_tensor(enc_lengths, device=x.device)
        valid = torch.arange(T, device=x.device)[None, :] < lens[:, None]
        memory = frame.new_zeros(B, T, self.hidden_dim)
        memory[valid] = frame                                # frames are ordered run by run
        memory = self.temporal(memory + self.enc_pe[:, :T], src_key_padding_mask=~valid)
        last = torch.cumsum(lens, 0) - 1                     # index of each run's last frame
        idx = torch.arange(B, device=x.device)
        return memory, ~valid, memory[idx, lens - 1], run_vel[last], run_pos[last]
