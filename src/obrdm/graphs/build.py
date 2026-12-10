"""Per-frame graphs, pre-run datasets and stacked encoder tensors (ported from prerun-models
src2/model_building.py: only the parts the pre-run models A/B/C and the stage 1b head use)."""
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from torch_geometric.data import Batch, Data


def build_graph_from_frame(frame_df, runner_player_id, player_to_team, mask_runner=True):
    """
    Constructs a graph representation of player and ball states for a single frame in a soccer match.

    Args:
        frame_df (pd.DataFrame): DataFrame containing tracking data for all players and the ball at one specific frame.
                                 Must include columns: ["player", "x", "y", "dx", "dy", "s", "d", "acceleration", "acc_direction",
                                 "ball_x", "ball_y", "ball_dx", "ball_dy", "ball_speed", "ball_speed_direction",
                                 "ball_acceleration", "ball_acc_direction"].
        runner_player_id (int): The player ID of the runner (target player) in this frame.
        player_to_team (pd.DataFrame): DataFrame mapping player IDs to their team IDs.

    Returns:
        torch_geometric.data.Data: A graph data object with the following fields:
            - x (Tensor): Node features matrix of shape [num_nodes, feature_dim]. Features include player and ball spatial,
                          velocity, acceleration, runner and ball flags.
            - edge_index (LongTensor): Edge connectivity matrix of shape [2, num_edges], fully connected excluding self-loops.
            - edge_attr (Tensor): Edge attributes matrix of shape [num_edges, 4], containing relative distance, same-team flag,
                                  ball edge flag, and relative speed along edge direction.
            - runner_idx (LongTensor): Index of the runner player node within the node list.
            - team_ids (Tensor): Team IDs for each node, with -1 for the ball node.
            - is_ball (Tensor): Boolean mask indicating which node corresponds to the ball.

    Description:
        - Creates player nodes with positional, velocity, and acceleration features.
        - Adds the ball as an additional node with its own features.
        - Marks the runner player node with a dedicated flag.
        - Constructs edges connecting all nodes except self-connections.
        - Computes edge attributes capturing spatial and team relationship dynamics.

    This graph structure serves as input to graph neural networks for spatial-temporal modeling of player and ball interactions.
    """
    frame_df = frame_df.copy()
    frame_df = frame_df.sort_values("player").reset_index(drop=True)
    
    ## Need to zero out the runner position values for graph so the model doesn't know the actual run path
    runner_row_idx = frame_df.index[
        frame_df["player"] == runner_player_id
    ][0]
    runner_zero_cols = [
        "x", "y",
        "dx", "dy",
        "s",
        "d",
        "acceleration",
        "acc_direction"
    ]
    runner_position = torch.tensor(frame_df.loc[runner_row_idx,["x","y"]],dtype=torch.float)
    if mask_runner:
        frame_df.loc[runner_row_idx, runner_zero_cols] = 0.0

    player_ids = frame_df["player"].values
    Np = len(player_ids)

    #player nodes

    player_feats = torch.tensor(
        frame_df[[
            "x", "y",
            "dx", "dy",
            "s",
            "d",
            "acceleration",
            "acc_direction"
        ]].values,
        dtype=torch.float
    )

    team_ids = torch.tensor(
        player_to_team.loc[player_ids, "team_id"].values,
        dtype=torch.long
    )

    # runner flag for players
    is_runner_player = torch.tensor(
        (player_ids == runner_player_id).astype(float),
        dtype=torch.float
    ).unsqueeze(1)

    is_runner = torch.cat(
        [is_runner_player, torch.zeros(1, 1)],
        dim=0
    )

    is_ball = torch.zeros(Np + 1, dtype=torch.bool)

    #ball node

    ball_feats = torch.tensor(
        [[
            frame_df["ball_x"].iloc[0],
            frame_df["ball_y"].iloc[0],
            frame_df["ball_dx"].iloc[0],
            frame_df["ball_dy"].iloc[0],
            frame_df["ball_speed"].iloc[0],
            frame_df["ball_speed_direction"].iloc[0],
            frame_df["ball_acceleration"].iloc[0],
            frame_df["ball_acc_direction"].iloc[0],
        ]],
        dtype=torch.float
    )

    #node features

    x = torch.cat([
        player_feats,
        ball_feats
    ], dim=0)

    is_ball[-1] = True
    is_ball_feat = is_ball.float().unsqueeze(1)

    team_ids = torch.cat([
        team_ids,
        torch.tensor([-1])
    ])

    x = torch.cat([
        x,
        is_runner,
        is_ball_feat
    ], dim=1)

    pos = x[:, :2]
    vel = x[:, 2:4]
    N = pos.size(0)

    # Edges an edge attributes
    device = pos.device
    row, col = torch.meshgrid(
        torch.arange(N, device=device),
        torch.arange(N, device=device),
        indexing="ij"
    )

    mask = row != col
    row = row[mask]
    col = col[mask]

    edge_index = torch.stack([row, col], dim=0)

    rel_pos = pos[col] - pos[row]              
    dist = torch.norm(rel_pos, dim=1)           

    direction = rel_pos / (dist.unsqueeze(1) + 1e-6)

    rel_vel = vel[col] - vel[row]  
    rel_speed = torch.sum(rel_vel * direction, dim=1)

    same_team = (
        (team_ids[row] == team_ids[col]) &
        (team_ids[row] != -1)
    ).float()

    ball_edge = (is_ball[row] | is_ball[col]).float()

    edge_attr = torch.stack(
        [dist, same_team, ball_edge, rel_speed],
        dim=1
    )

    runner_idx = int(
        torch.where(
            torch.tensor(player_ids) == runner_player_id
        )[0].item()
    )

    return Data(
        x=x,
        edge_index=edge_index,
        edge_attr=edge_attr,
        runner_idx=torch.tensor(runner_idx, dtype=torch.long),
        team_ids=team_ids,
        is_ball=is_ball,
        runner_position=runner_position
    )    


class Seq2SeqRunnerDataset(Dataset):
    """
    Per-run sample for the seq2seq runner forecaster.

    Encoder input
        Graphs for frames [frame_start - pre_run_frames, frame_start - 1]
        (clipped to whatever is available in tracking_frame_groups). Runner
        kinematics are NOT masked here — these frames are pre-run game state,
        not future trajectory, so there is no leakage.

    Decoder target
        Runner (x, y) positions for [frame_start, frame_end], expressed as
        offsets from the runner's position at frame_start.

    Returns
        (enc_graphs, target_path, shot_label, goal_label, run_type_id, start_pos)
    """

    def __init__(self, tracking_df, run_features, player_to_team, run_type_to_int,
                 pre_run_frames=20):
        self.df = tracking_df
        self.run_features = run_features
        self.player_to_team = player_to_team
        self.run_type_to_int = run_type_to_int
        self.pre_run_frames = pre_run_frames

    def __len__(self):
        return len(self.run_features)

    def __getitem__(self, idx):
        run = self.run_features.iloc[idx]

        match_id = run["match_id"]
        run_id = run["event_id"]
        runner_id = run["player_id"]

        frame_start = int(run["frame_start_run"])
        frame_end = int(run["frame_end_run"])

        run_tracking = self.df[(match_id, run_id)].sort_values("frame_id")

        start_row = run_tracking[
            (run_tracking["frame_id"] == frame_start) &
            (run_tracking["player"] == runner_id)
        ].iloc[0]
        x0, y0 = start_row["x"], start_row["y"]
        start_pos = [x0 / 52.5, y0 / 34]

        available_min = int(run_tracking["frame_id"].min())
        enc_lo = max(frame_start - self.pre_run_frames, available_min)
        enc_hi = frame_start - 1

        enc_graphs = []
        for t in range(enc_lo, enc_hi + 1):
            frame_df = run_tracking[run_tracking["frame_id"] == t]
            if frame_df.empty:
                continue
            g = build_graph_from_frame(
                frame_df=frame_df,
                runner_player_id=runner_id,
                player_to_team=self.player_to_team,
                mask_runner=False,
            )
            enc_graphs.append(g)

        runner_positions = []
        for t in range(frame_start, frame_end + 1):
            row = run_tracking[
                (run_tracking["frame_id"] == t) &
                (run_tracking["player"] == runner_id)
            ]
            if row.empty:
                continue
            row = row.iloc[0]
            runner_positions.append([row["x"] - x0, row["y"] - y0])
        target_path = torch.tensor(runner_positions, dtype=torch.float)

        shot_label = int(run["possession_lead_to_shot"])
        goal_label = int(run["possession_lead_to_goal"])
        run_type_id = int(self.run_type_to_int[run["event_subtype"]])

        return enc_graphs, target_path, shot_label, goal_label, run_type_id, start_pos


def seq2seq_collate_fn(batch, max_enc_len=20, max_dec_len=100):
    """
    Collate for Seq2SeqRunnerDataset.

    Returns
        enc_batch        Batched encoder graphs (PyG Batch).
        enc_lengths      list[int], frames per run in encoder (<= max_enc_len).
        padded_targets   [B, max_dec_len, 2] zero-padded decoder targets.
        dec_lengths      list[int], real run lengths capped at max_dec_len.
        shot_labels      [B] int.
        goal_labels      [B] int.
        run_type_labels  [B] long.
        start_pos        [B, 2] float (normalized field coords).
    """
    enc_graphs_list, targets_list, shot_list, goal_list, run_type_list, start_pos_list = zip(*batch)

    enc_graphs_list = [g[-max_enc_len:] for g in enc_graphs_list]
    enc_lengths = [len(g) for g in enc_graphs_list]
    enc_batch = Batch.from_data_list([g for graphs in enc_graphs_list for g in graphs])

    dec_lengths = [min(len(t), max_dec_len) for t in targets_list]
    padded_targets = torch.zeros(len(targets_list), max_dec_len, 2)
    for i, t in enumerate(targets_list):
        L = min(len(t), max_dec_len)
        padded_targets[i, :L] = t[:L]

    shot_labels = torch.tensor(shot_list, dtype=torch.int)
    goal_labels = torch.tensor(goal_list, dtype=torch.int)
    run_type_labels = torch.tensor(run_type_list, dtype=torch.long)
    start_pos = torch.tensor(start_pos_list, dtype=torch.float)

    return (enc_batch, enc_lengths, padded_targets, dec_lengths,
            shot_labels, goal_labels, run_type_labels, start_pos)


def verify_seq2seq_dataset(dataset, n_samples=3, expected_pre_run=20):
    """
    Sanity check that pre-run encoder graphs and decoder targets are well-formed.
    Prints per-sample shapes; raises on the first malformed sample.
    """
    for i in range(min(n_samples, len(dataset))):
        enc_graphs, target_path, shot, goal, run_type_id, start_pos = dataset[i]

        assert len(enc_graphs) > 0, f"sample {i}: no pre-run graphs"
        assert len(enc_graphs) <= expected_pre_run, (
            f"sample {i}: got {len(enc_graphs)} pre-run frames > {expected_pre_run}"
        )
        assert target_path.ndim == 2 and target_path.size(1) == 2, (
            f"sample {i}: target_path shape {tuple(target_path.shape)}"
        )

        g = enc_graphs[0]
        N = g.x.size(0)
        assert g.edge_index.size(0) == 2, f"sample {i}: edge_index bad"
        assert g.edge_index.size(1) == N * (N - 1), (
            f"sample {i}: expected {N*(N-1)} edges, got {g.edge_index.size(1)}"
        )
        assert g.edge_attr.size(0) == g.edge_index.size(1), (
            f"sample {i}: edge_attr count mismatch"
        )

        print(
            f"sample {i:>3}: enc={len(enc_graphs):>2} frames, "
            f"target={tuple(target_path.shape)}, nodes/graph={N}, "
            f"shot={shot}, goal={goal}, run_type={run_type_id}, "
            f"start_pos={[round(p, 3) for p in start_pos]}"
        )


def validate_seq2seq_run(run_row, tracking_frame_groups, pre_run_frames=20):
    """
    Keep runs where:
      - tracking exists for every in-run frame and the runner is in each,
      - at least one pre-run frame is available.
    """
    runner_id = run_row["player_id"]
    match_id = run_row["match_id"]
    run_id = run_row["event_id"]

    frame_start = int(run_row["frame_start_run"])
    frame_end = int(run_row["frame_end_run"])

    key = (match_id, run_id)
    if key not in tracking_frame_groups:
        return False
    tracking = tracking_frame_groups[key]

    available_min = int(tracking["frame_id"].min())
    if available_min >= frame_start:
        return False  # no pre-run context at all

    expected = set(range(frame_start, frame_end + 1))
    actual = set(tracking["frame_id"].unique().tolist())
    if not expected.issubset(actual):
        return False

    runner_per_frame = (
        tracking[tracking["frame_id"].isin(expected)]
        .groupby("frame_id")["player"]
        .apply(lambda players: runner_id in players.values)
    )
    return bool(runner_per_frame.all())



class StackedGraphs:
    """Minimal stand-in for a PyG Batch: the four tensors Seq2SeqRunnerGNN._encode reads."""

    def __init__(self, x, edge_index, edge_attr, batch):
        self.x, self.edge_index, self.edge_attr, self.batch = x, edge_index, edge_attr, batch

    def to(self, device):
        return StackedGraphs(*(t.to(device) for t in
                               (self.x, self.edge_index, self.edge_attr, self.batch)))


_EDGE_TEMPLATES = {}


def _edge_template(n):
    """Local [2, n(n-1)] edge_index of a fully connected graph, same order as build_graph_from_frame."""
    if n not in _EDGE_TEMPLATES:
        row, col = torch.meshgrid(torch.arange(n), torch.arange(n), indexing="ij")
        keep = row != col
        _EDGE_TEMPLATES[n] = torch.stack([row[keep], col[keep]])
    return _EDGE_TEMPLATES[n]


def _prune_edges(x, edge_attr, knn, hub_k):
    """
    Sparsify a fully connected frame graph. Keeps
      - for every node, the `knn` nearest nodes as incoming edges, and
      - both directions between the runner / the ball (the "hubs") and their
        `hub_k` nearest nodes.
    x columns 8 / 9 are the is_runner / is_ball flags (ball is the last node).
    """
    n = x.size(0)
    row, col = _edge_template(n)
    dist = torch.full((n, n), float("inf"))
    dist[row, col] = edge_attr[:, 0]
    attr = torch.zeros(n, n, edge_attr.size(1))
    attr[row, col] = edge_attr

    keep = torch.zeros(n, n, dtype=torch.bool)
    k = min(knn, n - 1)
    src = dist.topk(k, dim=0, largest=False).indices                 # [k, n] sources per target
    keep[src, torch.arange(n)[None, :].expand(k, n)] = True
    for hub in (int(x[:, 8].argmax()), n - 1):
        near = dist[hub].topk(min(hub_k, n - 1), largest=False).indices
        keep[hub, near] = True
        keep[near, hub] = True
    r, c = keep.nonzero(as_tuple=True)
    return torch.stack([r, c]), attr[r, c]


def stack_enc_graphs(enc_graphs, max_enc_len=20, stride=1, knn=None, hub_k=8):
    """
    Collapse a run's per-frame PyG Data into tensors: x [sumN, F], edge_attr [sumE, 4],
    edge_index [2, sumE] (int16, local to this run's concatenated nodes) and
    n_nodes [frames].

    stride  keep every `stride`-th frame, counting back from the last pre-run frame
            (stride=2 -> the 10 most recent even-spaced frames of the 20).
    knn     None keeps the fully connected graph; otherwise prune with _prune_edges.
    """
    enc_graphs = enc_graphs[-max_enc_len:]
    if stride > 1:
        enc_graphs = enc_graphs[::-1][::stride][::-1]
    xs, eas, eis, n_nodes, off = [], [], [], [], 0
    for g in enc_graphs:
        if knn is None:
            ei, ea = _edge_template(g.x.size(0)), g.edge_attr
        else:
            ei, ea = _prune_edges(g.x, g.edge_attr, knn, hub_k)
        xs.append(g.x)
        eas.append(ea)
        eis.append(ei + off)
        n_nodes.append(g.x.size(0))
        off += g.x.size(0)
    return dict(x=torch.cat(xs), edge_attr=torch.cat(eas),
                edge_index=torch.cat(eis, dim=1).to(torch.int16),
                n_nodes=torch.tensor(n_nodes))


def stacked_collate_fn(batch, max_dec_len=100):
    """
    Drop-in for seq2seq_collate_fn when samples are (stack_enc_graphs dict, target,
    shot, goal, run_type_id, start_pos). Same 8-tuple output, but the encoder graphs
    are concatenated tensors instead of a PyG Batch built from hundreds of Data objects.
    """
    stk_list, targets_list, shot_list, goal_list, run_type_list, start_pos_list = zip(*batch)

    xs, eas, eis, bvec, enc_lengths = [], [], [], [], []
    node_off, frame_off = 0, 0
    for s in stk_list:
        n_frames = len(s["n_nodes"])
        enc_lengths.append(n_frames)
        eis.append(s["edge_index"].long() + node_off)
        bvec.append(torch.repeat_interleave(
            torch.arange(frame_off, frame_off + n_frames), s["n_nodes"]))
        node_off += int(s["n_nodes"].sum())
        frame_off += n_frames
        xs.append(s["x"])
        eas.append(s["edge_attr"])
    enc_batch = StackedGraphs(torch.cat(xs), torch.cat(eis, dim=1),
                              torch.cat(eas), torch.cat(bvec))

    dec_lengths = [min(len(t), max_dec_len) for t in targets_list]
    padded_targets = torch.zeros(len(targets_list), max_dec_len, 2)
    for i, t in enumerate(targets_list):
        padded_targets[i, :dec_lengths[i]] = t[:dec_lengths[i]]

    return (enc_batch, enc_lengths, padded_targets, dec_lengths,
            torch.tensor(shot_list, dtype=torch.int), torch.tensor(goal_list, dtype=torch.int),
            torch.tensor(run_type_list, dtype=torch.long),
            torch.tensor(start_pos_list, dtype=torch.float))


# =============================================================================
# Compact storage: edge attributes are a function of node features + team ids,
# so only (x, team_ids) need to be stored per frame.
# =============================================================================

def edges_from_nodes(x, team_ids):
    """
    Recompute build_graph_from_frame's edge_attr [dist, same_team, ball_edge, rel_speed]
    for the fully connected graph (edge order = _edge_template). x columns: 0:2 pos,
    2:4 vel, 9 is_ball; team_ids is -1 for the ball node.
    """
    row, col = _edge_template(x.size(0))
    pos, vel = x[:, :2], x[:, 2:4]
    rel_pos = pos[col] - pos[row]
    dist = torch.norm(rel_pos, dim=1)
    direction = rel_pos / (dist.unsqueeze(1) + 1e-6)
    rel_speed = torch.sum((vel[col] - vel[row]) * direction, dim=1)
    same_team = ((team_ids[row] == team_ids[col]) & (team_ids[row] != -1)).float()
    is_ball = x[:, 9] > 0.5
    ball_edge = (is_ball[row] | is_ball[col]).float()
    return torch.stack([dist, same_team, ball_edge, rel_speed], dim=1)


def compact_encoder(enc_graphs):
    """List of per-frame Data -> dict(x, team_ids, n_nodes) with no edge tensors."""
    return dict(x=torch.cat([g.x for g in enc_graphs]),
                team_ids=torch.cat([g.team_ids for g in enc_graphs]).to(torch.int32),
                n_nodes=torch.tensor([g.x.size(0) for g in enc_graphs]))


def compact_to_graphs(c):
    """Inverse of compact_encoder: per-frame objects with .x and .edge_attr (what
    stack_enc_graphs reads)."""
    from types import SimpleNamespace
    out, off = [], 0
    for n in c["n_nodes"].tolist():
        x = c["x"][off:off + n]
        team = c["team_ids"][off:off + n].long()
        out.append(SimpleNamespace(x=x, edge_attr=edges_from_nodes(x, team)))
        off += n
    return out
