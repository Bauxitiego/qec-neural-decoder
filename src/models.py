"""The four networks, with a similar number of parameters.

Their input is an array of detection events [batch, time, width] and their output is one
logit, which indicates if the logical observable was flipped. All of them apply the mask, so
the padded slots do not affect the result.

The number of parameters of the largest network is limited to about twice the one of the
smallest, in order to compare the architectures and not their size.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class MLP(nn.Module):
    """MLP with all the detection events as one vector.

    It does not use the structure of the code, and it is the reference for the other
    networks.
    """

    def __init__(self, time: int, width: int, hidden: int = 256, layers: int = 3):
        super().__init__()
        self.register_buffer("mask", torch.ones(time, width))
        dims = [time * width] + [hidden] * layers
        blocks: list[nn.Module] = []
        for a, b in zip(dims, dims[1:]):
            blocks += [nn.Linear(a, b), nn.ReLU(), nn.Dropout(0.1)]
        self.body = nn.Sequential(*blocks)
        self.head = nn.Linear(hidden, 1)

    def set_mask(self, mask: torch.Tensor) -> None:
        self.mask.copy_(mask)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x * self.mask
        return self.head(self.body(x.flatten(1))).squeeze(-1)


class ConvGRU(nn.Module):
    """Convolution over the detectors of a round, followed by a GRU over the rounds."""

    def __init__(self, time: int, width: int, channels: int = 16, hidden: int = 96,
                 proj: int = 128):
        super().__init__()
        self.register_buffer("mask", torch.ones(time, width))
        self.conv = nn.Sequential(
            nn.Conv1d(1, channels, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv1d(channels, channels, kernel_size=3, padding=1),
            nn.ReLU(),
        )
        # The features of each round are projected with a linear layer. Pooling over the
        # detectors was tested first, but it does not keep which detector had an event, and
        # the results were worse than the MLP.
        self.project = nn.Linear(channels * width, proj)
        self.gru = nn.GRU(proj, hidden, batch_first=True, bidirectional=True)
        self.head = nn.Sequential(nn.Linear(hidden * 2, 64), nn.ReLU(), nn.Linear(64, 1))

    def set_mask(self, mask: torch.Tensor) -> None:
        self.mask.copy_(mask)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, w = x.shape
        x = x * self.mask
        feat = self.conv(x.reshape(b * t, 1, w))  # [b*t, channels, width]
        projected = self.project(feat.flatten(1))
        out, _ = self.gru(projected.reshape(b, t, -1))
        return self.head(out.mean(dim=1)).squeeze(-1)


class GNN(nn.Module):
    """Message passing on the graph of the detectors.

    Two detectors are connected when one error mechanism flips both. It is the same graph
    that MWPM uses.
    """

    def __init__(self, time: int, width: int, adjacency: torch.Tensor,
                 channels: int = 128, layers: int = 4):
        super().__init__()
        self.time, self.width = time, width
        self.register_buffer("adj", adjacency)
        self.register_buffer("mask", torch.ones(time, width))
        self.embed = nn.Linear(1, channels)
        # Learnable vector for each node. The feature of a node is only 0 or 1, so without
        # this vector the network cannot distinguish the position of the detectors. Without
        # it, the GNN had the same error rate as the trivial decoder.
        self.position = nn.Parameter(torch.zeros(time * width, channels))
        nn.init.normal_(self.position, std=0.02)
        self.self_w = nn.ModuleList(nn.Linear(channels, channels) for _ in range(layers))
        self.neigh_w = nn.ModuleList(nn.Linear(channels, channels) for _ in range(layers))
        self.norms = nn.ModuleList(nn.LayerNorm(channels) for _ in range(layers))
        self.head = nn.Sequential(nn.Linear(channels * 2, 64), nn.ReLU(), nn.Linear(64, 1))

    def set_mask(self, mask: torch.Tensor) -> None:
        self.mask.copy_(mask)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b = x.shape[0]
        live = self.mask.reshape(1, -1, 1)
        h = (self.embed((x * self.mask).reshape(b, -1, 1)) + self.position) * live
        for sw, nw, norm in zip(self.self_w, self.neigh_w, self.norms):
            message = torch.matmul(self.adj, h)
            # Residual connection. Without it, the nodes become very similar after several
            # layers.
            h = h + torch.relu(norm(sw(h) + nw(message))) * live
            h = h * live
        # Mean and maximum of the nodes. There are few detection events in each shot, and
        # the mean alone reduces their effect.
        denom = live.sum().clamp(min=1)
        mean_pool = h.sum(dim=1) / denom
        max_pool = h.masked_fill(live == 0, float("-inf")).amax(dim=1)
        return self.head(torch.cat([mean_pool, max_pool], dim=1)).squeeze(-1)


class SyndromeTransformer(nn.Module):
    """Self-attention between the detectors of a round, and a recurrent state for each
    stabiliser between rounds.

    In the ConvGRU and the GNN, the information of two distant detectors needs several
    layers or rounds to be combined. With attention, all the detectors of a round are
    combined in one step. This is based on AlphaQubit.

    The state is stored by the position of the stabiliser (see
    circuits.padded_coordinate_slots) and not by the index in the array, because the first
    and last rounds have fewer detectors (see
    test_coordinate_index_desyncs_from_naive_local_index in test_pipeline.py). Each
    stabiliser has its own state, without pooling.
    """

    def __init__(self, time: int, width: int, coord_slots: torch.Tensor, n_canonical: int,
                 channels: int = 80, heads: int = 4, ff: int = 160, layers: int = 2):
        super().__init__()
        self.time, self.width, self.channels = time, width, channels
        self.n_canonical = n_canonical
        self.register_buffer("mask", torch.ones(time, width))
        self.register_buffer("coord_slots", coord_slots.long())  # [time, width]
        self.embed = nn.Linear(1, channels)
        # Learnable vector for each position, as in the GNN. Attention does not use the
        # order of the detectors.
        self.position = nn.Parameter(torch.zeros(n_canonical, channels))
        nn.init.normal_(self.position, std=0.02)
        self.rounds = nn.ModuleList(
            nn.TransformerEncoderLayer(
                d_model=channels, nhead=heads, dim_feedforward=ff,
                batch_first=True, dropout=0.1,
            )
            for _ in range(layers)
        )
        self.update = nn.GRUCell(channels, channels)
        self.head = nn.Sequential(nn.Linear(channels * 2, 64), nn.ReLU(), nn.Linear(64, 1))

    def set_mask(self, mask: torch.Tensor) -> None:
        self.mask.copy_(mask)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, w = x.shape
        state = x.new_zeros(b, self.n_canonical, self.channels)
        touched = torch.zeros(self.n_canonical, dtype=torch.bool, device=x.device)

        for step in range(t):
            round_mask = self.mask[step].bool()  # [width]
            if not round_mask.any():
                continue
            slots = self.coord_slots[step]  # [width] position index of each slot

            h = self.embed(x[:, step, :].unsqueeze(-1)) + self.position[slots]
            key_padding_mask = ~round_mask.unsqueeze(0).expand(b, -1)  # True = ignore
            for layer in self.rounds:
                h = layer(h, src_key_padding_mask=key_padding_mask)
            h = h * round_mask.view(1, -1, 1)

            # The output of the round updates the state of its stabilisers. The state of a
            # stabiliser that is not measured in the round does not change.
            real_positions = round_mask.nonzero(as_tuple=True)[0]
            real_slots = slots[real_positions]
            prev = state[:, real_slots, :].reshape(-1, self.channels)
            incoming = h[:, real_positions, :].reshape(-1, self.channels)
            updated = self.update(incoming, prev).reshape(b, len(real_positions), self.channels)
            state = state.clone()
            state[:, real_slots, :] = updated
            touched[real_slots] = True

        denom = touched.float().sum().clamp(min=1)
        mean_pool = state[:, touched, :].sum(dim=1) / denom
        max_pool = state.masked_fill(~touched.view(1, -1, 1), float("-inf")).amax(dim=1)
        return self.head(torch.cat([mean_pool, max_pool], dim=1)).squeeze(-1)


def build(name: str, time: int, width: int, adjacency: torch.Tensor | None = None,
          coord_slots: torch.Tensor | None = None, n_canonical: int | None = None) -> nn.Module:
    if name == "mlp":
        return MLP(time, width)
    if name == "convgru":
        return ConvGRU(time, width)
    if name == "gnn":
        if adjacency is None:
            raise ValueError("gnn needs an adjacency matrix")
        return GNN(time, width, adjacency)
    if name == "transformer":
        if coord_slots is None or n_canonical is None:
            raise ValueError("transformer needs coord_slots and n_canonical")
        return SyndromeTransformer(time, width, coord_slots, n_canonical)
    raise ValueError(f"unknown model {name}")


ARCHITECTURES = ("mlp", "convgru", "gnn", "transformer")


if __name__ == "__main__":
    for time, width in ((4, 8), (6, 24)):
        adj = torch.eye(time * width)
        # This block only compares the number of parameters, so there is no circuit. Each
        # slot is considered a different position, which gives the maximum size of the
        # position table.
        coord_slots = torch.arange(time * width).reshape(time, width)
        n_canonical = time * width
        print(f"time={time} width={width}")
        counts = {}
        for name in ARCHITECTURES:
            model = build(name, time, width, adj, coord_slots, n_canonical)
            n = sum(p.numel() for p in model.parameters())
            counts[name] = n
            out = model(torch.rand(7, time, width))
            assert out.shape == (7,), out.shape
            print(f"   {name:<9} {n:>9,} params   output {tuple(out.shape)}")
        spread = max(counts.values()) / min(counts.values())
        print(f"   spread {spread:.2f}x  {'ok' if spread <= 2.0 else 'TOO WIDE, rebalance'}")
