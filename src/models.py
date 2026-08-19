"""Three decoder architectures, kept at comparable parameter counts.

All three take detection events shaped [batch, time, width] and emit one logit: did the
logical observable flip. The padding mask is applied inside every model so that padded slots
in the ragged first and last rounds cannot contribute signal.

Parameter counts are held within roughly a factor of two of each other. Comparing a large
model to a small one and declaring an architecture winner would be measuring capacity, not
inductive bias.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class MLP(nn.Module):
    """Flatten everything and learn. No structure, deliberately.

    Exists to prove the training loop works and to establish what a model with zero
    inductive bias achieves. If a structured model cannot beat this, its structure is not
    earning its place.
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
    """Convolve across detectors within a round, then recur over rounds.

    This is the AlphaQubit shape at small scale: spatial structure handled by convolution,
    temporal correlation by a recurrent layer. The surface code's syndrome history is a
    genuine time series, so a model that reads it in order should beat one that does not.
    """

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
        # Project the flattened per-round feature map rather than pooling over detectors.
        # Pooling was tried first, to keep the GRU input independent of code distance, but
        # it discards which detector fired and the model stalled well short of the MLP.
        # A narrow conv plus a projection keeps position while holding parameters in range.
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
    """Message passing on the detector graph that MWPM matches on.

    The adjacency comes from the detector error model: two detectors are joined when one
    error mechanism flips both. Handing the network the same graph the classical decoder
    uses makes the comparison about what each does with that structure, rather than about
    who got better inputs.
    """

    def __init__(self, time: int, width: int, adjacency: torch.Tensor,
                 channels: int = 128, layers: int = 4):
        super().__init__()
        self.time, self.width = time, width
        self.register_buffer("adj", adjacency)
        self.register_buffer("mask", torch.ones(time, width))
        self.embed = nn.Linear(1, channels)
        # Learnable node identity. Without it every node looks the same to the network:
        # its only feature is a 0 or 1, so the model can count how many detectors fired and
        # see local neighbourhood shape, but not which detectors they were. Decoding needs
        # to know where the error chain sits relative to the logical boundary, which is
        # positional information. Omitting this pinned the GNN at the trivial-decoder floor.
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
            # Residual. Without it, repeated mean-aggregation over-smooths: after a few
            # layers every node carries roughly the graph average and the sparse detection
            # events that actually matter are gone.
            h = h + torch.relu(norm(sw(h) + nw(message))) * live
            h = h * live
        # Mean and max together. Detection events are sparse, usually a handful of ones
        # among a hundred-plus detectors, so mean pooling alone dilutes the signal by the
        # graph size. Max preserves the strongest node response.
        denom = live.sum().clamp(min=1)
        mean_pool = h.sum(dim=1) / denom
        max_pool = h.masked_fill(live == 0, float("-inf")).amax(dim=1)
        return self.head(torch.cat([mean_pool, max_pool], dim=1)).squeeze(-1)


class SyndromeTransformer(nn.Module):
    """Self-attention within each round for global spatial correlation, a per-stabiliser
    recurrent state carried across rounds by physical (x, y) identity.

    ConvGRU's convolution only mixes neighbouring detectors; the GNN's message passing only
    mixes detectors joined by a shared error mechanism. Neither lets a detector attend to
    every other detector in the same round directly. A single physical fault can flip
    detectors on opposite sides of the lattice through a long error chain, so both existing
    models have to relay that correlation across several hops or several rounds. Attention
    reaches all of them in one step - the specific idea AlphaQubit adds on top of what
    ConvGRU and the GNN already do here.

    Recurrent state is indexed by canonical physical slot (see
    circuits.padded_coordinate_slots), not by raw array position: the first and last rounds
    carry fewer detectors than the middle ones, so array index does not track physical
    identity across a width change
    (test_pipeline.py::test_coordinate_index_desyncs_from_naive_local_index proves this
    directly, Gate A). And the recurrence is per-slot, not pooled - ConvGRU's own docstring
    already found that pooling before the recurrent update discards which detector fired and
    stalls training, so this doesn't repeat that mistake.
    """

    def __init__(self, time: int, width: int, coord_slots: torch.Tensor, n_canonical: int,
                 channels: int = 80, heads: int = 4, ff: int = 160, layers: int = 2):
        super().__init__()
        self.time, self.width, self.channels = time, width, channels
        self.n_canonical = n_canonical
        self.register_buffer("mask", torch.ones(time, width))
        self.register_buffer("coord_slots", coord_slots.long())  # [time, width]
        self.embed = nn.Linear(1, channels)
        # Per-physical-location identity, same reasoning as the GNN's `position`: attention
        # has no inherent sense of which detector is which, only what it currently contains.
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
            slots = self.coord_slots[step]  # [width] canonical index per padded position

            h = self.embed(x[:, step, :].unsqueeze(-1)) + self.position[slots]
            key_padding_mask = ~round_mask.unsqueeze(0).expand(b, -1)  # True = ignore
            for layer in self.rounds:
                h = layer(h, src_key_padding_mask=key_padding_mask)
            h = h * round_mask.view(1, -1, 1)

            # Scatter this round's output onto persistent state by physical slot, not array
            # position - a round that skips a stabiliser leaves its state untouched rather
            # than resetting it, since not being measured this round isn't evidence its state
            # should change.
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
        # No real circuit here, deliberately - this block is a parameter-budget sanity check,
        # not a correctness check (Gate A already covers correctness with real coordinates).
        # Treating every padded position as its own canonical slot is the conservative
        # choice: it upper-bounds the position table's size rather than flattering the
        # transformer's parameter count with a smaller, coincidentally-favourable one.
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
