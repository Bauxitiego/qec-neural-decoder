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


def build(name: str, time: int, width: int, adjacency: torch.Tensor | None = None) -> nn.Module:
    if name == "mlp":
        return MLP(time, width)
    if name == "convgru":
        return ConvGRU(time, width)
    if name == "gnn":
        if adjacency is None:
            raise ValueError("gnn needs an adjacency matrix")
        return GNN(time, width, adjacency)
    raise ValueError(f"unknown model {name}")


ARCHITECTURES = ("mlp", "convgru", "gnn")


if __name__ == "__main__":
    for time, width in ((4, 8), (6, 24)):
        adj = torch.eye(time * width)
        print(f"time={time} width={width}")
        counts = {}
        for name in ARCHITECTURES:
            model = build(name, time, width, adj)
            n = sum(p.numel() for p in model.parameters())
            counts[name] = n
            out = model(torch.rand(7, time, width))
            assert out.shape == (7,), out.shape
            print(f"   {name:<9} {n:>9,} params   output {tuple(out.shape)}")
        spread = max(counts.values()) / min(counts.values())
        print(f"   spread {spread:.2f}x  {'ok' if spread <= 2.0 else 'TOO WIDE, rebalance'}")
