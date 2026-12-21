"""The network: a residual U-Net that maps the stacked scans to a lightning probability per pixel.

Why a U-Net: lightning depends on the *shape and evolution of a cloud* (a growing, cooling, compact
top), not on one pixel. The encoder sees ~100 km of context, the skip connections keep 2 km detail,
and the output is a map at full resolution. It is the architecture that NOAA/CIMSS LightningCast
showed to work operationally for the same problem on GOES; here it is modernised with residual
blocks, GroupNorm (stable with small batches), SiLU and spatial dropout.

Normalisation of the inputs (means/stds from the training set) is stored *in* the model as buffers,
so a checkpoint carries it.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def _groups(c: int) -> int:
    for g in (8, 4, 2, 1):
        if c % g == 0:
            return g
    return 1


class ResBlock(nn.Module):
    def __init__(self, cin: int, cout: int, dropout: float = 0.0):
        super().__init__()
        self.n1 = nn.GroupNorm(_groups(cin), cin)
        self.c1 = nn.Conv2d(cin, cout, 3, padding=1)
        self.n2 = nn.GroupNorm(_groups(cout), cout)
        self.c2 = nn.Conv2d(cout, cout, 3, padding=1)
        self.drop = nn.Dropout2d(dropout) if dropout > 0 else nn.Identity()
        self.skip = nn.Conv2d(cin, cout, 1) if cin != cout else nn.Identity()

    def forward(self, x):
        h = self.c1(F.silu(self.n1(x)))
        h = self.c2(self.drop(F.silu(self.n2(h))))
        return h + self.skip(x)


class UNet(nn.Module):
    def __init__(self, in_channels: int, base: int = 32, depth: int = 4, dropout: float = 0.1,
                 mean=None, std=None, channel_names=None):
        super().__init__()
        self.config = {"in_channels": in_channels, "base": base, "depth": depth, "dropout": dropout}
        self.channel_names = list(channel_names or [])
        self.register_buffer("mean", torch.zeros(in_channels) if mean is None else torch.as_tensor(mean, dtype=torch.float32))
        self.register_buffer("std", torch.ones(in_channels) if std is None else torch.as_tensor(std, dtype=torch.float32))
        widths = [base * 2 ** min(i, 3) for i in range(depth + 1)]
        self.stem = nn.Conv2d(in_channels, widths[0], 3, padding=1)
        self.down = nn.ModuleList()
        self.enc = nn.ModuleList()
        for i in range(depth + 1):
            cin = widths[0] if i == 0 else widths[i - 1]          # after the stem / after down-sampling
            self.enc.append(nn.Sequential(ResBlock(cin, widths[i], dropout if i >= depth - 1 else 0.0),
                                          ResBlock(widths[i], widths[i], dropout if i >= depth - 1 else 0.0)))
            if i < depth:
                self.down.append(nn.Conv2d(widths[i], widths[i], 3, stride=2, padding=1))
        self.up = nn.ModuleList()
        self.dec = nn.ModuleList()
        for i in reversed(range(depth)):
            self.up.append(nn.ConvTranspose2d(widths[i + 1], widths[i], 2, stride=2))
            self.dec.append(nn.Sequential(ResBlock(2 * widths[i], widths[i]), ResBlock(widths[i], widths[i])))
        self.head = nn.Sequential(nn.GroupNorm(_groups(widths[0]), widths[0]), nn.SiLU(), nn.Conv2d(widths[0], 1, 1))
        self.depth = depth

    def forward(self, x):
        """x: (B, C, H, W) physical inputs; H, W multiples of 2**depth. Returns logits (B, 1, H, W)."""
        x = (x - self.mean[None, :, None, None]) / self.std[None, :, None, None]
        h = self.stem(x)
        skips = []
        for i, blk in enumerate(self.enc):
            h = blk(h)
            if i < self.depth:
                skips.append(h)
                h = self.down[i](h)
        for up, dec in zip(self.up, self.dec):
            h = up(h)
            h = dec(torch.cat([h, skips.pop()], 1))
        return self.head(h)

    @torch.no_grad()
    def predict(self, x: torch.Tensor) -> torch.Tensor:
        """Probabilities for an input of any size (padded to a multiple of 2**depth by reflection)."""
        m = 2 ** self.depth
        h, w = x.shape[-2:]
        ph, pw = (-h) % m, (-w) % m
        if ph or pw:
            x = F.pad(x, (0, pw, 0, ph), mode="replicate")
        return torch.sigmoid(self(x))[..., :h, :w]

    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters())


def save(model: UNet, path, **extra) -> None:
    torch.save({"state_dict": model.state_dict(), "config": model.config, "channel_names": model.channel_names, **extra}, path)


def load(path, device="cpu") -> tuple[UNet, dict]:
    ck = torch.load(path, map_location=device, weights_only=False)
    m = UNet(channel_names=ck.get("channel_names"), **ck["config"])
    m.load_state_dict(ck["state_dict"])
    m.eval()
    return m.to(device), ck
