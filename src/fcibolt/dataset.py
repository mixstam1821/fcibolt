"""Training/validation patches, and the list of forecast times of each split.

Only **train** and **val** are turned into patches. The **test** period is never sampled: it is
evaluated later on every full scene, at the real frequency of lightning (``fcibolt evaluate``).

Patches are drawn around lightning (positives) and elsewhere (negatives, half of them "hard": cold
cloud without lightning), so the model sees enough of the rare class. That changes the base rate the
model learns, which is why probabilities are calibrated afterwards on full validation scenes.
"""

from __future__ import annotations

import json
import logging
from datetime import timedelta
from pathlib import Path

import numpy as np

from .config import Config
from .features import FeatureReader, Layout
from .labels import UNKNOWN, Labels

log = logging.getLogger("fcibolt.dataset")
SHARD = 256


def forecast_slots(cfg: Config, reader: FeatureReader, labels: Labels, split: str, stride_minutes: int) -> list[int]:
    """Slots of a split whose inputs are complete and whose target is known."""
    step = max(1, stride_minutes // 10)
    out = []
    n = min(len(reader.avail), labels.nslots)
    for i in range(0, n, step):
        T = reader.time(i) + timedelta(minutes=10)
        if cfg.split_of(T) != split:
            continue
        if not reader.ready(i) or not labels.ok(i, need_past=cfg.features.past_lightning):
            continue
        out.append(i)
    return out


class ShardWriter:
    def __init__(self, root: Path, split: str, channels: int, patch: int):
        self.dir = root / split
        self.dir.mkdir(parents=True, exist_ok=True)
        for f in self.dir.glob("*.npy"):
            f.unlink()
        self.x, self.y, self.meta = [], [], []
        self.n = self.k = 0
        self.channels, self.patch = channels, patch

    def add(self, x, y, meta):
        self.x.append(x.astype("float16"))
        self.y.append(y.astype("uint8"))
        self.meta.append(meta)
        if len(self.x) >= SHARD:
            self.flush()

    def flush(self):
        if not self.x:
            return
        np.save(self.dir / f"x_{self.k:05d}.npy", np.stack(self.x))
        np.save(self.dir / f"y_{self.k:05d}.npy", np.stack(self.y))
        self.n += len(self.x)
        self.k += 1
        self.x, self.y = [], []

    def close(self):
        self.flush()
        (self.dir / "meta.json").write_text(json.dumps(self.meta))
        return self.n


def _pick(rng, mask, k, patch, h, w):
    """Up to k patch corners whose centre falls on mask."""
    rr, cc = np.nonzero(mask)
    if len(rr) == 0:
        return []
    idx = rng.choice(len(rr), size=min(k, len(rr)), replace=False)
    out = []
    for j in idx:
        r0 = int(np.clip(rr[j] - patch // 2 + rng.integers(-patch // 4, patch // 4 + 1), 0, h - patch))
        c0 = int(np.clip(cc[j] - patch // 2 + rng.integers(-patch // 4, patch // 4 + 1), 0, w - patch))
        out.append((r0, c0))
    return out


def build(cfg: Config, cube, progress=print) -> dict:
    """Writes ``work/patches/{train,val}/`` and ``work/patches/stats.json`` (training means/stds)."""
    labels = Labels(cfg.labels_path)
    reader = FeatureReader(cfg, cube, labels)
    sc = cfg.sample
    P = sc.patch
    if reader.h < P or reader.w < P:
        raise ValueError(f"the area ({reader.h} x {reader.w} px) is smaller than sample.patch = {P}")
    rng = np.random.default_rng(sc.seed)
    root = cfg.patches_path
    root.mkdir(parents=True, exist_ok=True)
    layout = Layout.of(cfg)
    report = {"layout": layout.names, "patch": P}
    sums = np.zeros(len(layout), "float64")
    sq = np.zeros(len(layout), "float64")
    cnt = 0
    bt_idx = cfg.features.bt.index("ir_105") if "ir_105" in cfg.features.bt else 0
    for split in ("train", "val"):
        slots = forecast_slots(cfg, reader, labels, split, sc.stride_minutes)
        rng.shuffle(slots)
        wr = ShardWriter(root, split, len(layout), P)
        n_pos = n_neg = 0
        cap = sc.max_patches if split == "train" else max(1, sc.max_patches // 4)
        for done, i in enumerate(sorted(slots)):
            if wr.n + len(wr.x) >= cap:
                break
            y = labels.future(i)
            if (y == UNKNOWN).any():
                continue
            x = reader.inputs(i)
            pos = y == 1
            # positive patches: centred on lightning, at most a few per scene, spread out
            n_p = int(min(sc.max_pos_per_scene, max(1, pos.sum() // (P * P // 16)))) if pos.any() else 0
            corners = _pick(rng, pos, n_p, P, reader.h, reader.w)
            k_neg = rng.poisson(sc.neg_per_pos * max(len(corners), 0.25))
            cold = (x[bt_idx] < 245) & ~pos
            hard = _pick(rng, cold, (k_neg + 1) // 2, P, reader.h, reader.w)
            easy = [(int(rng.integers(0, reader.h - P + 1)), int(rng.integers(0, reader.w - P + 1))) for _ in range(k_neg - len(hard))]
            for kind, cs in (("pos", corners), ("hard", hard), ("neg", easy)):
                for r0, c0 in cs:
                    xp, yp = x[:, r0:r0 + P, c0:c0 + P], y[r0:r0 + P, c0:c0 + P]
                    wr.add(xp, yp, {"slot": int(i), "r0": r0, "c0": c0, "kind": kind})
                    n_pos += kind == "pos"
                    n_neg += kind != "pos"
                    if split == "train":
                        v = xp.reshape(len(layout), -1).astype("float64")
                        sums += v.mean(1)
                        sq += (v**2).mean(1)
                        cnt += 1
            if progress and done % 200 == 199:
                progress(f"  {split}: {done + 1}/{len(slots)} scenes, {wr.n + len(wr.x)} patches")
        n = wr.close()
        report[split] = {"scenes": len(slots), "patches": n, "positive_patches": n_pos, "negative_patches": n_neg,
                         "first": str(reader.time(min(slots))) if slots else None, "last": str(reader.time(max(slots))) if slots else None}
        if progress:
            progress(f"  {split}: {n} patches ({n_pos} around lightning) from {len(slots)} scenes")
    if cnt == 0:
        raise ValueError("no training patches: check the split periods, the labels and the cube")
    mean = sums / cnt
    std = np.sqrt(np.maximum(sq / cnt - mean**2, 1e-6))
    report["mean"], report["std"] = mean.tolist(), std.tolist()
    (root / "stats.json").write_text(json.dumps(report, indent=1))
    return report


class PatchDataset:
    """torch Dataset over the shards of a split (memory-mapped)."""

    def __init__(self, root, split: str, augment: bool = False, seed: int = 0):
        d = Path(root) / split
        xs = sorted(d.glob("x_*.npy"))
        if not xs:
            raise FileNotFoundError(f"no patches in {d}: run `fcibolt dataset` first")
        self.x = [np.load(f, mmap_mode="r") for f in xs]
        self.y = [np.load(str(f).replace("x_", "y_"), mmap_mode="r") for f in xs]
        self.index = [(k, j) for k, a in enumerate(self.x) for j in range(len(a))]
        self.augment = augment

    def __len__(self):
        return len(self.index)

    def __getitem__(self, n):
        import torch

        k, j = self.index[n]
        x = np.asarray(self.x[k][j], dtype="float32")
        y = np.asarray(self.y[k][j], dtype="float32")[None]
        if self.augment:                       # torch's RNG: differently seeded in every DataLoader worker
            if torch.rand(1).item() < 0.5:
                x, y = x[:, :, ::-1], y[:, :, ::-1]
            if torch.rand(1).item() < 0.5:
                x, y = x[:, ::-1, :], y[:, ::-1, :]
        return torch.from_numpy(np.ascontiguousarray(x)), torch.from_numpy(np.ascontiguousarray(y))
