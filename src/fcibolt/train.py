"""Training the U-Net on the patches.

Plain, well-understood choices on purpose: binary cross-entropy (a proper score, so the outputs are
probabilities, later calibrated), AdamW, linear warm-up then cosine decay, flips as augmentation,
early stopping on the **validation loss** (never on the test set), best checkpoint kept.
Everything that defines the run is saved in the checkpoint and in ``run.json``.
"""

from __future__ import annotations

import csv
import json
import math
import platform
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from . import __version__
from .config import Config
from .dataset import PatchDataset
from .model import UNet, save


def device_of(name: str):
    import torch

    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _ap(y, p):
    from sklearn.metrics import average_precision_score

    return float(average_precision_score(y, p)) if 0 < y.sum() < len(y) else float("nan")


def train(cfg: Config, run_dir, progress=print) -> dict:
    import torch
    from torch.utils.data import DataLoader

    tc = cfg.train
    torch.manual_seed(tc.seed)
    np.random.seed(tc.seed)
    run = Path(run_dir)
    run.mkdir(parents=True, exist_ok=True)
    stats = json.loads((cfg.patches_path / "stats.json").read_text())
    dev = device_of(tc.device)
    tr = PatchDataset(cfg.patches_path, "train", augment=tc.augment)
    va = PatchDataset(cfg.patches_path, "val", augment=False)
    g = torch.Generator()
    g.manual_seed(tc.seed)
    dl_tr = DataLoader(tr, batch_size=tc.batch, shuffle=True, num_workers=tc.workers, drop_last=len(tr) > tc.batch,
                       generator=g, persistent_workers=tc.workers > 0, pin_memory=dev.type == "cuda")
    dl_va = DataLoader(va, batch_size=tc.batch, shuffle=False, num_workers=tc.workers)
    C = len(stats["layout"])
    model = UNet(C, cfg.model.base, cfg.model.depth, cfg.model.dropout, stats["mean"], stats["std"], stats["layout"]).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=tc.lr, weight_decay=tc.weight_decay)
    steps = max(1, tc.epochs * len(dl_tr))
    warm = max(1, tc.warmup_epochs * len(dl_tr))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / steps))))
    loss_fn = torch.nn.BCEWithLogitsLoss()
    amp = dev.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    info = {"fcibolt": __version__, "started": datetime.now(timezone.utc).isoformat(timespec="seconds"), "device": str(dev),
            "torch": torch.__version__, "python": platform.python_version(), "parameters": model.n_params(),
            "train_patches": len(tr), "val_patches": len(va), "config": cfg.to_dict(), "layout": stats["layout"]}
    (run / "run.json").write_text(json.dumps(info, indent=1, default=str))
    if progress:
        progress(f"training on {dev}: {model.n_params():,} parameters, {len(tr)} train / {len(va)} val patches, {C} input channels")
    hist = []
    best, bad = float("inf"), 0
    for ep in range(1, tc.epochs + 1):
        t = time.time()
        model.train()
        tot = n = 0
        for x, y in dl_tr:
            x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", enabled=amp):
                loss = loss_fn(model(x), y)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            tot += loss.item() * len(x)
            n += len(x)
        model.eval()
        vl = vn = 0
        ys, ps = [], []
        with torch.no_grad():
            for x, y in dl_va:
                x, y = x.to(dev), y.to(dev)
                lo = model(x)
                vl += loss_fn(lo, y).item() * len(x)
                vn += len(x)
                ys.append(y.cpu().numpy().ravel()[::7])
                ps.append(torch.sigmoid(lo).cpu().numpy().ravel()[::7])
        vloss = vl / max(vn, 1)
        ap = _ap(np.concatenate(ys), np.concatenate(ps))
        row = {"epoch": ep, "train_loss": tot / max(n, 1), "val_loss": vloss, "val_ap": ap, "lr": opt.param_groups[0]["lr"], "seconds": time.time() - t}
        hist.append(row)
        improved = vloss < best - 1e-5
        if improved:
            best, bad = vloss, 0
            save(model, run / "best.pt", epoch=ep, val=row, experiment=cfg.to_dict(), stats=stats, fcibolt=__version__)
        else:
            bad += 1
        if progress:
            progress(f"  epoch {ep:3d}  train {row['train_loss']:.4f}  val {vloss:.4f}  val AP {ap:.3f}  {row['seconds']:.0f}s{'  *' if improved else ''}")
        with open(run / "history.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(row))
            w.writeheader()
            w.writerows(hist)
        if bad >= tc.patience:
            if progress:
                progress(f"  early stop: no validation improvement for {tc.patience} epochs")
            break
    save(model, run / "last.pt", epoch=ep, experiment=cfg.to_dict(), stats=stats, fcibolt=__version__)
    info.update({"finished": datetime.now(timezone.utc).isoformat(timespec="seconds"), "best_val_loss": best,
                 "epochs_run": len(hist), "best_epoch": min(hist, key=lambda r: r["val_loss"])["epoch"]})
    (run / "run.json").write_text(json.dumps(info, indent=1, default=str))
    return info
