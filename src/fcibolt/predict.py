"""Using a trained model on new data, and checking it afterwards against what really happened.

``predict``: for a scan in the cube, the calibrated probability of lightning in the next hour on
the cube's grid → ``work/predictions.zarr`` (same time axis as the cube), plus a PNG quick-look and,
optionally, a Cloud-Optimized GeoTIFF.

``verify``: once the LI data of the following hour has arrived (``fetch-li`` + ``labels``), every
stored prediction is scored, exactly like the test evaluation, against persistence computed for
the same scenes. This is the real test on unseen data, and it keeps running as long as you predict.
"""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import zarr

from .config import Config, utc
from .evaluate import Calibration
from .features import FeatureReader
from .labels import UNKNOWN, Labels, dilate
from .metrics import Acc, scores
from .predictors import CNN, Persistence

CYCLE = timedelta(minutes=10)


def check_compatible(cfg: Config, ckpt: dict) -> None:
    trained = ckpt.get("experiment", {})
    for sec in ("features", "target"):
        if trained.get(sec) != cfg.to_dict()[sec]:
            raise ValueError(f"[{sec}] of the configuration differs from the one the model was trained with:\n"
                             f"  trained: {trained.get(sec)}\n  now:     {cfg.to_dict()[sec]}")


class Store:
    def __init__(self, path, x=None, y=None, t0=None, meta=None):
        self.root = zarr.open_group(str(path), mode="a")
        if "prob" not in self.root:
            h, w = len(y), len(x)
            self.root.create_array("prob", shape=(0, h, w), chunks=(1, h, w), dtype="uint8", fill_value=255,
                                   compressors=zarr.codecs.ZstdCodec(level=3),
                                   attributes={"units": "%", "long_name": "probability of lightning in the next hour", "_FillValue": 255})
            self.root.create_array("issued", shape=(0,), chunks=(4096,), dtype="int64", fill_value=-1)
            self.root.create_array("x", shape=(w,), dtype="float64")[:] = x
            self.root.create_array("y", shape=(h,), dtype="float64")[:] = y
            self.root.attrs.update({"t0": t0.isoformat()})
        if meta:
            self.root.attrs.update(meta)

    def put(self, i, p):
        a = self.root["prob"]
        if a.shape[0] <= i:
            a.resize((i + 1,) + a.shape[1:])
            self.root["issued"].resize((i + 1,))
        a[i] = np.round(np.clip(p, 0, 1) * 100).astype("uint8")
        self.root["issued"][i] = int(datetime.now(timezone.utc).timestamp())

    def has(self, i):
        return i < self.root["issued"].shape[0] and self.root["issued"][i] > 0

    def get(self, i):
        return self.root["prob"][i].astype("float32") / 100.0

    def slots(self):
        iss = self.root["issued"][:]
        return list(np.flatnonzero(iss > 0))


def predict(cfg: Config, cube, run_dir, times, flash_store=None, png=True, cog=False, progress=print, model: str = "auto") -> list[dict]:
    """``model``: "unet", "ensemble" (U-Net + LightGBM) or "auto" (the ensemble when calibrated)."""
    from . import labels as L
    from .evaluate import ENSEMBLE

    run = Path(run_dir)
    cnn = CNN(run / "best.pt", cfg.train.device)
    check_compatible(cfg, cnn.ckpt)
    calib = Calibration.load(run / "calibration.json")
    if "unet" not in calib.d:
        raise ValueError("the run has no calibration: run `fcibolt calibrate` first")
    if model == "auto":
        model = "ensemble" if "ensemble" in calib.d and (cfg.work / "baselines" / "lightgbm.txt").exists() else "unet"
    lgbm = None
    if model == "ensemble":
        from .predictors import load_predictors

        lgbm = load_predictors(cfg, None)["lightgbm"]
    th = calib.threshold(model)
    t0 = cube.config.t0
    slots = []
    for t in times:
        t = utc(t)
        i = int(round((t - t0) / CYCLE))
        slots.append(i)
    if cfg.features.past_lightning:
        if flash_store is None:
            raise ValueError("this model uses past lightning: LI flashes are needed (fcibolt fetch-li)")
        L.build(cfg, cube, flash_store, t0 + min(slots) * CYCLE, t0 + max(slots) * CYCLE, progress=None)
    labels = Labels(cfg.labels_path) if cfg.labels_path.exists() else None
    reader = FeatureReader(cfg, cube, labels)
    if lgbm is not None:
        lgbm.layout = reader.layout.names
    ds = cube.dataset("2km")
    store = Store(cfg.work / "predictions.zarr", ds.x.values, ds.y.values, t0, {"run": str(run), "threshold": th, "model": model})
    out = []
    for i in slots:
        if not reader.ready(i):
            out.append({"slot": i, "time": (t0 + i * CYCLE).isoformat(), "status": "scans missing"})
            continue
        x = reader.inputs(i)
        if model == "ensemble":
            past = labels.past(i) if labels is not None else None
            raw = {"unet": cnn(i, x, past), "lightgbm": lgbm(i, x, past)}
            p = calib("ensemble", np.mean([calib(k, raw[k]) for k in ENSEMBLE], axis=0))
        else:
            p = calib("unet", cnn(i, x, None))
        store.put(i, p)
        rec = {"slot": i, "model": model, "time": (t0 + i * CYCLE).isoformat(), "valid": f"{t0 + (i + 1) * CYCLE:%H:%M}–{t0 + (i + 1) * CYCLE + timedelta(minutes=cfg.target.lead_minutes):%H:%M} UTC",
               "max_probability": float(p.max()), "area_above_threshold_px": int((p >= th).sum()), "status": "ok"}
        d = cfg.work / "predictions"
        d.mkdir(exist_ok=True)
        if png:
            rec["png"] = str(_png(reader, i, x, p, th, d, cfg))
        if cog:
            rec["cog"] = str(_cog(cube, i, p, d))
        out.append(rec)
        if progress:
            progress(f"  {rec['time'][:16]}  max P = {rec['max_probability']:.2f}, {rec['area_above_threshold_px']} px above {th:.2f}")
    return out


def _png(reader, i, x, p, th, d, cfg):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = reader.layout.names
    bt = x[names.index("ir_105@t")] if "ir_105@t" in names else x[0]
    fig, ax = plt.subplots(figsize=(8, 8 * bt.shape[0] / bt.shape[1] + 0.6))
    ax.imshow(bt, cmap="Greys", vmin=200, vmax=300)
    m = np.ma.masked_less(p, 0.05)
    im = ax.imshow(m, cmap="plasma", vmin=0, vmax=1, alpha=0.65)
    ax.contour(p, levels=[th], colors="cyan", linewidths=1)
    t = reader.time(i) + CYCLE
    ax.set_title(f"P(lightning {t:%H:%M}–{t + timedelta(minutes=cfg.target.lead_minutes):%H:%M} UTC), issued from the {reader.time(i):%Y-%m-%d %H:%M} scan\n"
                 f"cyan: warning threshold {th:.2f}", fontsize=9)
    ax.set_xticks([]); ax.set_yticks([])
    fig.colorbar(im, ax=ax, shrink=0.7, label="probability")
    f = d / f"lightning_{reader.time(i):%Y%m%d_%H%M}.png"
    fig.savefig(f, dpi=90, bbox_inches="tight")
    plt.close(fig)
    return f


def _cog(cube, i, p, d):
    import rasterio
    from rasterio.crs import CRS
    from rasterio.transform import from_origin

    ds = cube.dataset("2km")
    g = cube.geos()
    x, y = ds.x.values * g.h, ds.y.values * g.h
    dx, dy = x[1] - x[0], y[0] - y[1]
    f = d / f"lightning_{cube.config.time_of(i):%Y%m%d_%H%M}.tif"
    with rasterio.open(f, "w", driver="COG", width=len(x), height=len(y), count=1, dtype="float32", crs=CRS.from_proj4(g.proj4),
                       transform=from_origin(x[0] - dx / 2, y[0] + dy / 2, dx, dy), nodata=np.nan, compress="deflate") as o:
        o.write(p.astype("float32"), 1)
        o.update_tags(quantity="probability of lightning in the next hour")
    return f


def verify(cfg: Config, cube, run_dir, progress=print) -> dict:
    """Scores every stored prediction whose following hour of LI data is complete."""
    run = Path(run_dir)
    labels = Labels(cfg.labels_path)
    st = Store(cfg.work / "predictions.zarr")
    calib = Calibration.load(run / "calibration.json")
    model = st.root.attrs.get("model", "unet")
    th = {"unet": calib.threshold(model), "persistence": calib.threshold("persistence")}
    pers = None
    bpath = cfg.work / "baselines" / "persistence.json"
    if bpath.exists():
        d = json.loads(bpath.read_text())
        pers = Persistence(d["radius"], d["table"])
    clim = json.loads((cfg.work / "baselines" / "climatology.json").read_text())["rate"] if (cfg.work / "baselines" / "climatology.json").exists() else 0.0
    accs = {"unet": Acc(), "persistence": Acc()}
    rows = []
    m = cfg.eval.margin_px
    sl = (slice(m, -m or None), slice(m, -m or None))
    t0 = cube.config.t0
    for i in st.slots():
        if not labels.ok(int(i), need_past=True):
            continue
        y = labels.future(int(i))
        if (y == UNKNOWN).any():
            continue
        past = labels.past(int(i))
        init = (y == 1) & (dilate((past > 0).astype("uint8"), cfg.target.initiation_radius_px) == 0)
        p = st.get(int(i))
        day = (t0 + (int(i) + 1) * CYCLE).strftime("%Y-%m-%d")
        accs["unet"].add(day, p[sl], (y == 1)[sl], init[sl], clim)
        a1 = Acc(); a1.add(day, p[sl], (y == 1)[sl], init[sl], clim)
        s = scores(a1.total(), th["unet"])
        yy, warn = (y == 1)[sl], p[sl] >= th["unet"]
        row = {"time": (t0 + int(i) * CYCLE).isoformat(), "lightning_px": int(yy.sum()), "new_lightning_px": int(init[sl].sum()),
               "brier": s["brier"], "pod": s["pod"], "far": s["far"], "csi": s["csi"],
               "tp": int((warn & yy).sum()), "fp": int((warn & ~yy).sum()), "fn": int((~warn & yy).sum()),
               "new_hit": int((warn & init[sl]).sum()), "brier_sum": float(((p[sl] - yy) ** 2).sum()),
               "brier_clim_sum": float(((clim - yy) ** 2).sum()), "pixels": int(yy.size)}
        if pers is not None:
            pp = calib("persistence", pers(int(i), None, past))
            accs["persistence"].add(day, pp[sl], (y == 1)[sl], init[sl], clim)
            a2 = Acc(); a2.add(day, pp[sl], (y == 1)[sl], init[sl], clim)
            row["persistence_csi"] = scores(a2.total(), th["persistence"])["csi"]
            row["persistence_brier_sum"] = float(((pp[sl] - (y == 1)[sl]) ** 2).sum())
        rows.append(row)
    if not rows:
        return {"verified": 0, "note": "no prediction has complete LI data for its next hour yet"}
    import pandas as pd

    df = pd.DataFrame(rows)
    df.to_csv(cfg.work / "verification.csv", index=False)
    summary = {"verified": len(rows), "model": model, "from": rows[0]["time"], "to": rows[-1]["time"],
               "unet": scores(accs["unet"].total(), th["unet"])}
    if pers is not None:
        summary["persistence"] = scores(accs["persistence"].total(), th["persistence"])
    (cfg.work / "verification.json").write_text(json.dumps(summary, indent=1))
    (cfg.work / "verification_hist.json").write_text(json.dumps({k: a.to_dict() for k, a in accs.items() if a.days}))
    if progress:
        u = summary["unet"]
        msg = f"verified {len(rows)} forecasts ({model}): CSI {u['csi']:.3f}, POD {u['pod']:.3f}, FAR {u['far']:.3f}, BSS {u['bss']:.3f}, new-lightning POD {u['initiation_pod']:.3f}"
        if pers is not None:
            msg += f" | persistence CSI {summary['persistence']['csi']:.3f}"
        progress(msg)
    return summary
