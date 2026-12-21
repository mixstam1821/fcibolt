"""Calibration on validation, and the honest test: every scene of a period that the model never saw,
at the real frequency of lightning, against baselines, with day-block bootstrap intervals.

Rules this module enforces:

* the probability calibration and the decision threshold are fitted on **validation** scenes and
  applied unchanged to the test period;
* the test period is evaluated on **full scenes** at a fixed interval (not on patches chosen around
  lightning, which would inflate every score);
* skill is reported **relative to baselines** (climatology, persistence, LightGBM), with 95 %
  intervals from resampling whole days, and separately for **lightning initiation** (new storms),
  where persistence has no skill by construction.
"""

from __future__ import annotations

import json
import logging
from datetime import timedelta
from pathlib import Path

import numpy as np

from .config import Config
from .dataset import forecast_slots
from .features import FeatureReader
from .labels import UNKNOWN, Labels, dilate
from .metrics import Acc, best_threshold, bootstrap, reliability, scores
from .predictors import load_predictors

log = logging.getLogger("fcibolt.evaluate")


class Calibration:
    def __init__(self, d: dict | None = None):
        self.d = d or {}

    def __call__(self, name: str, p: np.ndarray) -> np.ndarray:
        c = self.d.get(name)
        if not c:
            return p
        return np.interp(p, c["x"], c["y"]).astype("float32")

    def threshold(self, name: str) -> float:
        return float(self.d.get(name, {}).get("threshold", 0.5))

    def save(self, path):
        Path(path).write_text(json.dumps(self.d, indent=1))

    @classmethod
    def load(cls, path):
        p = Path(path)
        return cls(json.loads(p.read_text()) if p.exists() else {})


ENSEMBLE = ("unet", "lightgbm")


def _scenes(cfg, reader, labels, slots, predictors, calib, fn, progress=None, ensemble: Calibration | None = None):
    """Runs every predictor on full scenes. With ``ensemble`` (the members' calibrations), adds
    "ensemble" = mean of the calibrated U-Net and LightGBM probabilities."""
    m = cfg.eval.margin_px
    sl = (slice(m, -m or None), slice(m, -m or None))
    Ri = cfg.target.initiation_radius_px
    for n, i in enumerate(slots):
        y = labels.future(i)
        if (y == UNKNOWN).any():
            continue
        past = labels.past(i)
        x = reader.inputs(i)
        init = (y == 1) & (dilate((past > 0).astype("uint8"), Ri) == 0)
        raw = {name: pr(i, x, past) for name, pr in predictors.items()}
        if ensemble is not None and all(k in raw for k in ENSEMBLE):
            raw["ensemble"] = np.mean([ensemble(k, raw[k]) for k in ENSEMBLE], axis=0)
        out = {name: (calib(name, p) if calib else p)[sl] for name, p in raw.items()}
        fn(i, out, y[sl], init[sl])
        if progress and n % 100 == 99:
            progress(f"  {n + 1}/{len(slots)} scenes")


def _fit(p, y, w):
    from sklearn.isotonic import IsotonicRegression

    iso = IsotonicRegression(y_min=0, y_max=1, out_of_bounds="clip").fit(p, y, sample_weight=w)
    xk, yk = iso.X_thresholds_, iso.y_thresholds_
    pc = np.interp(p, xk, yk)
    b = np.minimum((pc * 1000).astype(int), 999)
    t = {"pos": np.bincount(b[y == 1], weights=w[y == 1], minlength=1000), "neg": np.bincount(b[y == 0], weights=w[y == 0], minlength=1000)}
    th, csi = best_threshold(t)
    return {"x": xk.tolist(), "y": yk.tolist(), "threshold": th, "val_csi": csi, "val_pixels": int(w.sum())}


def calibrate(cfg: Config, cube, run_dir=None, progress=print, max_neg_fraction: float = 0.05) -> Calibration:
    """Isotonic calibration and CSI-optimal threshold of every predictor, on validation scenes."""
    labels = Labels(cfg.labels_path)
    reader = FeatureReader(cfg, cube, labels)
    preds = load_predictors(cfg, run_dir, layout=reader.layout.names, device=cfg.train.device)
    slots = forecast_slots(cfg, reader, labels, "val", cfg.eval.stride_minutes)
    if not slots:
        raise ValueError("no validation scenes")
    rng = np.random.default_rng(0)
    data = {k: {"p": [], "y": [], "w": []} for k in preds}

    def keep(i, out, y, init):
        yy = y.ravel().astype(bool)
        sel_pos = np.flatnonzero(yy)
        neg = np.flatnonzero(~yy)
        sel_neg = neg[rng.random(len(neg)) < max_neg_fraction]
        for k, p in out.items():
            pp = p.ravel()
            data[k]["p"] += [pp[sel_pos], pp[sel_neg]]
            data[k]["y"] += [np.ones(len(sel_pos)), np.zeros(len(sel_neg))]
            data[k]["w"] += [np.ones(len(sel_pos)), np.full(len(sel_neg), 1 / max_neg_fraction)]

    if progress:
        progress(f"calibrating {list(preds)} on {len(slots)} validation scenes")
    _scenes(cfg, reader, labels, slots, preds, None, keep, progress)
    cal = {}
    arrays = {}
    for k, d in data.items():
        p, y, w = np.concatenate(d["p"]), np.concatenate(d["y"]), np.concatenate(d["w"])
        arrays[k] = p
        cal[k] = _fit(p, y, w)
        if progress:
            progress(f"  {k:12s} threshold {cal[k]['threshold']:.3f} (validation CSI {cal[k]['val_csi']:.3f})")
    if all(k in arrays for k in ENSEMBLE):          # same pixels for every model: the ensemble needs no second pass
        member = Calibration(cal)
        pe = np.mean([member(k, arrays[k]) for k in ENSEMBLE], axis=0)
        cal["ensemble"] = _fit(pe, y, w)
        if progress:
            progress(f"  {'ensemble':12s} threshold {cal['ensemble']['threshold']:.3f} (validation CSI {cal['ensemble']['val_csi']:.3f})")
    c = Calibration(cal)
    if run_dir:
        c.save(Path(run_dir) / "calibration.json")
    return c


def evaluate(cfg: Config, cube, run_dir, split: str = "test", progress=print, examples: int = 4) -> dict:
    labels = Labels(cfg.labels_path)
    reader = FeatureReader(cfg, cube, labels)
    run = Path(run_dir)
    calib = Calibration.load(run / "calibration.json")
    if not calib.d:
        raise ValueError(f"{run}/calibration.json missing: run `fcibolt calibrate` first (on validation data)")
    preds = load_predictors(cfg, run, layout=reader.layout.names, device=cfg.train.device)
    clim = json.load(open(cfg.work / "baselines" / "climatology.json"))["rate"] if (cfg.work / "baselines" / "climatology.json").exists() else 0.0
    slots = forecast_slots(cfg, reader, labels, split, cfg.eval.stride_minutes)
    if not slots:
        raise ValueError(f"no {split} scenes (check [split] {split} and the labels)")
    use_ens = "ensemble" in calib.d and all(k in preds for k in ENSEMBLE)
    accs = {k: Acc() for k in list(preds) + (["ensemble"] if use_ens else [])}
    cases = []

    def acc(i, out, y, init):
        day = (reader.time(i) + timedelta(minutes=10)).strftime("%Y-%m-%d")
        for k, p in out.items():
            accs[k].add(day, p, y == 1, init, clim)
        cases.append((int(init.sum()), int((y == 1).sum()), i))

    if progress:
        progress(f"evaluating {list(preds)} on {len(slots)} {split} scenes "
                 f"({reader.time(slots[0]):%Y-%m-%d} .. {reader.time(slots[-1]):%Y-%m-%d})")
    _scenes(cfg, reader, labels, slots, preds, calib, acc, progress, ensemble=calib if use_ens else None)
    th = {k: calib.threshold(k) for k in accs}
    res = {"split": split, "scenes": len(cases), "days": len(next(iter(accs.values())).days), "thresholds": th,
           "scores": {k: scores(a.total(), th[k]) for k, a in accs.items()},
           "reliability": {k: reliability(a.total()) for k, a in accs.items()}}
    base = [k for k in ("lightgbm", "persistence", "climatology") if k in accs]
    ref = max(base, key=lambda k: res["scores"][k]["ap"]) if base else None
    res["reference"] = ref
    res["bootstrap"] = bootstrap(accs, th, B=cfg.eval.bootstrap, ref=ref if "unet" in accs else None)
    if use_ens and ref:   # the ensemble against the same reference, same resamples
        eb = bootstrap({"ensemble": accs["ensemble"], ref: accs[ref]}, th, B=cfg.eval.bootstrap, ref=ref)
        res["bootstrap"]["ensemble"] = eb["ensemble"]
        res["bootstrap"][f"_diff_vs_{ref}"]["ensemble"] = eb[f"_diff_vs_{ref}"]["ensemble"]
    res["daily"] = {k: {d: scores(a.total([d]), th[k]) for d in sorted(a.days)} for k, a in accs.items()}
    out = run / f"eval_{split}"
    out.mkdir(exist_ok=True)
    json.dump({k: a.to_dict() for k, a in accs.items()}, open(out / "histograms.json", "w"))
    (out / "metrics.json").write_text(json.dumps(res, indent=1, default=float))
    from .report import figures, write_report

    figs = figures(res, accs, out)
    cases.sort(reverse=True)
    figs += _example_maps(cfg, reader, labels, preds, calib, [c[2] for c in cases[:examples]], out)
    write_report(res, figs, out / "report.md", cfg)
    if progress:
        progress(f"wrote {out / 'report.md'}")
    return res


def _example_maps(cfg, reader, labels, preds, calib, slots, out):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    files = []
    bt_i = reader.layout.names.index("ir_105@t") if "ir_105@t" in reader.layout.names else 0
    for i in slots:
        x = reader.inputs(i)
        y = labels.future(i)
        past = labels.past(i)
        names = [k for k in ("persistence", "lightgbm", "unet", "ensemble") if k in preds or (k == "ensemble" and "ensemble" in calib.d and "unet" in preds)]
        fig, axs = plt.subplots(1, len(names) + 1, figsize=(4.6 * (len(names) + 1), 4.2), constrained_layout=True)
        axs = np.atleast_1d(axs)
        axs[0].imshow(x[bt_i], cmap="Greys", vmin=200, vmax=300)
        axs[0].contour(y == 1, levels=[0.5], colors="gold", linewidths=1.0)
        rr, cc = np.nonzero(past)
        axs[0].plot(cc, rr, "r.", ms=2)
        axs[0].set_title(f"IR 10.5 µm {reader.time(i):%Y-%m-%d %H:%M}\nred: flashes last {cfg.target.past_minutes} min, gold: next {cfg.target.lead_minutes} min", fontsize=9)
        raw = {k: preds[k](i, x, past) for k in names if k in preds}
        if "ensemble" in names:
            raw["ensemble"] = np.mean([calib(k, raw[k]) for k in ENSEMBLE], axis=0)
        for ax, k in zip(axs[1:], names):
            p = calib(k, raw[k])
            im = ax.imshow(p, cmap="magma", vmin=0, vmax=1)
            ax.contour(y == 1, levels=[0.5], colors="cyan", linewidths=0.8)
            ax.set_title(f"{k}: P(lightning next {cfg.target.lead_minutes} min)\ncyan: observed", fontsize=9)
        fig.colorbar(im, ax=axs[1:].tolist(), shrink=0.8)
        for ax in axs:
            ax.set_xticks([]); ax.set_yticks([])
        f = out / f"case_{reader.time(i):%Y%m%d_%H%M}.png"
        fig.savefig(f, dpi=90)
        plt.close(fig)
        files.append(f.name)
    return files
