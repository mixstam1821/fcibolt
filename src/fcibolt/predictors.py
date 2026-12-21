"""Everything that turns the inputs of a forecast time into a probability map: the U-Net and the
baselines it has to beat. All share one interface, so evaluation treats them identically.

Baselines (fitted on the training period only):

* **climatology** — the training base rate everywhere. Skill is measured against it.
* **persistence** — "lightning continues where it is": P(lightning | flashes nearby in the last
  30 min), as an empirical table. Hard to beat for ongoing storms, useless for new ones.
* **lightgbm** — gradient-boosted trees on hand-made per-pixel features (temperatures, cooling
  rates, local minima, split window, water-vapour difference, nearby past flashes). A strong
  classical model: if the U-Net cannot beat it, the U-Net is not worth its complexity.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.ndimage import maximum_filter, minimum_filter, uniform_filter

from .config import Config
from .labels import UNKNOWN, disk


class Predictor:
    name = "base"

    def __call__(self, i: int, x: np.ndarray, past: np.ndarray | None) -> np.ndarray:
        raise NotImplementedError


# --------------------------------------------------------------------------------------- U-Net
class CNN(Predictor):
    name = "unet"

    def __init__(self, path, device="auto"):
        from .model import load
        from .train import device_of

        self.dev = device_of(device)
        self.model, self.ckpt = load(path, self.dev)
        self.layout = self.ckpt.get("channel_names")

    def __call__(self, i, x, past):
        import torch

        with torch.no_grad():
            t = torch.from_numpy(x[None]).to(self.dev)
            return self.model.predict(t)[0, 0].float().cpu().numpy()


# --------------------------------------------------------------------------------------- baselines
class Climatology(Predictor):
    name = "climatology"

    def __init__(self, rate: float):
        self.rate = float(rate)

    def __call__(self, i, x, past):
        return np.full(x.shape[-2:], self.rate, "float32")


PERSIST_EDGES = [0, 1, 2, 4, 8, 16, 32, 1 << 30]


class Persistence(Predictor):
    name = "persistence"

    def __init__(self, radius: int, table: list[float]):
        self.radius, self.table = radius, np.asarray(table, "float32")

    @staticmethod
    def bucket(past: np.ndarray, radius: int) -> np.ndarray:
        near = uniform_filter(past.astype("float32"), size=2 * radius + 1) * (2 * radius + 1) ** 2   # flashes within the box
        return np.clip(np.digitize(np.round(near), PERSIST_EDGES[1:-1], right=False), 0, len(PERSIST_EDGES) - 2)

    def __call__(self, i, x, past):
        return self.table[self.bucket(past, self.radius)]


def pixel_features(x: np.ndarray, layout: list[str], cfg: Config, past: np.ndarray | None) -> tuple[np.ndarray, list[str]]:
    """Per-pixel features for the tree model: (F, H, W) and their names."""
    idx = {n: k for k, n in enumerate(layout)}
    F, names = [], []

    def add(a, n):
        F.append(a.astype("float32"))
        names.append(n)

    def ch(c, lag=0):
        tag = "t" if lag == 0 else f"t-{lag}"
        k = idx.get(f"{c}@{tag}")
        return None if k is None else x[k]

    for c in cfg.features.bt:
        add(ch(c), c)
    for c in cfg.features.solar:
        add(ch(c), c)
    ir = ch("ir_105")
    if ir is not None:
        for lag in (10, 20, 30):
            prev = ch("ir_105", lag)
            if prev is not None:
                add(ir - prev, f"d_ir_105_{lag}min")
        for s in (5, 15, 31):
            m = minimum_filter(ir, size=s)
            add(m, f"min_ir_105_{s}px")
            prev = ch("ir_105", 10)
            if prev is not None:
                add(m - minimum_filter(prev, size=s), f"d_min_ir_105_{s}px_10min")
        if ch("ir_123") is not None:
            add(ir - ch("ir_123"), "ir_105-ir_123")
        if ch("wv_63") is not None:
            add(ch("wv_63") - ir, "wv_63-ir_105")
            if ch("wv_63", 10) is not None:
                add(ch("wv_63") - ch("wv_63", 10), "d_wv_63_10min")
    if "cos_sza" in idx:
        add(x[idx["cos_sza"]], "cos_sza")
    if past is not None and cfg.features.past_lightning:
        lp = np.log1p(past.astype("float32"))
        for r in (2, 8, 20):
            add(maximum_filter(lp, footprint=disk(r)), f"past_max_{r}px")
        add(uniform_filter(lp, size=17), "past_mean_17px")
    return np.stack(F), names


class LGBM(Predictor):
    name = "lightgbm"

    def __init__(self, booster, cfg: Config, layout):
        self.booster, self.cfg, self.layout = booster, cfg, layout

    def __call__(self, i, x, past):
        f, _ = pixel_features(x, self.layout, self.cfg, past)
        h, w = x.shape[-2:]
        return self.booster.predict(f.reshape(len(f), -1).T, num_threads=0).reshape(h, w).astype("float32")


# --------------------------------------------------------------------------------------- fitting
def fit_baselines(cfg: Config, reader, labels, train_slots, val_slots, out_dir, progress=print, max_scenes: int = 600) -> dict:
    """Fits climatology, persistence and LightGBM on the training period; saves to ``out_dir``."""
    import lightgbm as lgb

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(cfg.sample.seed)
    m = cfg.eval.margin_px
    R = cfg.target.radius_px + 2
    pos = tot = 0
    cnt = np.zeros(len(PERSIST_EDGES) - 1)
    hit = np.zeros(len(PERSIST_EDGES) - 1)
    rows_tr = {"X": [], "y": []}
    rows_va = {"X": [], "y": []}
    names = None

    def sample(slots, rows, cap):
        nonlocal names, pos, tot
        slots = list(slots)
        rng.shuffle(slots)
        for i in slots[:cap]:
            y = labels.future(i)[m:-m or None, m:-m or None]
            if (y == UNKNOWN).any():
                continue
            past = labels.past(i)
            x = reader.inputs(i)
            if rows is rows_tr:
                pos += int(y.sum())
                tot += y.size
                b = Persistence.bucket(past, R)[m:-m or None, m:-m or None]
                np.add.at(cnt, b.ravel(), 1)
                np.add.at(hit, b.ravel(), y.ravel())
            f, names = pixel_features(x, reader.layout.names, cfg, past)
            f = f[:, m:-m or None, m:-m or None].reshape(len(f), -1).T
            yy = y.ravel()
            p_idx = np.flatnonzero(yy == 1)
            n_idx = np.flatnonzero(yy == 0)
            p_idx = rng.choice(p_idx, size=min(len(p_idx), 400), replace=False) if len(p_idx) else p_idx
            k = max(200, 3 * len(p_idx))
            n_idx = rng.choice(n_idx, size=min(len(n_idx), k), replace=False)
            sel = np.concatenate([p_idx, n_idx])
            rows["X"].append(f[sel])
            rows["y"].append(yy[sel])

    sample(train_slots, rows_tr, max_scenes)
    sample(val_slots, rows_va, max_scenes // 3)
    rate = pos / max(tot, 1)
    table = np.where(cnt > 0, hit / np.maximum(cnt, 1), rate)
    json.dump({"rate": rate, "pixels": tot}, open(out / "climatology.json", "w"))
    json.dump({"radius": R, "edges": PERSIST_EDGES, "table": table.tolist(), "counts": cnt.tolist()}, open(out / "persistence.json", "w"))
    Xtr, ytr = np.concatenate(rows_tr["X"]), np.concatenate(rows_tr["y"])
    Xva, yva = np.concatenate(rows_va["X"]), np.concatenate(rows_va["y"])
    if progress:
        progress(f"  climatology {rate:.4f}; persistence table {np.round(table, 3).tolist()}")
        progress(f"  lightgbm: {len(ytr):,} training pixels ({int(ytr.sum()):,} lightning), {len(names)} features")
    params = {"objective": "binary", "learning_rate": 0.05, "num_leaves": 63, "min_data_in_leaf": 100, "feature_fraction": 0.8,
              "bagging_fraction": 0.8, "bagging_freq": 1, "lambda_l2": 1.0, "verbose": -1, "seed": cfg.sample.seed}
    booster = lgb.train(params, lgb.Dataset(Xtr, ytr, feature_name=names), num_boost_round=1000,
                        valid_sets=[lgb.Dataset(Xva, yva, feature_name=names)], callbacks=[lgb.early_stopping(50, verbose=False)])
    booster.save_model(str(out / "lightgbm.txt"), num_iteration=booster.best_iteration)
    imp = sorted(zip(names, booster.feature_importance("gain")), key=lambda t: -t[1])
    json.dump({"features": names, "best_iteration": booster.best_iteration, "importance_gain": [[n, float(v)] for n, v in imp]},
              open(out / "lightgbm.json", "w"), indent=1)
    if progress:
        progress(f"  lightgbm: {booster.best_iteration} trees; top features {[n for n, _ in imp[:5]]}")
    return {"climatology": rate, "persistence": table.tolist(), "lightgbm_trees": booster.best_iteration}


def load_predictors(cfg: Config, run_dir=None, baselines_dir=None, layout=None, device="auto") -> dict[str, Predictor]:
    import lightgbm as lgb

    out: dict[str, Predictor] = {}
    b = Path(baselines_dir) if baselines_dir else cfg.work / "baselines"
    if (b / "climatology.json").exists():
        out["climatology"] = Climatology(json.load(open(b / "climatology.json"))["rate"])
    if (b / "persistence.json").exists() and cfg.features.past_lightning:
        d = json.load(open(b / "persistence.json"))
        out["persistence"] = Persistence(d["radius"], d["table"])
    if (b / "lightgbm.txt").exists():
        out["lightgbm"] = LGBM(lgb.Booster(model_file=str(b / "lightgbm.txt")), cfg, layout)
    if run_dir and (Path(run_dir) / "best.pt").exists():
        out["unet"] = CNN(Path(run_dir) / "best.pt", device)
    return out
