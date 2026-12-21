"""Verification metrics from per-day histograms, so that confidence intervals can be computed by
resampling whole days (neighbouring pixels and scans are strongly correlated; days much less).

For each predictor and day we keep, over 1000 probability bins: the number of lightning / no-lightning
pixels, the sum of probabilities, and the Brier sums; plus the same for "initiation" pixels
(lightning with no flash nearby in the past window). Every score below is computed from these.
"""

from __future__ import annotations

import numpy as np

NB = 1000


class Acc:
    """Accumulator for one predictor: day -> arrays."""

    def __init__(self):
        self.days: dict[str, dict[str, np.ndarray]] = {}

    def add(self, day: str, p: np.ndarray, y: np.ndarray, init: np.ndarray | None, clim: float):
        d = self.days.setdefault(day, {"pos": np.zeros(NB), "neg": np.zeros(NB), "psum": np.zeros(NB), "init": np.zeros(NB),
                                       "bs": np.zeros(1), "bs_clim": np.zeros(1), "n": np.zeros(1), "scenes": np.zeros(1)})
        p = np.clip(p.ravel(), 0, 1)
        y = y.ravel().astype(bool)
        b = np.minimum((p * NB).astype(int), NB - 1)
        d["pos"] += np.bincount(b[y], minlength=NB)
        d["neg"] += np.bincount(b[~y], minlength=NB)
        d["psum"] += np.bincount(b, weights=p, minlength=NB)
        if init is not None:
            d["init"] += np.bincount(b[init.ravel().astype(bool)], minlength=NB)
        d["bs"] += float(((p - y) ** 2).sum())
        d["bs_clim"] += float(((clim - y) ** 2).sum())
        d["n"] += y.size
        d["scenes"] += 1

    def total(self, days=None) -> dict[str, np.ndarray]:
        keys = list(self.days) if days is None else days
        out = {k: np.zeros_like(v) for k, v in next(iter(self.days.values())).items()}
        for k in keys:
            for n, v in self.days[k].items():
                out[n] = out[n] + v
        return out

    def to_dict(self):
        return {d: {k: v.tolist() for k, v in a.items()} for d, a in self.days.items()}

    @classmethod
    def from_dict(cls, d):
        a = cls()
        a.days = {k: {n: np.asarray(v) for n, v in x.items()} for k, x in d.items()}
        return a


def scores(t: dict[str, np.ndarray], threshold: float) -> dict:
    pos, neg = t["pos"], t["neg"]
    P, N = pos.sum(), neg.sum()
    out = {"pixels": float(P + N), "base_rate": float(P / max(P + N, 1)), "brier": float(t["bs"][0] / max(t["n"][0], 1))}
    out["bss"] = float(1 - t["bs"][0] / t["bs_clim"][0]) if t["bs_clim"][0] > 0 else float("nan")
    # descending thresholds over bins
    tp = np.cumsum(pos[::-1])
    fp = np.cumsum(neg[::-1])
    rec = tp / max(P, 1)
    prec = np.where(tp + fp > 0, tp / np.maximum(tp + fp, 1), 1.0)
    out["ap"] = float(np.sum(np.diff(np.concatenate([[0], rec])) * prec)) if P else float("nan")
    fpr = fp / max(N, 1)
    out["auc"] = float(np.trapezoid(np.concatenate([[0], rec]), np.concatenate([[0], fpr]))) if P and N else float("nan")
    k = int(np.clip(round(threshold * NB), 0, NB - 1))
    TP, FP = pos[k:].sum(), neg[k:].sum()
    FN = P - TP
    out.update({"threshold": threshold, "pod": float(TP / max(P, 1)), "far": float(FP / max(TP + FP, 1)),
                "csi": float(TP / max(TP + FP + FN, 1)), "bias": float((TP + FP) / max(P, 1))})
    I = t["init"].sum()
    out["initiation_pixels"] = float(I)
    out["initiation_pod"] = float(t["init"][k:].sum() / I) if I else float("nan")
    return out


def best_threshold(t: dict[str, np.ndarray]) -> tuple[float, float]:
    """Threshold maximising CSI (chosen on validation, applied unchanged to test)."""
    pos, neg = t["pos"], t["neg"]
    P = pos.sum()
    tp = np.cumsum(pos[::-1])[::-1]
    fp = np.cumsum(neg[::-1])[::-1]
    csi = tp / np.maximum(tp + fp + (P - tp), 1)
    k = int(np.argmax(csi))
    return k / NB, float(csi[k])


def reliability(t: dict[str, np.ndarray], bins: int = 10) -> dict:
    g = NB // bins
    n = (t["pos"] + t["neg"]).reshape(bins, g).sum(1)
    obs = t["pos"].reshape(bins, g).sum(1)
    ps = t["psum"].reshape(bins, g).sum(1)
    return {"forecast": (ps / np.maximum(n, 1)).tolist(), "observed": (obs / np.maximum(n, 1)).tolist(), "count": n.tolist()}


def bootstrap(accs: dict[str, Acc], thresholds: dict[str, float], B: int = 1000, seed: int = 0, ref: str | None = None) -> dict:
    """95 % intervals of the scores by resampling days; and of the differences to ``ref`` (paired)."""
    rng = np.random.default_rng(seed)
    days = sorted(next(iter(accs.values())).days)
    keys = ("bss", "ap", "auc", "csi", "pod", "far", "initiation_pod")
    draws = {m: {k: [] for k in keys} for m in accs}
    diffs = {m: {k: [] for k in keys} for m in accs if ref and m != ref}
    for _ in range(B):
        pick = list(rng.choice(days, size=len(days), replace=True))
        s = {m: scores(a.total(pick), thresholds[m]) for m, a in accs.items()}
        for m in accs:
            for k in keys:
                draws[m][k].append(s[m][k])
            if ref and m != ref:
                for k in keys:
                    diffs[m][k].append(s[m][k] - s[ref][k])
    ci = lambda v: [float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))]  # noqa: E731
    out = {m: {k: ci(v) for k, v in d.items()} for m, d in draws.items()}
    out["_diff_vs_" + str(ref)] = {m: {k: ci(v) for k, v in d.items()} for m, d in diffs.items()}
    return out
