"""Labels on the cube's grid, with the timing rules that keep the future out of the inputs.

For FCI repeat cycle *t* (nominal start, the cube's time axis), the scan ends at **T = t + 10 min**:
that is the earliest moment a forecast from this scan could be issued, so everything is relative to T.

* ``past[t]``   flashes per pixel in (T − past_minutes, T]            → an *input* (known at T)
* ``future[t]`` 1 where a flash falls within ``radius_px`` in (T, T + lead_minutes] → the *target*
* ``past_ok[t]`` / ``future_ok[t]``: the LI products cover those windows completely. Where they don't,
  the target is unknown (255) and the slot is never used: a missing LI file is not "no lightning".

Flashes are binned per 10 minutes: bin k holds flashes with t0 + 10k < time <= t0 + 10(k + 1)
(t0 = cube start), so for slot i (T = t0 + 10(i + 1)) the past window is bins i − p + 1 … i and the
target window bins i + 1 … i + L. Input and target windows never share a bin (tested).
"""

from __future__ import annotations

import logging
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import zarr
from scipy.ndimage import maximum_filter

from .config import Config, utc
from .li import FlashStore, to_pixels

log = logging.getLogger("fcibolt.labels")
UNKNOWN = 255
CYCLE = timedelta(minutes=10)


def disk(radius: int) -> np.ndarray:
    r = int(radius)
    yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
    return (xx**2 + yy**2) <= r * r + 0.5


def dilate(a: np.ndarray, radius: int) -> np.ndarray:
    return a if radius <= 0 else maximum_filter(a, footprint=disk(radius), mode="constant", cval=0)


def windows(i: int, past_minutes: int, lead_minutes: int) -> tuple[range, range]:
    """Flash bins of the input (past) and target (future) windows of slot i."""
    p, lead = past_minutes // 10, lead_minutes // 10
    return range(i - p + 1, i + 1), range(i + 1, i + lead + 1)


class Labels:
    """``labels.zarr``: past (uint16 counts), future (uint8 0/1/255), past_ok, future_ok per cube slot."""

    def __init__(self, path, mode="r"):
        self.root = zarr.open_group(str(path), mode=mode)

    @classmethod
    def create(cls, path, cube, cfg: Config) -> "Labels":
        ds = cube.dataset("2km")
        h, w = ds.sizes["y"], ds.sizes["x"]
        root = zarr.open_group(str(path), mode="a")
        if "future" not in root:
            ck = (1, min(h, 512), min(w, 512))
            root.create_array("past", shape=(0, h, w), chunks=ck, dtype="uint16", fill_value=0, compressors=zarr.codecs.ZstdCodec(level=3))
            root.create_array("future", shape=(0, h, w), chunks=ck, dtype="uint8", fill_value=UNKNOWN, compressors=zarr.codecs.ZstdCodec(level=3))
            for n in ("past_ok", "future_ok"):
                root.create_array(n, shape=(0,), chunks=(4096,), dtype="uint8", fill_value=0)
            root.create_array("x", shape=(w,), dtype="float64")[:] = ds.x.values
            root.create_array("y", shape=(h,), dtype="float64")[:] = ds.y.values
            root.attrs.update({"cube": cube.url, "t0": cube.config.t0.isoformat(), "target": cfg.to_dict()["target"],
                               "description": "fcibolt labels: past = LI flashes in (T-past, T]; future = any flash within radius in (T, T+lead]; T = slot + 10 min"})
        else:
            if root.attrs["target"] != cfg.to_dict()["target"]:
                raise ValueError(f"{path} was built with target settings {root.attrs['target']}; delete it to rebuild with new settings")
        return cls(path, mode="r+")

    @property
    def t0(self) -> datetime:
        return datetime.fromisoformat(self.root.attrs["t0"])

    @property
    def nslots(self) -> int:
        return self.root["future"].shape[0]

    def ensure(self, n: int) -> None:
        if n > self.nslots:
            for k in ("past", "future", "past_ok", "future_ok"):
                a = self.root[k]
                a.resize((n,) + a.shape[1:])

    def ok(self, i: int, need_past: bool = True) -> bool:
        if i >= self.nslots:
            return False
        return bool(self.root["future_ok"][i]) and (not need_past or bool(self.root["past_ok"][i]))

    def future(self, i: int) -> np.ndarray:
        return self.root["future"][i]

    def past(self, i: int) -> np.ndarray:
        return self.root["past"][i]


def build(cfg: Config, cube, store: FlashStore, start, end, progress=print) -> dict:
    """Computes labels for the cube slots with nominal time in [start, end]."""
    tc = cfg.target
    lab = Labels.create(cfg.labels_path, cube, cfg)
    t0 = cube.config.t0
    if lab.t0 != t0:
        raise ValueError("labels and cube have different start times")
    ds = cube.dataset("2km")
    x, y = ds.x.values, ds.y.values
    h, w = len(y), len(x)
    geos = cube.geos()
    s, e = utc(start), utc(end)
    i0 = max(0, int((s - t0) / CYCLE + 0.999))
    i1 = int((e - t0) / CYCLE)
    lab.ensure(min(cube.nslots(), i1 + 1) if cube.nslots() else 0)
    i1 = min(i1, lab.nslots - 1)
    if i1 < i0:
        return {"slots": 0}
    p_bins, f_bins = tc.past_minutes // 10, tc.lead_minutes // 10
    k0, k1 = i0 - p_bins + 1, i1 + f_bins            # bins needed
    t_lo, t_hi = t0 + k0 * CYCLE, t0 + (k1 + 1) * CYCLE
    df = store.flashes(t_lo, t_hi, tc.min_confidence)
    r, c = to_pixels(df, geos, x, y)
    keep = r >= 0
    kb = (np.ceil(((df.time[keep] - pd.Timestamp(t0)).dt.total_seconds().values) / 600.0) - 1).astype(int)
    bins: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for k in np.unique(kb):
        m = kb == k
        bins[int(k)] = (r[keep][m], c[keep][m])
    cov = {k: store.covered(t0 + k * CYCLE, t0 + (k + 1) * CYCLE) for k in range(k0, k1 + 1)}
    n_pos = n_ok = 0
    for i in range(i0, i1 + 1):
        pw, fw = windows(i, tc.past_minutes, tc.lead_minutes)
        past_ok = all(cov[k] for k in pw)
        fut_ok = all(cov[k] for k in fw)
        past = np.zeros((h, w), "uint16")
        for k in pw:
            if k in bins:
                np.add.at(past, bins[k], 1)
        fut = np.zeros((h, w), "uint8")
        for k in fw:
            if k in bins:
                fut[bins[k]] = 1
        fut = dilate(fut, tc.radius_px)
        if not fut_ok:
            fut[:] = UNKNOWN
        lab.root["past"][i] = past
        lab.root["future"][i] = fut
        lab.root["past_ok"][i] = int(past_ok)
        lab.root["future_ok"][i] = int(fut_ok)
        n_ok += fut_ok
        n_pos += int(fut_ok and fut.any())
        if progress and (i - i0) % 144 == 143:
            progress(f"  labels up to {t0 + i * CYCLE:%Y-%m-%d %H:%M}")
    return {"slots": i1 - i0 + 1, "with_li": n_ok, "with_lightning": n_pos, "flashes": int(keep.sum())}
