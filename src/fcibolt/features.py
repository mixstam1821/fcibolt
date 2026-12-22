"""Model inputs for one forecast time, read from an fcicube cube (and the labels' past lightning).

Per scan (frame) the inputs are brightness temperatures (K) of ``features.bt`` and, by day,
reflectances (%) of ``features.solar`` averaged from the 1 km grid onto the 2 km grid. Frames are
the current scan and the ``frames - 1`` previous ones (10 min apart): the change between scans is
where growing storms show. Then, once: cos(solar zenith) and log(1 + past flashes).

Values stay physical here; normalisation (from training statistics) is part of the model, so a saved
model carries it and cannot be fed differently scaled data by mistake.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from datetime import datetime, timedelta

import numpy as np

from fcicube.calibrate import brightness_temperature, reflectance

from .config import Config

CYCLE = timedelta(minutes=10)


def cos_sza(lon: np.ndarray, lat: np.ndarray, t: datetime) -> np.ndarray:
    """cos(solar zenith angle), NOAA approximation (good to ~0.1 deg)."""
    doy = t.timetuple().tm_yday
    hour = t.hour + t.minute / 60 + t.second / 3600
    g = 2 * np.pi / 365 * (doy - 1 + (hour - 12) / 24)
    decl = (0.006918 - 0.399912 * np.cos(g) + 0.070257 * np.sin(g) - 0.006758 * np.cos(2 * g) + 0.000907 * np.sin(2 * g)
            - 0.002697 * np.cos(3 * g) + 0.00148 * np.sin(3 * g))
    eqt = 229.18 * (0.000075 + 0.001868 * np.cos(g) - 0.032077 * np.sin(g) - 0.014615 * np.cos(2 * g) - 0.040849 * np.sin(2 * g))
    tst = hour * 60 + eqt + 4 * lon
    ha = np.radians(tst / 4 - 180)
    la = np.radians(lat)
    return np.sin(la) * np.sin(decl) + np.cos(la) * np.cos(decl) * np.cos(ha)


@dataclass
class Layout:
    """Names of the input channels, in order (saved with the model)."""

    names: list

    @classmethod
    def of(cls, cfg: Config) -> "Layout":
        f = cfg.features
        names = []
        for k in range(f.frames):
            tag = "t" if k == 0 else f"t-{10 * k}"
            names += [f"{c}@{tag}" for c in f.bt] + [f"{c}@{tag}" for c in f.solar]
        for lag in f.trends:
            names += [f"d_{c}_{lag}min" for c in f.bt]
        if f.sun:
            names.append("cos_sza")
        if f.past_lightning:
            names.append(f"past_flashes_{cfg.target.past_minutes}min")
            if f.past_near_px:
                names.append(f"past_near_{f.past_near_px}px")
        return cls(names)

    def __len__(self):
        return len(self.names)


class FeatureReader:
    """Builds the (C, H, W) input array of a slot; caches the per-scan part (each scan is used by
    ``frames`` consecutive forecasts)."""

    def __init__(self, cfg: Config, cube, labels=None, cache: int = 12):
        self.cfg = cfg
        self.cube = cube
        self.labels = labels
        self.ir = cube.dataset("2km")
        self.vis = cube.dataset("1km") if cfg.features.solar else None
        self.avail = self.ir.available.values.astype(bool)
        self.t0 = cube.config.t0
        self.h, self.w = self.ir.sizes["y"], self.ir.sizes["x"]
        missing = [c for c in cfg.features.bt if c not in self.ir]
        if missing:
            raise ValueError(f"the cube has no {missing} on its 2 km grid; ingest them or change features.bt")
        if self.vis is not None:
            missing = [c for c in cfg.features.solar if c not in self.vis]
            if missing:
                raise ValueError(f"the cube has no {missing} on its 1 km grid; ingest them or set features.solar = []")
            self._align_1km()
        xx, yy = np.meshgrid(self.ir.x.values, self.ir.y.values)
        self.lon, self.lat = cube.geos().scan_to_lonlat(xx, yy)
        self._cache: OrderedDict[int, np.ndarray] = OrderedDict()
        self._size = cache
        self.layout = Layout.of(cfg)

    def _align_1km(self):
        x2, y2 = self.ir.x.values, self.ir.y.values
        x1, y1 = self.vis.x.values, self.vis.y.values
        dx2, dy2 = x2[1] - x2[0], y2[1] - y2[0]
        dx1, dy1 = x1[1] - x1[0], y1[1] - y1[0]
        c = np.round((x2 - dx2 / 4 - x1[0]) / dx1).astype(int)
        r = np.round((y2 - dy2 / 4 - y1[0]) / dy1).astype(int)
        self._c1 = np.clip(c, 0, len(x1) - 2)
        self._r1 = np.clip(r, 0, len(y1) - 2)
        self._ok1 = ((c >= 0) & (c < len(x1) - 1))[None, :] & ((r >= 0) & (r < len(y1) - 1))[:, None]

    def time(self, i: int) -> datetime:
        return self.t0 + i * CYCLE

    def ready(self, i: int) -> bool:
        """All scans needed by slot i are in the cube."""
        f = self.cfg.features.frames
        return i - f + 1 >= 0 and i < len(self.avail) and bool(self.avail[i - f + 1:i + 1].all())

    def scan(self, i: int) -> np.ndarray:
        """Per-scan inputs of slot i: (len(bt) + len(solar), H, W) float32."""
        if i in self._cache:
            self._cache.move_to_end(i)
            return self._cache[i]
        f = self.cfg.features
        one = self.ir.isel(time=i)
        planes = [brightness_temperature(one, c).values.astype("float32") for c in f.bt]
        if f.solar:
            onev = self.vis.isel(time=i)
            day = cos_sza(self.lon, self.lat, self.time(i) + timedelta(minutes=5)) > 0.05
            for c in f.solar:
                r1 = reflectance(onev, c).values.astype("float32")
                r, cc = self._r1[:, None], self._c1[None, :]
                v = 0.25 * (r1[r, cc] + r1[r + 1, cc] + r1[r, cc + 1] + r1[r + 1, cc + 1])
                planes.append(np.where(self._ok1 & day & np.isfinite(v), v, 0.0).astype("float32"))
        a = np.stack(planes)
        for p in a:                      # rare NaN (missing pixels): the scene's median, not a fake 0 K
            bad = ~np.isfinite(p)
            if bad.any():
                p[bad] = np.nanmedian(p) if (~bad).any() else 0.0
        self._cache[i] = a
        if len(self._cache) > self._size:
            self._cache.popitem(last=False)
        return a

    def inputs(self, i: int) -> np.ndarray:
        """(C, H, W) float32 inputs of the forecast from slot i (issued at T = slot + 10 min)."""
        if not self.ready(i):
            raise KeyError(f"slot {i} ({self.time(i):%Y-%m-%d %H:%M}): scans missing in the cube")
        f = self.cfg.features
        parts = [self.scan(i - k) for k in range(f.frames)]
        nb = len(f.bt)
        for lag in f.trends:
            parts.append(parts[0][:nb] - parts[lag // 10][:nb])
        if f.sun:
            parts.append(cos_sza(self.lon, self.lat, self.time(i) + timedelta(minutes=5)).astype("float32")[None])
        if f.past_lightning:
            if self.labels is None or i >= self.labels.nslots or not self.labels.root["past_ok"][i]:
                raise KeyError(f"slot {i}: no LI data for the past-lightning input")
            past = self.labels.past(i)
            parts.append(np.log1p(past.astype("float32"))[None])
            if f.past_near_px:
                from .labels import dilate

                parts.append(dilate((past > 0).astype("uint8"), f.past_near_px).astype("float32")[None])
        return np.nan_to_num(np.concatenate(parts), nan=0.0)
