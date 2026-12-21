"""A synthetic world to test the whole system end to end, without any download.

It writes the same two things the real system uses, in the same formats:

* an **fcicube cube** (FCI brightness temperatures as packed radiances on the real 2 km FCI grid
  over the chosen area), written through fcicube's own API, and
* **LI Lightning Flashes products** (``...LI-2-LFL...BODY...nc`` files with ``latitude``,
  ``longitude``, ``flash_time`` in seconds since 2000-01-01 and ``flash_filter_confidence``).

The weather is invented but built so that the problem is *learnable and not trivial*:

* **thunderstorms** grow, their tops cool, and lightning starts 5–20 min after the top passes 236 K,
  so a model that watches the cooling can warn before the first flash (persistence cannot);
* **failed storms** cool more slowly and stop at 238–250 K: no lightning — a "cold cloud" rule
  raises false alarms on them;
* **cirrus** sheets are cold (228–242 K) but thin (large 10.5 − 12.3 µm difference) and never flash;
* a little **random lightning** that nothing can predict, LI products that are **missing** now and
  then (labels must treat those periods as unknown), day-to-day changes of wind and activity.

Synthetic success proves the plumbing, the timing rules and the evaluation — not skill on real
weather. Only the real-data evaluation does that.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

from fcicube import create_cube
from fcicube.geos import Geos
from fcicube.grid import DiscGrid
from fcicube.testing import BT_A, BT_B, C1, C2, EXTENT, WAVENUMBER, bt_to_rad

CHANNELS = ["ir_38", "wv_63", "wv_73", "ir_87", "ir_105", "ir_123"]
LI_EPOCH = datetime(2000, 1, 1, tzinfo=timezone.utc)


def smoothstep(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3 - 2 * x)


@dataclass
class Storm:
    kind: str           # "thunder", "failed", "cirrus"
    born: float         # minutes since the day's simulation start
    r0: float           # row, col at birth (pixels)
    c0: float
    tmin: float         # coldest top (K)
    grow: float         # minutes to reach tmin
    mature: float       # minutes at tmin
    decay: float
    rmax: float         # final radius (pixels)
    rate: float         # peak flash rate (per minute), thunderstorms only
    lag: float          # minutes from crossing 236 K to the first flash
    drift: float        # speed factor relative to the day's wind

    def life(self):
        return self.grow + self.mature + self.decay

    def top(self, tau):
        """Coldest top temperature at age tau (minutes)."""
        g = smoothstep(tau / self.grow)
        warm = smoothstep((tau - self.grow - self.mature) / self.decay)
        return 282.0 - (282.0 - self.tmin) * g + (282.0 - self.tmin) * 0.6 * warm

    def radius(self, tau):
        return 2.5 + (self.rmax - 2.5) * smoothstep(tau / (self.grow + 0.6 * self.mature))

    def crossing(self):
        """Age at which the top first reaches 236 K (None if never)."""
        if self.tmin >= 236.0:
            return None
        taus = np.linspace(0, self.grow, 400)
        k = np.argmax(self.top(taus) <= 236.0)
        return float(taus[k])

    def flash_rate(self, tau):
        if self.kind != "thunder":
            return 0.0
        tc = self.crossing()
        if tc is None or tau < tc + self.lag:
            return 0.0
        depth = np.clip((236.0 - self.top(tau)) / 18.0, 0, 1)
        fade = 1.0 - smoothstep((tau - self.grow - self.mature - 15) / 25.0)
        return self.rate * depth * fade


def _storms(rng, minutes, h, w, activity):
    out = []
    n = rng.poisson(activity * minutes / 60.0)
    for _ in range(n):
        u = rng.random()
        kind = "thunder" if u < 0.55 else ("failed" if u < 0.85 else "cirrus")
        born = rng.uniform(-120, minutes)
        r0, c0 = rng.uniform(-0.2 * h, 1.2 * h), rng.uniform(-0.2 * w, 1.2 * w)
        if kind == "thunder":
            s = Storm(kind, born, r0, c0, rng.uniform(203, 228), rng.uniform(30, 60), rng.uniform(30, 80), 60.0,
                      rng.uniform(7, 14), rng.uniform(1.5, 8.0), rng.uniform(5, 20), rng.uniform(0.8, 1.2))
        elif kind == "failed":
            s = Storm(kind, born, r0, c0, rng.uniform(238, 252), rng.uniform(45, 90), rng.uniform(20, 50), 50.0,
                      rng.uniform(5, 10), 0.0, 0.0, rng.uniform(0.8, 1.2))
        else:
            s = Storm(kind, born, r0, c0, rng.uniform(228, 242), 30.0, rng.uniform(120, 300), 60.0,
                      rng.uniform(16, 32), 0.0, 0.0, rng.uniform(1.3, 1.8))
        out.append(s)
    return out


def _scene(storms, t_min, wind, base, rng, h, w):
    """Brightness temperatures of every channel at time t_min (minutes since the day's start)."""
    rr, cc = np.mgrid[0:h, 0:w].astype("float32")
    bt = base.copy()
    f_any = np.zeros((h, w), "float32")
    sw = np.full((h, w), 0.9, "float32")       # 10.5 - 12.3 um difference
    wvd = np.zeros((h, w), "float32")          # 6.3 - 10.5 difference over high cloud
    for s in storms:
        tau = t_min - s.born
        if tau < 0 or tau > s.life():
            continue
        r = s.r0 + wind[0] * s.drift * tau / 10.0
        c = s.c0 + wind[1] * s.drift * tau / 10.0
        rad = s.radius(tau)
        sl_r = slice(max(0, int(r - 3 * rad)), min(h, int(r + 3 * rad) + 1))
        sl_c = slice(max(0, int(c - 3 * rad)), min(w, int(c + 3 * rad) + 1))
        if sl_r.start >= sl_r.stop or sl_c.start >= sl_c.stop:
            continue
        d2 = (rr[sl_r, sl_c] - r) ** 2 + (cc[sl_r, sl_c] - c) ** 2
        f = np.exp(-d2 / (2 * (rad / 1.4) ** 2)).astype("float32")
        top = s.top(tau)
        if s.kind == "cirrus":
            f = f * 0.85
        cloud_bt = bt[sl_r, sl_c] - (bt[sl_r, sl_c] - top) * f ** 0.7
        bt[sl_r, sl_c] = np.minimum(bt[sl_r, sl_c], cloud_bt)
        f_any[sl_r, sl_c] = np.maximum(f_any[sl_r, sl_c], f)
        if s.kind == "cirrus":
            sw[sl_r, sl_c] = np.maximum(sw[sl_r, sl_c], 0.9 + 4.0 * f)
            wvd[sl_r, sl_c] = np.minimum(wvd[sl_r, sl_c], -7.0 * f)
        else:
            edge = 4 * f * (1 - f)
            sw[sl_r, sl_c] = np.where(f > 0.05, np.maximum(0.3, 0.9 * (1 - f) + 2.2 * edge * (top < 245)), sw[sl_r, sl_c])
            over = 2.5 * f * (top < 218)
            wvd[sl_r, sl_c] = np.where(f > 0.3, np.maximum(wvd[sl_r, sl_c], over - 1.0 * (1 - f)), wvd[sl_r, sl_c])
    noise = lambda: rng.normal(0, 0.25, (h, w)).astype("float32")  # noqa: E731
    g = np.clip((252.0 - bt) / 25.0, 0, 1)
    out = {
        "ir_105": bt + noise(),
        "ir_123": bt - sw + noise(),
        "ir_87": bt - 1.0 - 1.2 * (1 - f_any) + noise(),
        "wv_63": (238.0 * (1 - g) + (bt + wvd) * g + noise()),
        "wv_73": (253.0 * (1 - g) + (bt + 0.5 + wvd * 0.5) * g + noise()),
        "ir_38": bt + 1.5 * (1 - f_any) + noise(),
    }
    out["wv_63"] = np.minimum(out["wv_63"], out["ir_105"] + 4.0)
    return out


def _li_name(start, end, cycle):
    f = "%Y%m%d%H%M%S"
    created = end + timedelta(seconds=40)
    return (f"W_XX-EUMETSAT-Darmstadt,IMG+SAT,MTI1+LI-2-LFL--FD--CHK-BODY--ARC-NC4E_C_EUMT_{created:{f}}_L2PF_OPE_"
            f"{start:{f}}_{end:{f}}_N__O_{cycle:04d}_0001.nc")


def write_lfl(path, times, lat, lon, conf):
    """An LFL-like BODY file (the variables fcibolt reads, with the real names and time encoding)."""
    import xarray as xr

    secs = np.array([(t - LI_EPOCH).total_seconds() for t in times], "float64")
    ds = xr.Dataset({
        "latitude": ("flashes", np.asarray(lat, "float32"), {"units": "degrees_north"}),
        "longitude": ("flashes", np.asarray(lon, "float32"), {"units": "degrees_east"}),
        "flash_time": ("flashes", secs, {"units": "seconds since 2000-01-01 00:00:00.0", "long_name": "UTC time of the first group of the flash"}),
        "flash_filter_confidence": ("flashes", np.asarray(conf, "float32")),
    }, attrs={"title": "synthetic MTG LI L2 Lightning Flashes (fcibolt)"})
    ds.to_netcdf(path, engine="h5netcdf", encoding={"flash_time": {"dtype": "float64"}})


def make_world(out_dir, start_day="2026-06-01", days: int = 24, hours=(9, 21), bbox=(20.0, 36.0, 26.0, 41.0),
               seed: int = 7, li_missing: float = 0.01, chunk: int = 128, progress=print) -> dict:
    """Writes ``<out>/cube.zarr`` (fcicube) and ``<out>/li/*.nc`` (LFL products)."""
    out = Path(out_dir)
    (out / "li").mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    day0 = datetime.fromisoformat(start_day).replace(tzinfo=timezone.utc)
    cube = create_cube(str(out / "cube.zarr"), bbox=bbox, channels=CHANNELS, start=day0, chunk=chunk, shard=4 * chunk)
    geos = Geos()
    n = 5568
    step = 2 * EXTENT / n
    grid = DiscGrid(x0=-EXTENT + step / 2, dx=step, ncols=n, y0=-EXTENT + step / 2, dy=step, nrows=n)
    win = grid.window(geos.scan_window(bbox))
    meta = {}
    for ch in CHANNELS:
        scale = float(bt_to_rad(340.0, ch) / 4095.0)
        meta[ch] = {"scale": scale, "offset": -0.5 * scale, "valid_range": (0, 4095),
                    "coeffs": {"wavenumber": WAVENUMBER[ch], "a": BT_A[ch], "b": BT_B[ch], "c1": C1, "c2": C2}}
    cube.init_group("2km", win, geos, meta)
    h, w = win.shape
    xs, ys = win.x(), win.y()
    dxs, dys = xs[1] - xs[0], ys[1] - ys[0]

    def to_lonlat(r, c):
        return geos.scan_to_lonlat(xs[0] + dxs * np.asarray(c), ys[0] + dys * np.asarray(r))

    # a fixed land/sea-like surface pattern
    rr, cc = np.mgrid[0:h, 0:w]
    land = (np.sin(rr / 23.0) + np.cos(cc / 31.0) + 0.5 * np.sin((rr + cc) / 11.0)) > 0.4
    n_flashes = n_li = n_missing = 0
    sim_start_h, sim_end_h = hours[0] - 2, hours[1] + 2
    for d in range(days):
        day = day0 + timedelta(days=d)
        t_sim0 = day + timedelta(hours=sim_start_h)
        minutes = (sim_end_h - sim_start_h) * 60
        speed, angle = rng.uniform(0.4, 2.2), rng.uniform(0, 2 * np.pi)
        wind = (speed * np.sin(angle), speed * np.cos(angle))           # pixels per 10 min (rows, cols)
        activity = rng.choice([0.5, 2.5, 6.0, 11.0], p=[0.25, 0.3, 0.3, 0.15])   # storms per hour over the area
        storms = _storms(rng, minutes, h, w, activity)
        # flashes, minute by minute
        ft, fr, fc = [], [], []
        for s in storms:
            for m in range(int(max(0, s.born)), int(min(minutes, s.born + s.life()))):
                lam = s.flash_rate(m + 0.5 - s.born)
                k = rng.poisson(lam) if lam > 0 else 0
                if k:
                    tau = m + 0.5 - s.born
                    r = s.r0 + wind[0] * s.drift * tau / 10.0
                    c = s.c0 + wind[1] * s.drift * tau / 10.0
                    sig = 0.35 * s.radius(tau)
                    fr += list(r + rng.normal(0, sig, k))
                    fc += list(c + rng.normal(0, sig, k))
                    ft += list(m + rng.random(k))
        k = rng.poisson(0.03 * minutes)                                   # unpredictable stray lightning
        fr += list(rng.uniform(0, h, k)); fc += list(rng.uniform(0, w, k)); ft += list(rng.uniform(0, minutes, k))
        ft, fr, fc = np.array(ft), np.array(fr), np.array(fc)
        inside = (fr >= 0) & (fr < h) & (fc >= 0) & (fc < w)
        ft, fr, fc = ft[inside], fr[inside], fc[inside]
        lon, lat = to_lonlat(fr, fc)
        # LI products, 10 min each, over the whole simulated period
        for k10 in range(minutes // 10):
            s0 = t_sim0 + timedelta(minutes=10 * k10)
            if rng.random() < li_missing:
                n_missing += 1
                continue
            m = (ft >= 10 * k10) & (ft < 10 * k10 + 10)
            times = [t_sim0 + timedelta(minutes=float(v)) for v in ft[m]]
            write_lfl(out / "li" / _li_name(s0, s0 + timedelta(minutes=10), (s0.hour * 6 + s0.minute // 10) + 1),
                      times, lat[m], lon[m], rng.uniform(0.6, 1.0, int(m.sum())))
            n_li += 1
            n_flashes += int(m.sum())
        # FCI scans: slot t shows the scene at about t + 6 min (when FCI scans these latitudes)
        base = (291.0 + 4.0 * land - 1.5 * rng.random()).astype("float32")
        first = int((day + timedelta(hours=hours[0]) - day0) / timedelta(minutes=10))
        last = int((day + timedelta(hours=hours[1]) - day0) / timedelta(minutes=10))
        cube.ensure_slots(last + 1)
        for slot in range(first, last + 1):
            t = day0 + slot * timedelta(minutes=10)
            tm = (t - t_sim0).total_seconds() / 60 + 6.0
            diurnal = 3.0 * np.sin(np.pi * (t.hour + t.minute / 60 - 6) / 14)
            bts = _scene(storms, tm, wind, base + diurnal * land, rng, h, w)
            for ch in CHANNELS:
                m = meta[ch]
                rad = bt_to_rad(np.clip(bts[ch], 180, 335), ch)
                cube.write_channel("2km", slot, ch, np.clip(np.round((rad - m["offset"]) / m["scale"]), 0, 4095).astype("uint16"))
            cube.write_record(slot, {"slot": slot, "time": t.isoformat(), "product": "synthetic", "chunks_total": 40,
                                     "chunks_downloaded": 0, "chunks_used": 0, "bytes_downloaded": 0, "seconds": 0})
            cube.commit_slot("2km", slot, 1.0, t, t + timedelta(minutes=10))
        if progress:
            progress(f"  {day:%Y-%m-%d}: {sum(s.kind == 'thunder' for s in storms)} thunderstorms, wind {speed:.1f} px/10 min, {inside.sum()} flashes")
    return {"cube": str(out / "cube.zarr"), "li": str(out / "li"), "shape": [h, w], "li_products": n_li,
            "li_missing": n_missing, "flashes": n_flashes, "bbox": list(bbox)}
