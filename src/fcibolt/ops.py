"""Running fcibolt as a service: warning polygons, alerts for places, the web viewer's files, and
the live loop that ties them together (``fcibolt live``).

Every forecast produces:

* ``warnings_<time>.geojson`` — areas where P >= threshold, as lon/lat polygons (RFC 7946) with
  max/mean probability, area, validity;
* a map overlay (PNG on a regular lon/lat grid) and an entry in ``latest.json`` for the viewer;
* alert state changes for configured sites (warning / all clear), sent to log, webhook, Telegram
  or e-mail;
* a row in ``ops_log.csv``: scan end, data arrival, forecast issue time (latency).
"""

from __future__ import annotations

import csv
import json
import logging
import math
import os
import signal
import smtplib
import time
import urllib.parse
import urllib.request
from datetime import datetime, timedelta, timezone
from email.message import EmailMessage
from pathlib import Path

import numpy as np

from .config import Config

log = logging.getLogger("fcibolt.ops")
CYCLE = timedelta(minutes=10)
R_EARTH = 6371.0088


def now_utc() -> datetime:
    return datetime.now(timezone.utc)


def haversine_km(lon1, lat1, lon2, lat2):
    p1, p2 = np.radians(lat1), np.radians(lat2)
    a = np.sin((p2 - p1) / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(np.radians(lon2 - lon1) / 2) ** 2
    return 2 * R_EARTH * np.arcsin(np.sqrt(a))


class Grid:
    """Lon/lat of the cube's 2 km pixels, pixel areas, and the scan-angle geometry."""

    def __init__(self, cube):
        ds = cube.dataset("2km")
        self.geos = cube.geos()
        self.x, self.y = ds.x.values, ds.y.values
        self.dx, self.dy = self.x[1] - self.x[0], self.y[1] - self.y[0]
        xx, yy = np.meshgrid(self.x, self.y)
        self.lon, self.lat = self.geos.scan_to_lonlat(xx, yy)
        # pixel size from the neighbours (km)
        ew = haversine_km(self.lon[:, :-1], self.lat[:, :-1], self.lon[:, 1:], self.lat[:, 1:])
        ns = haversine_km(self.lon[:-1, :], self.lat[:-1, :], self.lon[1:, :], self.lat[1:, :])
        ew = np.concatenate([ew, ew[:, -1:]], 1)
        ns = np.concatenate([ns, ns[-1:, :]], 0)
        self.area_km2 = np.nan_to_num(ew * ns)
        ok = np.isfinite(self.lon)
        self.bbox = (float(self.lon[ok].min()), float(self.lat[ok].min()), float(self.lon[ok].max()), float(self.lat[ok].max()))

    def corner_lonlat(self, cols, rows):
        """lon/lat of pixel corners given in pixel-edge coordinates (pixel (r, c) spans [c, c+1] x [r, r+1])."""
        sx = self.x[0] + self.dx * (np.asarray(cols, float) - 0.5)
        sy = self.y[0] + self.dy * (np.asarray(rows, float) - 0.5)
        return self.geos.scan_to_lonlat(sx, sy)

    def sample_lonlat(self, lon, lat):
        """Row/col of the pixel containing each lon/lat (-1 outside)."""
        sx, sy = self.geos.lonlat_to_scan(lon, lat)
        c = np.round((sx - self.x[0]) / self.dx)
        r = np.round((sy - self.y[0]) / self.dy)
        ok = np.isfinite(c) & np.isfinite(r) & (c >= 0) & (c < len(self.x)) & (r >= 0) & (r < len(self.y))
        return np.where(ok, r, -1).astype(int), np.where(ok, c, -1).astype(int)


# ----------------------------------------------------------------------------------------- polygons
def warning_polygons(p: np.ndarray, grid: Grid, threshold: float, min_area_px: int = 4, props: dict | None = None) -> dict:
    """GeoJSON FeatureCollection of the areas with probability >= threshold (8-connected regions)."""
    from rasterio import features
    from rasterio.transform import Affine
    from scipy.ndimage import label

    mask = np.isfinite(p) & (p >= threshold)
    lab, n = label(mask, structure=np.ones((3, 3), int))
    feats = []
    for k in range(1, n + 1):
        mk = lab == k
        npx = int(mk.sum())
        if npx < min_area_px:
            continue
        geoms = [g for g, v in features.shapes(mk.astype("uint8"), mask=mk, connectivity=8, transform=Affine.identity()) if v == 1]
        for g in geoms:
            rings = []
            for ring in g["coordinates"]:
                a = np.asarray(ring, float)
                lon, lat = grid.corner_lonlat(a[:, 0], a[:, 1])
                if not (np.isfinite(lon).all() and np.isfinite(lat).all()):
                    continue
                rings.append([[round(float(o), 5), round(float(t), 5)] for o, t in zip(lon, lat)])
            if not rings:
                continue
            rr, cc = np.nonzero(mk)
            j = int(np.argmax(p[mk]))
            feats.append({"type": "Feature", "geometry": {"type": "Polygon", "coordinates": rings},
                          "properties": {"id": len(feats) + 1, "max_probability": round(float(p[mk].max()), 3),
                                         "mean_probability": round(float(p[mk].mean()), 3), "pixels": npx,
                                         "area_km2": round(float(grid.area_km2[mk].sum()), 1),
                                         "peak_lon": round(float(grid.lon[rr[j], cc[j]]), 4), "peak_lat": round(float(grid.lat[rr[j], cc[j]]), 4),
                                         **(props or {})}})
    return {"type": "FeatureCollection", "features": feats, "properties": {"threshold": threshold, **(props or {})}}


# ----------------------------------------------------------------------------------------- alerts
class Notifier:
    def __init__(self, cfg: Config):
        self.a = cfg.alerts
        self.logfile = cfg.work / "alerts.log"

    def send(self, channels, subject: str, text: str, payload: dict) -> dict:
        done = {}
        for ch in channels:
            try:
                getattr(self, f"_{ch}")(subject, text, payload)
                done[ch] = "ok"
            except Exception as e:  # noqa: BLE001  (an alert channel must never stop the service)
                done[ch] = f"failed: {e}"
                log.warning("alert via %s failed: %s", ch, e)
        return done

    def _log(self, subject, text, payload):
        self.logfile.parent.mkdir(parents=True, exist_ok=True)
        with open(self.logfile, "a") as f:
            f.write(json.dumps({"logged": now_utc().isoformat(timespec="seconds"), "subject": subject, **payload}, default=str) + "\n")

    def _webhook(self, subject, text, payload):
        if not self.a.webhook_url:
            raise ValueError("alerts.webhook_url not set")
        req = urllib.request.Request(self.a.webhook_url, data=json.dumps({"subject": subject, "text": text, **payload}, default=str).encode(),
                                     headers={"Content-Type": "application/json"}, method="POST")
        with urllib.request.urlopen(req, timeout=10) as r:
            if r.status >= 300:
                raise RuntimeError(f"HTTP {r.status}")

    def _telegram(self, subject, text, payload):
        if not (self.a.telegram_token and self.a.telegram_chat_id):
            raise ValueError("alerts.telegram_token / telegram_chat_id not set")
        data = urllib.parse.urlencode({"chat_id": self.a.telegram_chat_id, "text": f"{subject}\n{text}"}).encode()
        with urllib.request.urlopen(f"https://api.telegram.org/bot{self.a.telegram_token}/sendMessage", data=data, timeout=10) as r:
            if r.status >= 300:
                raise RuntimeError(f"HTTP {r.status}")

    def _email(self, subject, text, payload):
        a = self.a
        if not (a.smtp_host and a.email_to):
            raise ValueError("alerts.smtp_host / email_to not set")
        m = EmailMessage()
        m["Subject"], m["From"], m["To"] = subject, a.email_from or a.smtp_user, a.email_to
        m.set_content(text)
        with smtplib.SMTP(a.smtp_host, int(a.smtp_port), timeout=20) as s:
            s.starttls()
            if a.smtp_user:
                s.login(a.smtp_user, a.smtp_password)
            s.send_message(m)


class Alerts:
    """Warning / all-clear state per site, persisted in ``work/alerts_state.json``."""

    def __init__(self, cfg: Config, grid: Grid, threshold: float, notifier: Notifier | None = None):
        self.cfg, self.grid, self.th = cfg, grid, threshold
        self.notifier = notifier or Notifier(cfg)
        self.path = cfg.work / "alerts_state.json"
        self.state = json.loads(self.path.read_text()) if self.path.exists() else {}
        self.masks = {}
        for s in cfg.alerts.sites:
            d = haversine_km(grid.lon, grid.lat, float(s["lon"]), float(s["lat"]))
            m = np.nan_to_num(d, nan=1e9) <= float(s.get("radius_km", 10))
            if not m.any():
                log.warning("site %s is outside the area", s["name"])
            self.masks[s["name"]] = m

    def update(self, p: np.ndarray, issued_from: datetime, valid: tuple[datetime, datetime], observed=None) -> list[dict]:
        """``observed``: (lon, lat) arrays of LI flashes in the last ``observed_minutes``."""
        events = []
        for s in self.cfg.alerts.sites:
            name = s["name"]
            m = self.masks[name]
            th = float(s.get("threshold") or 0) or self.th
            prob = float(p[m].max()) if m.any() else 0.0
            n_obs = 0
            if observed is not None and len(observed[0]):
                n_obs = int((haversine_km(observed[0], observed[1], float(s["lon"]), float(s["lat"])) <= float(s.get("radius_km", 10))).sum())
            st = self.state.get(name, {"state": "clear", "below": 0, "since": None})
            hot = prob >= th or n_obs > 0
            change = None
            if hot:
                st["below"] = 0
                if st["state"] != "warning":
                    st.update(state="warning", since=issued_from.isoformat())
                    change = "warning"
            else:
                st["below"] = st.get("below", 0) + 1
                if st["state"] == "warning" and st["below"] >= self.cfg.alerts.clear_after:
                    st.update(state="clear", since=issued_from.isoformat())
                    change = "clear"
            st.update(probability=round(prob, 3), threshold=th, observed_flashes=n_obs, updated=issued_from.isoformat())
            self.state[name] = st
            if change:
                v0, v1 = valid
                if change == "warning":
                    subject = f"⚡ Lightning risk: {name}"
                    text = (f"Probability of lightning within {s.get('radius_km', 10)} km: {prob:.0%} (threshold {th:.0%}) "
                            f"for {v0:%H:%M}–{v1:%H:%M} UTC." + (f" LI detected {n_obs} flashes nearby in the last "
                                                                f"{self.cfg.alerts.observed_minutes} min." if n_obs else ""))
                else:
                    subject = f"✅ All clear: {name}"
                    text = (f"No lightning risk above {th:.0%} for {self.cfg.alerts.clear_after} consecutive forecasts "
                            f"(last {prob:.0%}, {v0:%H:%M} UTC).")
                payload = {"site": name, "state": change, "probability": prob, "threshold": th, "observed_flashes": n_obs,
                           "valid_from": v0.isoformat(), "valid_to": v1.isoformat(), "lon": s["lon"], "lat": s["lat"]}
                res = self.notifier.send(s.get("notify", ["log"]), subject, text, payload)
                events.append({**payload, "subject": subject, "text": text, "delivered": res})
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self.state, indent=1))
        return events


# ----------------------------------------------------------------------------------------- web
class Web:
    """Files of the viewer: frames (overlay PNG + warnings GeoJSON) and ``latest.json``."""

    def __init__(self, cfg: Config, grid: Grid):
        self.cfg, self.grid = cfg, grid
        self.dir = cfg.web_path
        (self.dir / "frames").mkdir(parents=True, exist_ok=True)
        res = cfg.ops.web_resolution
        w, s, e, n = grid.bbox
        self.lons = np.arange(w + res / 2, e, res)
        self.lats = np.arange(n - res / 2, s, -res)          # north -> south (image rows)
        lo, la = np.meshgrid(self.lons, self.lats)
        self.rr, self.cc = grid.sample_lonlat(lo, la)
        self.bounds = [[float(self.lats[-1] - res / 2), float(self.lons[0] - res / 2)], [float(self.lats[0] + res / 2), float(self.lons[-1] + res / 2)]]
        from .web_assets import INDEX_HTML

        (self.dir / "index.html").write_text(INDEX_HTML)

    def regrid(self, p: np.ndarray) -> np.ndarray:
        out = np.full(self.rr.shape, np.nan, "float32")
        ok = self.rr >= 0
        out[ok] = p[self.rr[ok], self.cc[ok]]
        return out

    def add(self, t: datetime, p: np.ndarray, geo: dict, meta: dict, status: dict, sites: dict) -> dict:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        q = self.regrid(p)
        rgba = plt.get_cmap("plasma")(np.nan_to_num(q))
        rgba[..., 3] = np.where(np.isfinite(q), np.clip((q - 0.05) / 0.25, 0, 1) * 0.8, 0)
        tag = f"{t:%Y%m%d_%H%M}"
        plt.imsave(self.dir / "frames" / f"prob_{tag}.png", rgba)
        (self.dir / "frames" / f"warn_{tag}.geojson").write_text(json.dumps(geo))
        idx_path = self.dir / "latest.json"
        idx = json.loads(idx_path.read_text()) if idx_path.exists() else {"frames": []}
        frames = [f for f in idx.get("frames", []) if f["tag"] != tag] + [{"tag": tag, "png": f"frames/prob_{tag}.png", "geojson": f"frames/warn_{tag}.geojson", **meta}]
        frames.sort(key=lambda f: f["tag"])
        for old in frames[:-self.cfg.ops.keep_frames]:
            for k in ("png", "geojson"):
                (self.dir / old[k]).unlink(missing_ok=True)
        frames = frames[-self.cfg.ops.keep_frames:]
        idx = {"frames": frames, "bounds": self.bounds, "bbox": self.grid.bbox, "status": status,
               "sites": [{"name": s["name"], "lon": s["lon"], "lat": s["lat"], "radius_km": s.get("radius_km", 10), **sites.get(s["name"], {})}
                         for s in self.cfg.alerts.sites],
               "stale_minutes": self.cfg.ops.stale_minutes, "updated": now_utc().isoformat(timespec="seconds")}
        idx_path.write_text(json.dumps(idx, indent=1, default=str))
        return idx

    def status(self, status: dict) -> None:
        idx_path = self.dir / "latest.json"
        idx = json.loads(idx_path.read_text()) if idx_path.exists() else {"frames": [], "bounds": self.bounds, "sites": []}
        idx["status"] = status
        idx["stale_minutes"] = self.cfg.ops.stale_minutes
        idx_path.write_text(json.dumps(idx, indent=1, default=str))


# ----------------------------------------------------------------------------------------- one forecast, published
def publish(cfg: Config, cube, run_dir, slot: int, flash_store=None, model="auto", notifier=None, progress=print) -> dict:
    """Forecast from one scan and publish it everywhere (store, polygons, viewer, alerts, ops log)."""
    from .evaluate import Calibration
    from .predict import Store, predict

    t0 = cube.config.t0
    t_slot = t0 + slot * CYCLE
    rec = predict(cfg, cube, run_dir, [t_slot], flash_store, png=False, progress=None, model=model)[0]
    if rec["status"] != "ok":
        return rec
    issued = now_utc()
    st = Store(cfg.work / "predictions.zarr")
    p = st.get(slot)
    calib = Calibration.load(Path(run_dir) / "calibration.json")
    th = cfg.ops.polygon_threshold or calib.threshold(rec["model"])
    grid = Grid(cube)
    T = t0 + (slot + 1) * CYCLE
    valid = (T, T + timedelta(minutes=cfg.target.lead_minutes))
    props = {"issued_from_scan": t_slot.isoformat(), "valid_from": valid[0].isoformat(), "valid_to": valid[1].isoformat(),
             "issued": issued.isoformat(timespec="seconds"), "model": rec["model"]}
    geo = warning_polygons(p, grid, th, cfg.ops.min_area_px, props)
    (cfg.work / "warnings").mkdir(parents=True, exist_ok=True)
    gpath = cfg.work / "warnings" / f"warnings_{t_slot:%Y%m%d_%H%M}.geojson"
    gpath.write_text(json.dumps(geo))
    # observed flashes near the sites (last n minutes before T)
    observed = None
    if flash_store is not None and cfg.alerts.sites:
        f = flash_store.flashes(T - timedelta(minutes=cfg.alerts.observed_minutes), T)
        observed = (f.lon.values, f.lat.values)
    alerts = Alerts(cfg, grid, th, notifier)
    events = alerts.update(p, t_slot, valid, observed)
    for e in events:
        if progress:
            progress(f"  ALERT {e['subject']}: {e['text']} -> {e['delivered']}")
    # latency
    ingested = None
    r = cube.records().get(slot)
    if r and r.get("ingested"):
        ingested = datetime.fromisoformat(r["ingested"])
    row = {"scan": t_slot.isoformat(), "scan_end": T.isoformat(), "ingested": ingested.isoformat() if ingested else "",
           "issued": issued.isoformat(timespec="seconds"),
           "data_latency_min": round((ingested - T).total_seconds() / 60, 1) if ingested else "",
           "forecast_latency_min": round((issued - T).total_seconds() / 60, 1),
           "max_probability": round(float(np.nanmax(p)), 3), "warning_area_km2": round(sum(f["properties"]["area_km2"] for f in geo["features"]), 1),
           "warnings": len(geo["features"]), "alerts": len(events), "model": rec["model"]}
    lp = cfg.work / "ops_log.csv"
    new = not lp.exists()
    with open(lp, "a", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(row))
        if new:
            w.writeheader()
        w.writerow(row)
    web = Web(cfg, grid)
    status = {"state": "ok", "last_scan": t_slot.isoformat(), "last_issued": row["issued"], "model": rec["model"], "threshold": th}
    web.add(t_slot, p, geo, {"time": t_slot.isoformat(), "valid_from": props["valid_from"], "valid_to": props["valid_to"],
                             "max_probability": row["max_probability"], "warnings": row["warnings"], "warning_area_km2": row["warning_area_km2"],
                             "threshold": th}, status, alerts.state)
    if progress:
        progress(f"  {t_slot:%Y-%m-%d %H:%M} -> {len(geo['features'])} warning areas ({row['warning_area_km2']} km²), "
                 f"max P {row['max_probability']:.2f}, forecast latency {row['forecast_latency_min']} min")
    return {**rec, "geojson": str(gpath), "alerts": events, "ops": row}


# ----------------------------------------------------------------------------------------- live loop
class _Stop:
    flag = False


def live(cfg: Config, run_dir, once: bool = False, model: str = "auto", notifier=None, progress=print, max_loops: int | None = None) -> dict:
    """The service: new scan -> forecast -> publish; every hour: labels, verification, monitor page."""
    from fcicube.cube import Cube

    from .labels import build as build_labels
    from .li import FlashStore, fetch, ingest_files
    from .monitor import write_monitor
    from .predict import Store, verify

    def stop(*_):
        _Stop.flag = True

    for sig in (signal.SIGTERM, signal.SIGINT):
        try:
            signal.signal(sig, stop)
        except ValueError:          # not in the main thread (tests)
            pass
    ops = cfg.ops
    last_verify = 0.0
    loops = 0
    status = {}
    while not _Stop.flag:
        loops += 1
        tick = time.time()
        errors = []
        try:
            cube = Cube.open(cfg.data.cube, cfg.data.storage_options or None)
            b = cube.config.bbox
            store = FlashStore(cfg.data.flashes, (b[0] - 2, b[1] - 2, b[2] + 2, b[3] + 2))
            try:
                if ops.li_source == "datastore":
                    fetch(store, now_utc() - timedelta(minutes=40), now_utc(), progress=None)
                elif ops.li_source:
                    ingest_files([ops.li_source], store)
            except Exception as e:  # noqa: BLE001
                errors.append(f"LI: {e}")
            av = np.flatnonzero(cube.available())
            if av.size:
                slot = int(av[-1])
                t_slot = cube.config.t0 + slot * CYCLE
                age = (now_utc() - (t_slot + CYCLE)).total_seconds() / 60
                pstore_path = cfg.work / "predictions.zarr"
                done = pstore_path.exists() and Store(pstore_path).has(slot)
                if not done and (not ops.max_age_minutes or age <= ops.max_age_minutes):
                    try:
                        r = publish(cfg, cube, run_dir, slot, store, model, notifier, progress)
                        if r.get("status") != "ok":
                            errors.append(f"forecast {t_slot:%H:%M}: {r.get('status')}")
                    except Exception as e:  # noqa: BLE001
                        errors.append(f"forecast {t_slot:%H:%M}: {e}")
                        log.exception("forecast failed")
            if time.time() - last_verify >= ops.verify_every_minutes * 60 or once:
                last_verify = time.time()
                try:
                    if ops.li_source == "datastore":
                        fetch(store, now_utc() - timedelta(hours=3), now_utc(), progress=None)
                    if (cfg.work / "predictions.zarr").exists():
                        st = Store(cfg.work / "predictions.zarr")
                        slots = st.slots()
                        if slots:
                            lo = cube.config.t0 + max(0, int(min(slots[-24:])) - 1) * CYCLE
                            build_labels(cfg, cube, store, lo, cube.config.t0 + int(max(slots)) * CYCLE, progress=None)
                            verify(cfg, cube, run_dir, progress=None)
                    write_monitor(cfg, run_dir)
                except Exception as e:  # noqa: BLE001
                    errors.append(f"verify: {e}")
        except Exception as e:  # noqa: BLE001
            errors.append(str(e))
            log.exception("live loop")
        status = _status(cfg, errors)
        if progress and errors:
            progress(f"  {now_utc():%H:%M:%S} errors: {errors}")
        if once or (max_loops and loops >= max_loops):
            break
        time.sleep(max(1.0, ops.interval_seconds - (time.time() - tick)))
    return status


def _status(cfg: Config, errors: list) -> dict:
    lp = cfg.work / "ops_log.csv"
    last = None
    if lp.exists():
        rows = list(csv.DictReader(open(lp)))
        last = rows[-1] if rows else None
    age = (now_utc() - datetime.fromisoformat(last["scan_end"])).total_seconds() / 60 if last else math.inf
    state = "ok" if age <= cfg.ops.stale_minutes and not errors else ("stale" if age > cfg.ops.stale_minutes else "degraded")
    st = {"state": state, "checked": now_utc().isoformat(timespec="seconds"), "last_scan": last["scan"] if last else None,
          "last_issued": last["issued"] if last else None, "age_minutes": None if math.isinf(age) else round(age, 1),
          "errors": errors, "pid": os.getpid()}
    cfg.work.mkdir(parents=True, exist_ok=True)
    (cfg.work / "live_status.json").write_text(json.dumps(st, indent=1))
    try:
        if (cfg.web_path / "latest.json").exists():
            idx = json.loads((cfg.web_path / "latest.json").read_text())
            idx["status"] = st
            (cfg.web_path / "latest.json").write_text(json.dumps(idx, indent=1, default=str))
    except Exception:  # noqa: BLE001
        pass
    return st


def serve(directory, port: int = 8080, host: str = "0.0.0.0"):
    """A minimal static web server for the viewer and the monitor page."""
    import functools
    import http.server

    handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(directory))
    with http.server.ThreadingHTTPServer((host, port), handler) as httpd:
        print(f"serving {directory} on http://{host}:{port}  (viewer: /index.html, monitor: /monitor.html)")
        httpd.serve_forever()
