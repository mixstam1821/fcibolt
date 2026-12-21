"""MTG Lightning Imager (LI) Level-2 Lightning Flashes (LFL): the truth the model learns.

Source: EUMETSAT Data Store collection ``EO:EUM:DAT:0691`` ("LI Lightning Flashes - MTG - 0 degree"),
one product per 10 minutes with one BODY NetCDF file. Per flash it gives ``latitude``, ``longitude``
(radiance-weighted mean position of its events), ``flash_time`` (UTC time of its first group) and
``flash_filter_confidence``.

Flashes are kept as a small table, one Parquet file per UTC day (``<dir>/<YYYY-MM-DD>.parquet``,
columns time / lat / lon / confidence), cut to an area. Every product that was read, even one with no
flash, is recorded in ``<dir>/_coverage/<day>.json``: **a period without a product is "unknown",
not "no lightning"**. Labels are only made where the LI coverage is complete.
"""

from __future__ import annotations

import json
import logging
import os
import re
import shutil
import tempfile
import zipfile
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

log = logging.getLogger("fcibolt.li")

COLLECTION = "EO:EUM:DAT:0691"
EPOCH = np.datetime64("2000-01-01T00:00:00", "ns")
NAME = re.compile(r"LI-2-(?P<product>[A-Z]+)-.*?_C_EUMT_(?P<created>\d{14})_.*?_(?P<start>\d{14})_(?P<end>\d{14})_")


def _t(s: str) -> datetime:
    return datetime.strptime(s, "%Y%m%d%H%M%S").replace(tzinfo=timezone.utc)


def parse_name(name: str) -> dict | None:
    m = NAME.search(Path(name).name)
    if not m:
        return None
    return {"product": m["product"], "start": _t(m["start"]), "end": _t(m["end"]), "body": "BODY" in name}


# ---------------------------------------------------------------------------------------------- read
def _var(ds, *names):
    low = {k.lower(): k for k in ds.variables}
    for n in names:
        if n.lower() in low:
            return ds[low[n.lower()]]
    raise KeyError(f"none of {names} in the LI file (variables: {sorted(ds.variables)[:30]})")


def read_lfl(path: str | Path) -> pd.DataFrame:
    """Flashes of one LFL BODY file: DataFrame(time datetime64[ns, UTC], lat, lon, confidence)."""
    import xarray as xr

    with xr.open_dataset(path, engine="h5netcdf", decode_times=True, mask_and_scale=True) as ds:
        lat = np.asarray(_var(ds, "latitude", "flash_latitude").values, dtype="float64").ravel()
        lon = np.asarray(_var(ds, "longitude", "flash_longitude").values, dtype="float64").ravel()
        tv = _var(ds, "flash_time", "flash_start_time", "time")
        t = np.asarray(tv.values).ravel()
        if not np.issubdtype(t.dtype, np.datetime64):     # undecoded: seconds since 2000-01-01 (the LI epoch)
            t = EPOCH + (t.astype("float64") * 1e9).astype("timedelta64[ns]")
        try:
            conf = np.asarray(_var(ds, "flash_filter_confidence").values, dtype="float32").ravel()
        except KeyError:
            conf = np.ones(lat.shape, "float32")
    n = min(len(lat), len(lon), len(t), len(conf))
    tt = pd.to_datetime(t[:n])
    tt = tt.tz_localize("UTC") if tt.tz is None else tt.tz_convert("UTC")
    df = pd.DataFrame({"time": tt, "lat": lat[:n], "lon": lon[:n], "confidence": conf[:n]})
    return df[np.isfinite(df.lat) & np.isfinite(df.lon)].reset_index(drop=True)


# ---------------------------------------------------------------------------------------------- store
class FlashStore:
    """Daily Parquet files of flashes + the record of which LI periods were read."""

    def __init__(self, root: str | Path, bbox: tuple[float, float, float, float] | None = None):
        self.root = Path(root)
        self.bbox = bbox
        (self.root / "_coverage").mkdir(parents=True, exist_ok=True)

    # -- writing
    def add(self, df: pd.DataFrame, start: datetime, end: datetime, source: str) -> int:
        """Adds the flashes of one LI product covering [start, end) and records the coverage."""
        if self.bbox is not None and len(df):
            w, s, e, n = self.bbox
            df = df[(df.lon >= w) & (df.lon <= e) & (df.lat >= s) & (df.lat <= n)]
        for day, part in (df.groupby(df.time.dt.strftime("%Y-%m-%d")) if len(df) else []):
            p = self.root / f"{day}.parquet"
            if p.exists():
                part = pd.concat([pd.read_parquet(p), part]).drop_duplicates(["time", "lat", "lon"])
            part.sort_values("time").to_parquet(p, index=False)
        self._cover(start, end, source)
        return len(df)

    def _cover(self, start: datetime, end: datetime, source: str) -> None:
        day = start.strftime("%Y-%m-%d")
        p = self.root / "_coverage" / f"{day}.json"
        cur = json.loads(p.read_text()) if p.exists() else []
        if not any(c["start"] == start.isoformat() for c in cur):
            cur.append({"start": start.isoformat(), "end": end.isoformat(), "source": Path(source).name})
            cur.sort(key=lambda c: c["start"])
            p.write_text(json.dumps(cur, indent=0))

    # -- reading
    def flashes(self, start: datetime, end: datetime, min_confidence: float = 0.0) -> pd.DataFrame:
        """Flashes with start < time <= end."""
        days = pd.date_range(start.date(), end.date(), freq="D")
        parts = [pd.read_parquet(self.root / f"{d:%Y-%m-%d}.parquet") for d in days if (self.root / f"{d:%Y-%m-%d}.parquet").exists()]
        if not parts:
            return pd.DataFrame({"time": pd.Series([], dtype="datetime64[ns, UTC]"), "lat": [], "lon": [], "confidence": []})
        df = pd.concat(parts)
        m = (df.time > pd.Timestamp(start)) & (df.time <= pd.Timestamp(end))
        if min_confidence > 0:
            m &= df.confidence >= min_confidence
        return df[m].reset_index(drop=True)

    def coverage(self, start: datetime, end: datetime) -> list[tuple[datetime, datetime]]:
        out = []
        for d in pd.date_range((start - timedelta(days=1)).date(), end.date(), freq="D"):
            p = self.root / "_coverage" / f"{d:%Y-%m-%d}.json"
            if p.exists():
                out += [(datetime.fromisoformat(c["start"]), datetime.fromisoformat(c["end"])) for c in json.loads(p.read_text())]
        return sorted(out)

    def covered(self, start: datetime, end: datetime, tolerance_s: float = 60.0) -> bool:
        """True if LI products cover (start, end] without a hole longer than ``tolerance_s``."""
        t = start
        for a, b in self.coverage(start, end):
            if b <= t:
                continue
            if (a - t).total_seconds() > tolerance_s:
                return False
            t = max(t, b)
            if t >= end - timedelta(seconds=tolerance_s):
                return True
        return t >= end - timedelta(seconds=tolerance_s)


    def days(self) -> "pd.DataFrame":
        """Flashes and LI coverage per UTC day (for choosing which days of FCI to download)."""
        rows = []
        for p in sorted((self.root / "_coverage").glob("*.json")):
            day = p.stem
            cov = len(json.loads(p.read_text()))
            f = self.root / f"{day}.parquet"
            n = len(pd.read_parquet(f, columns=["lat"])) if f.exists() else 0
            rows.append({"day": day, "flashes": n, "li_products": cov})
        return pd.DataFrame(rows, columns=["day", "flashes", "li_products"])


# ---------------------------------------------------------------------------------------------- ingest
def ingest_files(paths, store: FlashStore) -> dict:
    """Reads local LFL products: .nc BODY files, product .zip files or folders of either."""
    files = []
    for p in map(Path, paths):
        if p.is_dir():
            files += sorted(p.rglob("*.nc")) + sorted(p.rglob("*.zip"))
        else:
            files.append(p)
    n_prod = n_flash = 0
    for f in files:
        if f.suffix == ".zip":
            with zipfile.ZipFile(f) as z, tempfile.TemporaryDirectory() as tmp:
                for name in z.namelist():
                    info = parse_name(name)
                    if info and info["body"] and info["product"] == "LFL" and name.endswith(".nc"):
                        z.extract(name, tmp)
                        n_flash += store.add(read_lfl(Path(tmp) / name), info["start"], info["end"], name)
                        n_prod += 1
        else:
            info = parse_name(f.name)
            if info and info["body"] and info["product"] == "LFL":
                n_flash += store.add(read_lfl(f), info["start"], info["end"], f.name)
                n_prod += 1
    return {"products": n_prod, "flashes": n_flash}


def fetch(store: FlashStore, start: datetime, end: datetime, key: str | None = None, secret: str | None = None,
          collection: str = COLLECTION, keep: bool = False, progress=print) -> dict:
    """Downloads LI LFL products from the EUMETSAT Data Store (only their BODY file) and adds them."""
    import eumdac

    key = key or os.environ.get("EUMETSAT_CONSUMER_KEY")
    secret = secret or os.environ.get("EUMETSAT_CONSUMER_SECRET")
    if not key or not secret:
        raise RuntimeError("set EUMETSAT_CONSUMER_KEY and EUMETSAT_CONSUMER_SECRET")
    ds = eumdac.DataStore(eumdac.AccessToken((key, secret)))
    coll = ds.get_collection(collection)
    have = {a for a, _ in store.coverage(start, end)}
    n_prod = n_flash = 0
    tmp = Path(tempfile.mkdtemp(prefix="fcibolt-li-"))
    try:
        for prod in coll.search(dtstart=start, dtend=end):
            s = prod.sensing_start.replace(tzinfo=timezone.utc) if prod.sensing_start.tzinfo is None else prod.sensing_start
            e = prod.sensing_end.replace(tzinfo=timezone.utc) if prod.sensing_end.tzinfo is None else prod.sensing_end
            if s in have:
                continue
            body = [n for n in prod.entries if "BODY" in n and n.endswith(".nc")]
            if not body:
                log.warning("%s: no BODY file", prod)
                continue
            for entry in body:
                dest = tmp / Path(entry).name
                for attempt in range(4):
                    try:
                        with prod.open(entry=entry) as src, open(dest, "wb") as out:
                            shutil.copyfileobj(src, out, 1 << 20)
                        break
                    except Exception as exc:  # noqa: BLE001
                        if attempt == 3:
                            raise
                        log.warning("retry %s: %s", entry, exc)
                n_flash += store.add(read_lfl(dest), s, e, entry)
                if keep:
                    (store.root / "_raw").mkdir(exist_ok=True)
                    shutil.copy(dest, store.root / "_raw" / dest.name)
                dest.unlink()
            n_prod += 1
            if progress and n_prod % 6 == 0:
                progress(f"  {s:%Y-%m-%d %H:%M}  {n_prod} products, {n_flash} flashes in the area")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return {"products": n_prod, "flashes": n_flash}


# ---------------------------------------------------------------------------------------------- grid
def to_pixels(df: pd.DataFrame, geos, x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Row/column of each flash on a cube grid (x west->east, y north->south, scan angles), -1 outside."""
    if not len(df):
        return np.zeros(0, int), np.zeros(0, int)
    sx, sy = geos.lonlat_to_scan(df.lon.values, df.lat.values)
    dx, dy = x[1] - x[0], y[1] - y[0]
    c = np.round((sx - x[0]) / dx).astype("float64")
    r = np.round((sy - y[0]) / dy).astype("float64")
    ok = np.isfinite(c) & np.isfinite(r) & (c >= 0) & (c < len(x)) & (r >= 0) & (r < len(y))
    return np.where(ok, r, -1).astype(int), np.where(ok, c, -1).astype(int)
