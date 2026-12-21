"""Config, LI reading, gridding, labels and their timing rules, features."""

import zipfile
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import pytest

from fcibolt.config import Config
from fcibolt.features import FeatureReader, Layout
from fcibolt.labels import UNKNOWN, Labels, windows
from fcibolt.li import FlashStore, ingest_files, parse_name, read_lfl, to_pixels
from fcibolt.synthetic import _li_name, write_lfl

UTC = timezone.utc


def test_config_guards(tmp_path):
    with pytest.raises(ValueError, match="buffer_days"):
        Config.from_dict({"split": {"train": [["2025-06-01", "2025-06-10"]], "val": [["2025-06-11", "2025-06-12"]], "buffer_days": 1}})
    with pytest.raises(ValueError, match="buffer_days"):
        Config.from_dict({"split": {"train": [["2025-06-01", "2025-06-30"]], "test": [["2025-06-15", "2025-06-16"]]}})
    with pytest.raises(ValueError, match="multiple"):
        Config.from_dict({"sample": {"patch": 100}, "model": {"depth": 4}})
    with pytest.raises(ValueError, match="unknown config key"):
        Config.from_dict({"train": {"epoch": 3}})
    c = Config.from_dict({"split": {"train": [["2025-06-01", "2025-06-10"]], "test": [["2025-06-12", "2025-06-12"]], "hours": [6, 20]}})
    assert c.split_of(datetime(2025, 6, 5, 12, tzinfo=UTC)) == "train"
    assert c.split_of(datetime(2025, 6, 11, 12, tzinfo=UTC)) is None          # the buffer day
    assert c.split_of(datetime(2025, 6, 12, 21, tzinfo=UTC)) is None          # outside the hours
    p = tmp_path / "e.toml"
    from fcibolt.config import TEMPLATE

    p.write_text(TEMPLATE)
    assert Config.load(p).features.frames == 4                                # the template is valid


def test_lfl_roundtrip_and_store(tmp_path):
    t0 = datetime(2026, 6, 1, 12, 0, tzinfo=UTC)
    times = [t0 + timedelta(seconds=s) for s in (1.25, 65.5, 599.0)]
    name = _li_name(t0, t0 + timedelta(minutes=10), 73)
    assert parse_name(name) == {"product": "LFL", "start": t0, "end": t0 + timedelta(minutes=10), "body": True}
    write_lfl(tmp_path / name, times, [38.0, 38.1, 60.0], [23.7, 23.8, 10.0], [0.9, 0.5, 1.0])
    df = read_lfl(tmp_path / name)
    assert len(df) == 3 and abs((df.time[0] - pd.Timestamp(times[0])).total_seconds()) < 1e-3
    assert df.time.dt.tz is not None and np.allclose(df.lat, [38.0, 38.1, 60.0], atol=1e-5)
    # the store cuts to the area, keeps coverage even for empty products, handles zips
    st = FlashStore(tmp_path / "fl", bbox=(20, 35, 28, 42))
    with zipfile.ZipFile(tmp_path / "p.zip", "w") as z:
        z.write(tmp_path / name, name)
    t1 = t0 + timedelta(minutes=20)
    empty = _li_name(t1, t1 + timedelta(minutes=10), 75)
    write_lfl(tmp_path / empty, [], [], [], [])
    r = ingest_files([tmp_path / "p.zip", tmp_path / empty], st)
    assert r == {"products": 2, "flashes": 2}
    assert len(st.flashes(t0, t0 + timedelta(hours=1))) == 2
    assert len(st.flashes(t0, t0 + timedelta(hours=1), min_confidence=0.8)) == 1
    assert st.covered(t0, t0 + timedelta(minutes=10)) and st.covered(t1, t1 + timedelta(minutes=10))
    assert not st.covered(t0, t1 + timedelta(minutes=10))                    # 12:10-12:20 missing


def test_pixels_and_windows(world):
    cube = world["cube"]
    ds = cube.dataset("2km")
    g = cube.geos()
    r, c = 17, 42
    lon, lat = g.scan_to_lonlat(ds.x.values[c], ds.y.values[r])
    rr, cc = to_pixels(pd.DataFrame({"lon": [lon, 100.0], "lat": [lat, 0.0]}), g, ds.x.values, ds.y.values)
    assert (rr[0], cc[0]) == (r, c) and rr[1] == -1
    # the input and target windows of a forecast never share a bin, and the target starts after T
    for i in (5, 100):
        past, fut = windows(i, 30, 60)
        assert max(past) == i and min(fut) == i + 1 and not set(past) & set(fut) and len(fut) == 6


def test_labels_timing(world):
    """A flash at a known time/place lands in exactly the right slots' past and future."""
    cfg, cube, store = world["cfg"], world["cube"], world["store"]
    lab = Labels(cfg.labels_path)
    t0 = cube.config.t0
    df = store.flashes(t0 + timedelta(days=2, hours=12), t0 + timedelta(days=2, hours=14))
    ds = cube.dataset("2km")
    f = df.iloc[len(df) // 2]
    r, c = to_pixels(df.iloc[[len(df) // 2]], cube.geos(), ds.x.values, ds.y.values)
    r, c = int(r[0]), int(c[0])
    ft = f.time.floor("us").to_pydatetime()
    for i in range(int((ft - t0) / timedelta(minutes=10)) - 9, int((ft - t0) / timedelta(minutes=10)) + 4):
        if not lab.ok(i):
            continue
        T = t0 + (i + 1) * timedelta(minutes=10)
        in_future = T < ft <= T + timedelta(minutes=60)
        in_past = T - timedelta(minutes=30) < ft <= T
        if in_future:
            assert lab.future(i)[r, c] == 1, (i, T, ft)
        if in_past:
            assert lab.past(i)[r, c] >= 1, (i, T, ft)


def test_future_flash_never_an_input(world):
    """Rebuild one slot's past from the raw flashes: only flashes with time <= T may count."""
    cfg, cube, store = world["cfg"], world["cube"], world["store"]
    lab = Labels(cfg.labels_path)
    ds = cube.dataset("2km")
    t0 = cube.config.t0
    for i in [k for k in range(lab.nslots) if lab.ok(k)][::37][:6]:
        T = t0 + (i + 1) * timedelta(minutes=10)
        df = store.flashes(T - timedelta(minutes=30), T)
        r, c = to_pixels(df, cube.geos(), ds.x.values, ds.y.values)
        ref = np.zeros((ds.sizes["y"], ds.sizes["x"]), "uint16")
        np.add.at(ref, (r[r >= 0], c[r >= 0]), 1)
        assert np.array_equal(lab.past(i), ref)


def test_missing_li_is_unknown(world):
    cfg = world["cfg"]
    lab = Labels(cfg.labels_path)
    fo = lab.root["future_ok"][:]
    fut = lab.root["future"]
    bad = [i for i in range(len(fo)) if not fo[i]]
    assert world["info"]["li_missing"] > 0 and bad
    assert all((fut[i] == UNKNOWN).all() for i in bad[:20])
    good = [i for i in range(len(fo)) if fo[i]]
    assert good and all((fut[i] != UNKNOWN).all() for i in good[:20])


def test_features(world):
    cfg, cube = world["cfg"], world["cube"]
    lab = Labels(cfg.labels_path)
    rd = FeatureReader(cfg, cube, lab)
    assert rd.layout.names[:4] == ["wv_63@t", "ir_87@t", "ir_105@t", "ir_123@t"] and rd.layout.names[-2] == "past_flashes_30min"
    assert len(Layout.of(cfg)) == 3 * 4 + 2 * 4 + 2           # frames, trends over 10 and 20 min... see conftest
    assert "d_ir_105_10min" in rd.layout.names and rd.layout.names[-1] == "past_near_8px"
    av = np.flatnonzero(rd.avail)
    i = int(av[10])
    x = rd.inputs(i)
    assert x.shape == (len(rd.layout), rd.h, rd.w) and np.isfinite(x).all()
    assert np.array_equal(x[4:8], rd.scan(i - 1)) and np.array_equal(x[8:12], rd.scan(i - 2))   # earlier scans, in order
    k = rd.layout.names.index("d_ir_105_20min")
    assert np.allclose(x[k], rd.scan(i)[2] - rd.scan(i - 2)[2])                                 # cooling over 20 min
    assert 180 < x[2].min() and x[2].max() < 330                                                 # brightness temperatures, K
    assert not rd.ready(int(av[0]))                                                              # first scan of a day: no history
    with pytest.raises(KeyError):
        rd.inputs(int(av[0]))
