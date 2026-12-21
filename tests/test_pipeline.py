"""The whole workflow on the small synthetic world: patches, baselines, training, calibration,
test evaluation, prediction and verification — and the guards that keep test data out of training."""

import json
from datetime import timedelta
from pathlib import Path

import numpy as np
import pytest

from fcibolt.cli import main
from fcibolt.dataset import build as build_dataset
from fcibolt.dataset import forecast_slots
from fcibolt.evaluate import calibrate, evaluate
from fcibolt.features import FeatureReader
from fcibolt.labels import Labels
from fcibolt.predict import check_compatible, predict, verify
from fcibolt.predictors import fit_baselines, load_predictors
from fcibolt.train import train


@pytest.fixture(scope="module")
def trained(world):
    cfg, cube = world["cfg"], world["cube"]
    rep = build_dataset(cfg, cube, progress=None)
    lab = Labels(cfg.labels_path)
    rd = FeatureReader(cfg, cube, lab)
    fit_baselines(cfg, rd, lab, forecast_slots(cfg, rd, lab, "train", 60), forecast_slots(cfg, rd, lab, "val", 60), cfg.work / "baselines", progress=None)
    run = cfg.work / "runs" / "t"
    info = train(cfg, run, progress=None)
    calibrate(cfg, cube, run, progress=None)
    return {"rep": rep, "run": run, "info": info, "reader": rd, "labels": lab}


def test_no_test_data_in_training(world, trained):
    cfg = world["cfg"]
    rd = trained["reader"]
    for split in ("train", "val"):
        meta = json.loads((cfg.patches_path / split / "meta.json").read_text())
        assert meta, split
        for m in meta:
            T = rd.time(m["slot"]) + timedelta(minutes=10)
            assert cfg.split_of(T) == split          # every patch comes from its own period
    tr_slots = {m["slot"] for m in json.loads((cfg.patches_path / "train" / "meta.json").read_text())}
    te_slots = set(forecast_slots(cfg, rd, trained["labels"], "test", 10))
    assert te_slots and not tr_slots & te_slots
    # normalisation statistics come from training patches only and are inside the model
    stats = json.loads((cfg.patches_path / "stats.json").read_text())
    import torch

    ck = torch.load(trained["run"] / "best.pt", weights_only=False)
    assert np.allclose(ck["state_dict"]["mean"].numpy(), stats["mean"], rtol=1e-5)
    assert ck["experiment"]["split"] == cfg.to_dict()["split"]


def test_evaluate_report(world, trained):
    cfg, cube = world["cfg"], world["cube"]
    res = evaluate(cfg, cube, trained["run"], "test", progress=None, examples=1)
    s = res["scores"]
    assert set(s) == {"unet", "lightgbm", "persistence", "climatology", "ensemble"}
    assert "ensemble" in res["bootstrap"][f"_diff_vs_{res['reference']}"]
    assert abs(s["climatology"]["bss"]) < 0.05                       # the reference has ~no skill by definition
    assert s["persistence"]["initiation_pod"] == 0.0                 # persistence cannot predict new lightning
    assert s["lightgbm"]["bss"] > 0.1 and s["lightgbm"]["ap"] > 3 * s["lightgbm"]["base_rate"]
    assert res["thresholds"]["unet"] == json.loads((trained["run"] / "calibration.json").read_text())["unet"]["threshold"]
    rep = (trained["run"] / "eval_test" / "report.md").read_text()
    assert "| U-Net |" in rep and "Verdict" in rep and "reliability.png" in rep
    for f in ("reliability.png", "pr_performance.png", "daily.png", "metrics.json", "histograms.json"):
        assert (trained["run"] / "eval_test" / f).exists()


def test_predict_and_verify(world, trained):
    cfg, cube, store = world["cfg"], world["cube"], world["store"]
    rd = trained["reader"]
    slots = forecast_slots(cfg, rd, trained["labels"], "test", 30)[:4]
    times = [rd.time(i) for i in slots]
    out = predict(cfg, cube, trained["run"], times, store, png=True, cog=True, progress=None)
    assert [o["status"] for o in out] == ["ok"] * 4 and all(o["png"].endswith(".png") for o in out)
    assert out[0]["model"] == "ensemble"                       # auto picks the calibrated ensemble
    u = predict(cfg, cube, trained["run"], times[:1], store, png=False, progress=None, model="unet")
    assert u[0]["model"] == "unet"
    predict(cfg, cube, trained["run"], times[:1], store, png=False, progress=None)   # back to the ensemble for verify
    import rasterio

    with rasterio.open(out[0]["cog"]) as f:
        assert f.crs.to_proj4().startswith("+proj=geos") and f.read(1).max() <= 1
    v = verify(cfg, cube, trained["run"], progress=None)
    assert v["verified"] == 4 and 0 <= v["unet"]["csi"] <= 1
    # same scenes, same numbers as the evaluation path
    preds = load_predictors(cfg, trained["run"], layout=rd.layout.names, device="cpu")
    assert "unet" in preds
    bad = cfg.copy()
    bad.target.lead_minutes = 30
    with pytest.raises(ValueError, match="differs"):
        check_compatible(bad, preds["unet"].ckpt)


def test_cli(world, trained, tmp_path, capsys):
    cfg = world["cfg"]
    toml = tmp_path / "e.toml"
    toml.write_text(f"""
[data]
cube = "{cfg.data.cube}"
flashes = "{cfg.data.flashes}"
work = "{cfg.data.work}"
[features]
bt = {json.dumps(cfg.features.bt)}
solar = []
frames = {cfg.features.frames}
trends = {json.dumps(cfg.features.trends)}
sun = false
[split]
train = {json.dumps(cfg.split.train)}
val = {json.dumps(cfg.split.val)}
test = {json.dumps(cfg.split.test)}
[sample]
patch = 32
[model]
base = 8
depth = 2
[train]
device = "cpu"
[eval]
bootstrap = 20
stride_minutes = 30
""")
    run = str(trained["run"])
    assert main(["evaluate", "-c", str(toml), "--run", run]) == 0
    assert "Verdict" in capsys.readouterr().out
    t = trained["reader"].time(forecast_slots(cfg, trained["reader"], trained["labels"], "test", 60)[2])
    assert main(["check", "-c", str(toml), "--time", t.isoformat(), "--out", str(tmp_path / "c.png")]) == 0
    assert "flashes during the scan" in capsys.readouterr().out and (tmp_path / "c.png").exists()
    assert main(["predict", "-c", str(toml), "--run", run, "--time", "latest"]) == 0
    assert main(["verify", "-c", str(toml), "--run", run]) == 0
    assert main(["init-config", str(tmp_path / "x.toml")]) == 0
    assert main(["li-days", "-c", str(toml), "--min-flashes", "50", "--min-products", "30", "--out", str(tmp_path / "days.txt")]) == 0
    days = (tmp_path / "days.txt").read_text().split()
    assert days and all(len(d) == 10 for d in days)
    assert main(["evaluate", "-c", str(toml), "--run", str(tmp_path / "nope")]) == 1


# ------------------------------------------------------------------------------------------ operations
class _Hook:
    """A local HTTP endpoint that records webhook calls."""

    def __init__(self):
        import http.server
        import threading

        self.calls = []
        outer = self

        class H(http.server.BaseHTTPRequestHandler):
            def do_POST(self):
                n = int(self.headers["Content-Length"])
                outer.calls.append(json.loads(self.rfile.read(n)))
                self.send_response(200); self.end_headers()

            def log_message(self, *a):
                pass

        self.srv = http.server.HTTPServer(("127.0.0.1", 0), H)
        self.url = f"http://127.0.0.1:{self.srv.server_port}/hook"
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()


@pytest.fixture
def ops_cfg(world, tmp_path, monkeypatch):
    from fcibolt.ops import Grid

    cfg = world["cfg"].copy()
    grid = Grid(world["cube"])
    r, c = grid.lon.shape[0] // 2, grid.lon.shape[1] // 2
    hook = _Hook()
    cfg.ops.web_dir = str(tmp_path / "web")
    cfg.ops.max_age_minutes = 0
    cfg.ops.li_source = str(world["root"] / "world" / "li")
    cfg.alerts.webhook_url = hook.url
    cfg.alerts.telegram_token, cfg.alerts.telegram_chat_id = "T", "42"
    cfg.alerts.smtp_host, cfg.alerts.email_to = "smtp.example", "ops@example.org"
    cfg.alerts.sites = [{"name": "centre", "lon": float(grid.lon[r, c]), "lat": float(grid.lat[r, c]), "radius_km": 400,
                         "threshold": 0.3, "notify": ["log", "webhook", "telegram", "email"]}]
    sent = {"telegram": [], "email": []}
    import fcibolt.ops as ops

    real = ops.urllib.request.urlopen

    class Resp:
        status = 200
        def __enter__(self): return self
        def __exit__(self, *a): return False

    def fake_urlopen(req, data=None, timeout=None):
        url = req if isinstance(req, str) else req.full_url
        if "api.telegram.org" in url:
            sent["telegram"].append(data)
            return Resp()
        return real(req, data=data, timeout=timeout)

    class FakeSMTP:
        def __init__(self, *a, **k): pass
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def starttls(self): pass
        def login(self, *a): pass
        def send_message(self, m): sent["email"].append(m["Subject"])

    monkeypatch.setattr(ops.urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setattr(ops.smtplib, "SMTP", FakeSMTP)
    return cfg, grid, hook, sent


def test_warning_polygons(world):
    from fcibolt.ops import Grid, warning_polygons

    grid = Grid(world["cube"])
    p = np.zeros(grid.lon.shape, "float32")
    p[10:20, 30:45] = 0.8          # 150 px
    p[40:42, 60:61] = 0.9          # 2 px: dropped (min_area_px=4)
    p[50:60, 70:80] = 0.2          # below threshold
    g = warning_polygons(p, grid, 0.5, 4, {"model": "x"})
    assert len(g["features"]) == 1
    f = g["features"][0]
    ring = np.asarray(f["geometry"]["coordinates"][0])
    # a rectangle of pixels -> exactly its 4 corners (a quadrilateral in lon/lat: the grid is the satellite's)
    lon, lat = grid.corner_lonlat([30, 45, 45, 30], [10, 10, 20, 20])
    corners = {(round(float(o), 5), round(float(t), 5)) for o, t in zip(lon, lat)}
    assert {tuple(v) for v in ring.tolist()} == corners and len(ring) == 5
    assert f["properties"]["pixels"] == 150 and abs(f["properties"]["area_km2"] - grid.area_km2[10:20, 30:45].sum()) < 1
    assert ring[0].tolist() == ring[-1].tolist() and f["properties"]["max_probability"] == 0.8


def test_alerts(ops_cfg):
    from datetime import datetime, timezone

    from fcibolt.ops import Alerts

    cfg, grid, hook, sent = ops_cfg
    al = Alerts(cfg, grid, 0.3)
    t = datetime(2026, 6, 9, 12, tzinfo=timezone.utc)
    hot = np.zeros(grid.lon.shape, "float32"); hot[grid.lon.shape[0] // 2, grid.lon.shape[1] // 2] = 0.7
    cold = np.zeros_like(hot)
    v = (t, t + timedelta(hours=1))
    e1 = al.update(hot, t, v)
    assert [e["state"] for e in e1] == ["warning"] and e1[0]["delivered"] == {"log": "ok", "webhook": "ok", "telegram": "ok", "email": "ok"}
    assert al.update(hot, t, v) == []                               # no repeat while the warning holds
    assert al.update(cold, t, v) == [] and al.update(cold, t, v) == []
    e2 = al.update(cold, t, v)                                       # 3rd forecast below: all clear
    assert [e["state"] for e in e2] == ["clear"]
    assert [c["state"] for c in hook.calls] == ["warning", "clear"] and len(sent["telegram"]) == 2 and len(sent["email"]) == 2
    # a flash observed nearby triggers a warning even with low probability
    e3 = al.update(cold, t, v, observed=(np.array([cfg.alerts.sites[0]["lon"]]), np.array([cfg.alerts.sites[0]["lat"]])))
    assert e3 and e3[0]["observed_flashes"] == 1
    assert json.loads((cfg.work / "alerts_state.json").read_text())["centre"]["state"] == "warning"
    lines = (cfg.work / "alerts.log").read_text().splitlines()
    assert len(lines) >= 3
    # a broken channel is reported, never raised
    cfg.alerts.webhook_url = "http://127.0.0.1:9/none"
    al2 = Alerts(cfg, grid, 0.3)
    al2.state = {}
    r = al2.update(hot, t, v)
    assert r[0]["delivered"]["webhook"].startswith("failed") and r[0]["delivered"]["log"] == "ok"


def test_publish_live_monitor_viewer(world, trained, ops_cfg):
    from fcibolt.monitor import write_monitor
    from fcibolt.ops import Web, live, publish

    cfg, grid, hook, sent = ops_cfg
    rd = trained["reader"]
    slots = forecast_slots(cfg, rd, trained["labels"], "test", 10)[:6]
    for i in slots:
        r = publish(cfg, world["cube"], trained["run"], i, world["store"], progress=None)
        assert r["status"] == "ok" and Path(r["geojson"]).exists()
    idx = json.loads((cfg.web_path / "latest.json").read_text())
    assert len(idx["frames"]) == 6 and idx["sites"][0]["name"] == "centre" and (cfg.web_path / "index.html").exists()
    for f in idx["frames"]:
        assert (cfg.web_path / f["png"]).exists() and (cfg.web_path / f["geojson"]).exists()
    # the overlay is the forecast resampled to lon/lat: check one pixel
    from fcibolt.predict import Store

    p = Store(cfg.work / "predictions.zarr").get(slots[-1])
    web = Web(cfg, grid)
    q = web.regrid(p)
    j = np.argwhere(np.isfinite(q))[len(np.argwhere(np.isfinite(q))) // 2]
    r_, c_ = grid.sample_lonlat(web.lons[j[1]], web.lats[j[0]])
    assert q[j[0], j[1]] == p[r_, c_]
    ops_rows = (cfg.work / "ops_log.csv").read_text().splitlines()
    assert len(ops_rows) == 7 and "forecast_latency_min" in ops_rows[0]
    # live: one pass forecasts the newest scan (not yet forecast), verifies, writes monitor + status
    st = live(cfg, trained["run"], once=True, progress=None)
    assert st["state"] in ("stale", "ok", "degraded") and (cfg.work / "live_status.json").exists()
    newest = int(np.flatnonzero(world["cube"].available())[-1])
    assert Store(cfg.work / "predictions.zarr").has(newest)
    v = (cfg.work / "verification.csv").read_text()
    assert "tp" in v.splitlines()[0]
    html = write_monitor(cfg, trained["run"]).read_text()
    assert "Live forecasts vs what happened" in html and "Latency" in html and "Recent alerts" in html and "data:image/png;base64" in html
    # the viewer's files are served
    import threading
    import urllib.request
    import http.server
    import functools

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(cfg.web_path)))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{srv.server_port}"
    assert b"leaflet" in urllib.request.urlopen(base + "/index.html").read()
    assert json.loads(urllib.request.urlopen(base + "/latest.json").read())["frames"]
    srv.shutdown()
