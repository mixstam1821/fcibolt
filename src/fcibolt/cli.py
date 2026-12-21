"""fcibolt command line. Every command takes ``-c experiment.toml`` (see ``fcibolt init-config``)."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from datetime import timedelta
from pathlib import Path

from . import __version__
from .config import TEMPLATE, Config, utc


def _cfg(a) -> Config:
    if not a.config:
        raise SystemExit("error: -c/--config experiment.toml is required (fcibolt init-config writes one)")
    return Config.load(a.config)


def _cube(cfg: Config):
    from fcicube.cube import Cube

    return Cube.open(cfg.data.cube, cfg.data.storage_options or None)


def _store(cfg: Config, cube=None):
    from .li import FlashStore

    bbox = None
    if cube is not None:
        b = cube.config.bbox
        bbox = (b[0] - 2, b[1] - 2, b[2] + 2, b[3] + 2)     # a margin: flashes just outside still matter for the border
    return FlashStore(cfg.data.flashes, bbox)


def _run(cfg, a):
    return Path(a.run) if getattr(a, "run", None) else cfg.work / "runs" / "main"


def cmd_init_config(a):
    p = Path(a.out)
    if p.exists() and not a.force:
        raise SystemExit(f"error: {p} exists (use --force)")
    p.write_text(TEMPLATE)
    print(f"wrote {p}: edit [data] paths and the [split] periods")


def cmd_fetch_li(a):
    from .li import fetch

    cfg = _cfg(a)
    st = _store(cfg, _cube(cfg))
    r = fetch(st, utc(a.start), utc(a.end), keep=a.keep)
    print(f"{r['products']} LI products, {r['flashes']} flashes in the area -> {cfg.data.flashes}")


def cmd_ingest_li(a):
    from .li import ingest_files

    cfg = _cfg(a)
    st = _store(cfg, _cube(cfg))
    r = ingest_files(a.paths, st)
    print(f"{r['products']} LI products, {r['flashes']} flashes in the area -> {cfg.data.flashes}")


def cmd_li_days(a):
    """Rank days by lightning in the area: download FCI for the stormy ones (+ some quiet ones)."""
    import numpy as np

    cfg = _cfg(a)
    df = _store(cfg).days()
    if df.empty:
        raise ValueError(f"no LI data in {cfg.data.flashes}: run fcibolt fetch-li first")
    full = df[df.li_products >= a.min_products]
    stormy = full[full.flashes >= a.min_flashes].sort_values("flashes", ascending=False)
    quiet = full[full.flashes < a.min_flashes]
    rng = np.random.default_rng(0)
    n_quiet = min(len(quiet), int(round(a.quiet_fraction * len(stormy))))
    pick = sorted(list(stormy.day) + list(rng.choice(quiet.day.values, size=n_quiet, replace=False)) if n_quiet else list(stormy.day))
    print(f"{len(df)} days with LI data; {len(stormy)} with >= {a.min_flashes} flashes in the area; "
          f"adding {n_quiet} quiet days -> {len(pick)} days")
    print(stormy.head(15).to_string(index=False))
    if a.out:
        Path(a.out).write_text("\n".join(pick) + "\n")
        print(f"wrote {a.out} (one day per line): feed it to scripts/fetch_fci_days.sh")


def cmd_labels(a):
    from .labels import build

    cfg = _cfg(a)
    cube = _cube(cfg)
    t0 = cube.config.t0
    start = utc(a.start) if a.start else t0
    end = utc(a.end) if a.end else t0 + (cube.nslots() - 1) * timedelta(minutes=10)
    r = build(cfg, cube, _store(cfg), start, end)
    print(f"labels: {r['slots']} slots, {r.get('with_li', 0)} with complete LI data, {r.get('with_lightning', 0)} with lightning in the next "
          f"{cfg.target.lead_minutes} min ({r.get('flashes', 0)} flashes on the grid) -> {cfg.labels_path}")


def cmd_check(a):
    """Overlay of LI flashes on the FCI image: the first thing to look at with real data."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    from fcicube.calibrate import brightness_temperature

    from .li import to_pixels

    cfg = _cfg(a)
    cube = _cube(cfg)
    st = _store(cfg)
    ds = cube.dataset("2km")
    t = utc(a.time)
    i = int(round((t - cube.config.t0) / timedelta(minutes=10)))
    one = ds.isel(time=i)
    bt = brightness_temperature(one, "ir_105").values
    T = cube.config.t0 + (i + 1) * timedelta(minutes=10)
    fig, ax = plt.subplots(figsize=(10, 10 * bt.shape[0] / bt.shape[1] + 0.5))
    ax.imshow(bt, cmap="Greys", vmin=200, vmax=300)
    for (a0, a1), col, lab in [((T - timedelta(minutes=10), T), "red", "flashes during this scan's 10 min"),
                               ((T, T + timedelta(minutes=cfg.target.lead_minutes)), "gold", f"flashes in the next {cfg.target.lead_minutes} min")]:
        f = st.flashes(a0, a1)
        r, c = to_pixels(f, cube.geos(), ds.x.values, ds.y.values)
        ax.plot(c[r >= 0], r[r >= 0], ".", color=col, ms=2, label=f"{lab} ({int((r >= 0).sum())})")
    ax.legend(loc="lower left", fontsize=8)
    ax.set_title(f"FCI IR 10.5 µm, repeat cycle {cube.config.t0 + i * timedelta(minutes=10):%Y-%m-%d %H:%M} UTC\n"
                 "red flashes should sit on the coldest (whitest) cloud tops")
    out = Path(a.out or cfg.work / f"check_{T:%Y%m%d_%H%M}.png")
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=100, bbox_inches="tight")
    cold = bt < 235
    f = st.flashes(T - timedelta(minutes=10), T)
    r, c = to_pixels(f, cube.geos(), ds.x.values, ds.y.values)
    ok = r >= 0
    if ok.any():
        on_cold = float(np.mean(np.array([cold[max(0, rr - 3):rr + 4, max(0, cc - 3):cc + 4].any() for rr, cc in zip(r[ok], c[ok])])))
        print(f"{ok.sum()} flashes during the scan; {100 * on_cold:.0f} % within 3 px of a top colder than 235 K "
              "(expect most; a low value means a time or position mismatch)")
    print(f"wrote {out}")


def cmd_dataset(a):
    from .dataset import build

    cfg = _cfg(a)
    r = build(cfg, _cube(cfg))
    print(json.dumps({k: v for k, v in r.items() if k in ("train", "val")}, indent=1))


def cmd_train(a):
    from .train import train

    cfg = _cfg(a)
    if a.epochs:
        cfg.train.epochs = a.epochs
    if a.device:
        cfg.train.device = a.device
    info = train(cfg, _run(cfg, a))
    print(f"best epoch {info['best_epoch']} (validation loss {info['best_val_loss']:.4f}) -> {_run(cfg, a) / 'best.pt'}")


def cmd_baselines(a):
    from .dataset import forecast_slots
    from .features import FeatureReader
    from .labels import Labels
    from .predictors import fit_baselines

    cfg = _cfg(a)
    labels = Labels(cfg.labels_path)
    reader = FeatureReader(cfg, _cube(cfg), labels)
    tr = forecast_slots(cfg, reader, labels, "train", 60)
    va = forecast_slots(cfg, reader, labels, "val", 60)
    fit_baselines(cfg, reader, labels, tr, va, cfg.work / "baselines")


def cmd_calibrate(a):
    from .evaluate import calibrate

    cfg = _cfg(a)
    calibrate(cfg, _cube(cfg), _run(cfg, a))


def cmd_evaluate(a):
    from .evaluate import evaluate

    cfg = _cfg(a)
    if a.bootstrap is not None:
        cfg.eval.bootstrap = a.bootstrap
    r = evaluate(cfg, _cube(cfg), _run(cfg, a), split=a.split)
    print((_run(cfg, a) / f"eval_{a.split}" / "report.md").read_text())
    return r


def cmd_predict(a):
    from .predict import predict

    cfg = _cfg(a)
    cube = _cube(cfg)
    if a.time == "latest":
        av = cube.available()
        if not av.any():
            raise SystemExit("error: the cube is empty")
        import numpy as np

        times = [cube.config.t0 + int(np.flatnonzero(av)[-1]) * timedelta(minutes=10)]
    else:
        t0, t1 = utc(a.time), utc(a.end or a.time)
        times = []
        while t0 <= t1:
            times.append(t0)
            t0 += timedelta(minutes=10)
    st = _store(cfg, cube) if cfg.features.past_lightning else None
    predict(cfg, cube, _run(cfg, a), times, st, png=not a.no_png, cog=a.cog, model=a.model)


def cmd_verify(a):
    from .predict import verify

    cfg = _cfg(a)
    r = verify(cfg, _cube(cfg), _run(cfg, a))
    print(json.dumps(r, indent=1, default=float))


def cmd_publish(a):
    from .ops import publish

    cfg = _cfg(a)
    cube = _cube(cfg)
    t = utc(a.time)
    slot = int(round((t - cube.config.t0) / timedelta(minutes=10)))
    r = publish(cfg, cube, _run(cfg, a), slot, _store(cfg, cube), model=a.model)
    print(json.dumps({k: v for k, v in r.items() if k in ("time", "model", "geojson", "alerts", "ops")}, indent=1, default=str))


def cmd_live(a):
    from .ops import live

    cfg = _cfg(a)
    st = live(cfg, _run(cfg, a), once=a.once, model=a.model)
    print(json.dumps(st, indent=1))


def cmd_monitor(a):
    from .monitor import write_monitor

    cfg = _cfg(a)
    print(f"wrote {write_monitor(cfg, _run(cfg, a), a.out)}")


def cmd_serve(a):
    from .ops import serve

    cfg = _cfg(a)
    cfg.web_path.mkdir(parents=True, exist_ok=True)
    serve(cfg.web_path, a.port, a.host)


def cmd_demo(a):
    from .demo import run_demo

    run_demo(a.out, days=a.days, epochs=a.epochs, base=a.base)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="fcibolt", description="Next-hour lightning nowcasting from MTG FCI, verified against MTG LI.")
    p.add_argument("--version", action="version", version=f"fcibolt {__version__}")
    p.add_argument("-v", "--verbose", action="store_true")
    sub = p.add_subparsers(dest="cmd", required=True)

    def add(name, fn, help, run=False):
        sp = sub.add_parser(name, help=help)
        sp.add_argument("-c", "--config", help="experiment TOML")
        if run:
            sp.add_argument("--run", help="run directory (default work/runs/main)")
        sp.set_defaults(fn=fn)
        return sp

    sp = sub.add_parser("init-config", help="write a commented experiment.toml")
    sp.add_argument("out", nargs="?", default="experiment.toml")
    sp.add_argument("--force", action="store_true")
    sp.set_defaults(fn=cmd_init_config)
    sp = add("fetch-li", cmd_fetch_li, "download LI Lightning Flashes (EO:EUM:DAT:0691) for a period")
    sp.add_argument("--start", required=True); sp.add_argument("--end", required=True); sp.add_argument("--keep", action="store_true")
    sp = add("ingest-li", cmd_ingest_li, "read LI LFL products already on disk (.nc, .zip or folders)")
    sp.add_argument("paths", nargs="+")
    sp = add("li-days", cmd_li_days, "rank days by lightning (choose which FCI days to download)")
    sp.add_argument("--min-flashes", type=int, default=200); sp.add_argument("--min-products", type=int, default=140)
    sp.add_argument("--quiet-fraction", type=float, default=0.25); sp.add_argument("--out")
    sp = add("labels", cmd_labels, "past/future lightning on the cube grid (leakage-safe windows)")
    sp.add_argument("--start"); sp.add_argument("--end")
    sp = add("check", cmd_check, "overlay LI flashes on an FCI scan (alignment sanity check)")
    sp.add_argument("--time", required=True); sp.add_argument("--out")
    add("dataset", cmd_dataset, "training and validation patches + normalisation statistics")
    sp = add("train", cmd_train, "train the U-Net", run=True)
    sp.add_argument("--epochs", type=int); sp.add_argument("--device")
    add("baselines", cmd_baselines, "fit climatology, persistence and LightGBM (training period)")
    add("calibrate", cmd_calibrate, "calibrate all models and pick thresholds on the validation period", run=True)
    sp = add("evaluate", cmd_evaluate, "score all models on full scenes of the test period, with intervals", run=True)
    sp.add_argument("--split", default="test", choices=["test", "val", "train"]); sp.add_argument("--bootstrap", type=int)
    sp = add("predict", cmd_predict, "probability maps for new scans (PNG, Zarr, COG)", run=True)
    sp.add_argument("--time", default="latest"); sp.add_argument("--end"); sp.add_argument("--cog", action="store_true"); sp.add_argument("--no-png", action="store_true")
    sp.add_argument("--model", default="auto", choices=["auto", "unet", "ensemble"], help="auto: the U-Net + LightGBM ensemble when calibrated")
    add("verify", cmd_verify, "score stored predictions once their next-hour LI data is in", run=True)
    sp = add("publish", cmd_publish, "forecast one scan and publish it: warning polygons, viewer, alerts, latency log", run=True)
    sp.add_argument("--time", required=True); sp.add_argument("--model", default="auto", choices=["auto", "unet", "ensemble"])
    sp = add("live", cmd_live, "the service: forecast every new scan, publish, alert, verify, monitor", run=True)
    sp.add_argument("--once", action="store_true"); sp.add_argument("--model", default="auto", choices=["auto", "unet", "ensemble"])
    sp = add("monitor", cmd_monitor, "write the monitoring page (monitor.html)", run=True)
    sp.add_argument("--out")
    sp = add("serve", cmd_serve, "serve the map viewer and the monitor page")
    sp.add_argument("--port", type=int, default=8080); sp.add_argument("--host", default="0.0.0.0")
    sp = sub.add_parser("demo", help="the whole pipeline on a synthetic world (no download; ~45 min on a 2-core CPU)")
    sp.add_argument("out", nargs="?", default="demo")
    sp.add_argument("--days", type=int, default=30); sp.add_argument("--epochs", type=int, default=20); sp.add_argument("--base", type=int, default=16)
    sp.set_defaults(fn=cmd_demo)

    a = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO if a.verbose else logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    try:
        a.fn(a)
    except (ValueError, KeyError, FileNotFoundError, RuntimeError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
