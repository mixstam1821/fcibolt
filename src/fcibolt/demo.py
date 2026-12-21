"""``fcibolt demo``: every step of the real workflow, on a synthetic world, on a laptop CPU.

Same commands, same files, same evaluation as with real data — only the data source differs.
"""

from __future__ import annotations

import json
import time
from datetime import date, timedelta
from pathlib import Path

DEMO_TOML = '''# fcibolt demo experiment (synthetic world written by `fcibolt demo`)
[data]
cube = "{root}/world/cube.zarr"
flashes = "{root}/flashes"
work = "{root}/work"

[target]
lead_minutes = 60
radius_px = 2
past_minutes = 30
initiation_radius_px = 8

[features]
bt = ["ir_38", "wv_63", "wv_73", "ir_87", "ir_105", "ir_123"]
solar = []
frames = 4
past_lightning = true
sun = false

[split]
train = [["{d0}", "{d1}"]]
val = [["{d2}", "{d3}"]]
test = [["{d4}", "{d5}"]]
buffer_days = 1

[sample]
patch = 64
stride_minutes = 10
neg_per_pos = 1.0
max_pos_per_scene = 6

[model]
base = {base}
depth = 3
dropout = 0.1

[train]
epochs = {epochs}
batch = 32
lr = 0.002
patience = 5
workers = 0
device = "auto"

[eval]
stride_minutes = 10
bootstrap = 500
margin_px = 8
'''


def run_demo(out="demo", days: int = 30, epochs: int = 20, base: int = 16, start: str = "2026-06-01", progress=print):
    from fcicube.cube import Cube

    from .config import Config
    from .dataset import build as build_dataset
    from .dataset import forecast_slots
    from .evaluate import calibrate, evaluate
    from .features import FeatureReader
    from .labels import Labels
    from .labels import build as build_labels
    from .li import FlashStore, ingest_files
    from .predict import predict, verify
    from .predictors import fit_baselines
    from .synthetic import make_world
    from .train import train

    root = Path(out).resolve()
    root.mkdir(parents=True, exist_ok=True)
    T = time.time()
    step = lambda s: progress(f"\n== {s}  [{time.time() - T:.0f}s]")  # noqa: E731
    d = date.fromisoformat(start)
    n_test = max(3, days // 5)
    n_val = max(3, days // 7)
    n_train = days - n_test - n_val - 2
    if n_train < 5:
        raise ValueError("use at least 15 days")
    dd = lambda k: (d + timedelta(days=k)).isoformat()  # noqa: E731
    toml = DEMO_TOML.format(root=root.as_posix(), base=base, epochs=epochs, d0=dd(0), d1=dd(n_train - 1), d2=dd(n_train + 1),
                            d3=dd(n_train + n_val), d4=dd(n_train + n_val + 2), d5=dd(days - 1))
    (root / "demo.toml").write_text(toml)
    cfg = Config.load(root / "demo.toml")

    step(f"1/9 synthetic world: {days} days (FCI cube via fcicube + LI LFL products)")
    if not (root / "world" / "cube.zarr").exists():
        w = make_world(root / "world", start_day=start, days=days, progress=progress)
        progress(json.dumps(w))
    cube = Cube.open(cfg.data.cube)

    step("2/9 LI flashes -> daily Parquet + coverage   (real: fcibolt fetch-li)")
    store = FlashStore(cfg.data.flashes)
    progress(str(ingest_files([root / "world" / "li"], store)))

    step("3/9 labels: past (input) / next hour (target) on the cube grid   (fcibolt labels)")
    progress(str(build_labels(cfg, cube, store, cube.config.t0, cube.config.t0 + timedelta(days=days), progress=None)))

    step("4/9 training + validation patches   (fcibolt dataset)")
    build_dataset(cfg, cube, progress=progress)

    step("5/9 baselines: climatology, persistence, LightGBM   (fcibolt baselines)")
    labels = Labels(cfg.labels_path)
    reader = FeatureReader(cfg, cube, labels)
    fit_baselines(cfg, reader, labels, forecast_slots(cfg, reader, labels, "train", 60), forecast_slots(cfg, reader, labels, "val", 60),
                  cfg.work / "baselines", progress=progress)

    run = cfg.work / "runs" / "main"
    step("6/9 U-Net training   (fcibolt train)")
    train(cfg, run, progress=progress)

    step("7/9 calibration + thresholds on VALIDATION   (fcibolt calibrate)")
    calibrate(cfg, cube, run, progress=progress)

    step("8/9 TEST: full scenes, never seen, with bootstrap intervals   (fcibolt evaluate)")
    evaluate(cfg, cube, run, "test", progress=progress)
    progress((run / "eval_test" / "report.md").read_text().split("## Figures")[0])

    step("9/9 predict new scans, then verify them against LI   (fcibolt predict / verify)")
    av = cube.available()
    import numpy as np

    last = int(np.flatnonzero(av)[-1])
    times = [cube.config.t0 + k * timedelta(minutes=10) for k in range(last - 30, last - 5, 6)]
    predict(cfg, cube, run, times, store, png=True, progress=progress)
    verify(cfg, cube, run, progress=progress)
    progress(f"\ndone in {time.time() - T:.0f}s. Report: {run / 'eval_test' / 'report.md'}")
    return run
