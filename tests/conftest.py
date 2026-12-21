from datetime import date, timedelta
from pathlib import Path

import pytest

from fcibolt.config import Config

BBOX = (21.0, 37.0, 24.5, 39.6)
DAYS = 9
START = "2026-06-01"


def demo_config(root: Path, **over) -> Config:
    d = date.fromisoformat(START)
    dd = lambda k: (d + timedelta(days=k)).isoformat()  # noqa: E731
    c = Config.from_dict({
        "data": {"cube": str(root / "world" / "cube.zarr"), "flashes": str(root / "flashes"), "work": str(root / "work")},
        "features": {"bt": ["wv_63", "ir_87", "ir_105", "ir_123"], "solar": [], "frames": 3, "sun": False, "trends": [10, 20]},
        "split": {"train": [[dd(0), dd(4)]], "val": [[dd(6), dd(6)]], "test": [[dd(8), dd(8)]], "buffer_days": 1},
        "sample": {"patch": 32, "stride_minutes": 20},
        "model": {"base": 8, "depth": 2},
        "train": {"epochs": 1, "batch": 16, "workers": 0, "device": "cpu"},
        "eval": {"bootstrap": 50, "stride_minutes": 20},
        **over,
    })
    return c


@pytest.fixture(scope="session")
def world(tmp_path_factory):
    """A small synthetic world, its LI flashes ingested and its labels built."""
    from fcicube.cube import Cube

    from fcibolt.labels import build
    from fcibolt.li import FlashStore, ingest_files
    from fcibolt.synthetic import make_world

    root = tmp_path_factory.mktemp("world")
    info = make_world(root / "world", start_day=START, days=DAYS, hours=(11, 17), bbox=BBOX, seed=3, li_missing=0.03, progress=None)
    cfg = demo_config(root)
    cube = Cube.open(cfg.data.cube)
    store = FlashStore(cfg.data.flashes)
    ingest_files([root / "world" / "li"], store)
    build(cfg, cube, store, cube.config.t0, cube.config.t0 + timedelta(days=DAYS), progress=None)
    return {"root": root, "cfg": cfg, "cube": cube, "store": store, "info": info}
