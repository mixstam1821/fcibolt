"""Experiment configuration (one TOML file per experiment).

Everything that decides what the model sees and what it must predict lives here, and is saved into
every checkpoint, so a prediction can always be traced back to how its model was trained.

Example (``fcibolt init-config`` writes a commented one)::

    [data]
    cube = "data/greece.zarr"            # fcicube cube (FCI L1c, 2 km group used)
    flashes = "data/flashes"             # LI flashes (fcibolt fetch-li / ingest-li), parquet per day
    work = "work"                        # labels, patches, runs

    [target]
    lead_minutes = 60                    # predict lightning in (T, T + 60 min]
    radius_px = 2                        # "near a pixel" = within 2 pixels (~ 6-8 km over Greece)

    [split]                              # whole days; never mix a day between train/val/test
    train = [["2025-05-01", "2025-07-31"]]
    val   = [["2025-08-08", "2025-08-31"]]
    test  = [["2025-09-08", "2025-09-30"]]
"""

from __future__ import annotations

import copy
import os
import re
import tomllib
from dataclasses import asdict, dataclass, field
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

DEFAULT_BT = ["ir_38", "wv_63", "wv_73", "ir_87", "ir_105", "ir_123"]
DEFAULT_SOLAR = ["vis_06", "nir_16"]


@dataclass
class DataCfg:
    cube: str = "data/cube.zarr"
    flashes: str = "data/flashes"
    work: str = "work"
    storage_options: dict = field(default_factory=dict)


@dataclass
class TargetCfg:
    lead_minutes: int = 60          # target window (T, T + lead]; T = end of the FCI repeat cycle
    radius_px: int = 2              # dilation of flashes: "lightning within radius of the pixel"
    past_minutes: int = 30          # past-lightning input window (T - past, T]
    min_confidence: float = 0.0     # drop LI flashes with flash_filter_confidence below this
    initiation_radius_px: int = 8   # a positive with no flash within this radius in (T - past, T] is an "initiation"


@dataclass
class FeatureCfg:
    bt: list = field(default_factory=lambda: list(DEFAULT_BT))           # brightness temperatures (K)
    solar: list = field(default_factory=lambda: list(DEFAULT_SOLAR))     # reflectances (%), daytime only, 1 km -> 2 km
    frames: int = 4                 # current scan + 3 previous (10, 20, 30 min earlier)
    trends: list = field(default_factory=lambda: [10, 30])  # explicit BT changes over these lags (minutes): cooling rates
    past_lightning: bool = True     # give the model the lightning of the last `past_minutes`
    past_near_px: int = 8           # ... and "any flash within this radius" (0: off)
    sun: bool = True                # cos(solar zenith) as an input (tells day from night)


@dataclass
class SplitCfg:
    train: list = field(default_factory=list)    # [[start_day, end_day], ...] inclusive, UTC days
    val: list = field(default_factory=list)
    test: list = field(default_factory=list)
    buffer_days: int = 1            # days kept out between periods of different splits
    hours: list = field(default_factory=lambda: [0, 24])  # use slots in [h0, h1) UTC (e.g. [6, 22])


@dataclass
class SampleCfg:
    patch: int = 128                # training patches, pixels
    stride_minutes: int = 20        # sample every n minutes (neighbouring slots are nearly identical)
    neg_per_pos: float = 1.0        # patches without lightning per patch with lightning
    max_pos_per_scene: int = 6      # patches around lightning per scene (spread over the lightning)
    max_patches: int = 200000
    seed: int = 0


@dataclass
class ModelCfg:
    base: int = 32                  # channels of the first U-Net level
    depth: int = 4                  # number of down-sampling steps
    dropout: float = 0.1


@dataclass
class TrainCfg:
    epochs: int = 30
    batch: int = 16
    lr: float = 1e-3
    weight_decay: float = 1e-4
    warmup_epochs: int = 1
    patience: int = 6               # early stopping on the validation score
    augment: bool = True            # flips (physics does not care about the orientation of a storm)
    workers: int = 2
    seed: int = 42
    device: str = "auto"            # auto | cuda | mps | cpu


@dataclass
class EvalCfg:
    stride_minutes: int = 10        # evaluate every slot of the test period
    bootstrap: int = 1000           # day-block bootstrap resamples for confidence intervals
    margin_px: int = 8              # ignore the area border (incomplete neighbourhoods)


@dataclass
class OpsCfg:
    interval_seconds: int = 60          # how often `fcibolt live` looks for a new scan
    li_source: str = "datastore"        # "datastore" (fetch-li) or a folder of LFL files (testing / local feed)
    max_age_minutes: float = 60.0       # do not issue forecasts from scans older than this (0: no limit)
    stale_minutes: float = 25.0         # the viewer / monitor flag the service as stale after this
    verify_every_minutes: int = 60
    web_dir: str = ""                   # default: <work>/web
    keep_frames: int = 12               # forecasts kept in the viewer (12 = 2 hours)
    web_resolution: float = 0.02        # degrees, for the map overlay
    polygon_threshold: float = 0.0      # 0: the model's calibrated warning threshold
    min_area_px: int = 4                # drop warning specks smaller than this


@dataclass
class AlertsCfg:
    sites: list = field(default_factory=list)   # [{name, lon, lat, radius_km, threshold (0: model's), notify: [log, webhook, telegram, email]}]
    clear_after: int = 3                # all-clear after this many forecasts below threshold (3 = 30 min rule)
    observed_minutes: int = 10          # also warn when LI saw a flash within the radius in the last n minutes
    webhook_url: str = ""
    telegram_token: str = ""
    telegram_chat_id: str = ""
    smtp_host: str = ""
    smtp_port: int = 587
    smtp_user: str = ""
    smtp_password: str = ""
    email_from: str = ""
    email_to: str = ""


@dataclass
class Config:
    data: DataCfg = field(default_factory=DataCfg)
    target: TargetCfg = field(default_factory=TargetCfg)
    features: FeatureCfg = field(default_factory=FeatureCfg)
    split: SplitCfg = field(default_factory=SplitCfg)
    sample: SampleCfg = field(default_factory=SampleCfg)
    model: ModelCfg = field(default_factory=ModelCfg)
    train: TrainCfg = field(default_factory=TrainCfg)
    eval: EvalCfg = field(default_factory=EvalCfg)
    ops: OpsCfg = field(default_factory=OpsCfg)
    alerts: AlertsCfg = field(default_factory=AlertsCfg)

    # ------------------------------------------------------------------ paths
    @property
    def web_path(self) -> Path:
        return Path(self.ops.web_dir) if self.ops.web_dir else self.work / "web"

    @property
    def work(self) -> Path:
        return Path(self.data.work)

    @property
    def labels_path(self) -> Path:
        return self.work / "labels.zarr"

    @property
    def patches_path(self) -> Path:
        return self.work / "patches"

    # ------------------------------------------------------------------ io
    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Config":
        c = cls()
        for sec, val in (d or {}).items():
            if not hasattr(c, sec):
                raise ValueError(f"unknown config section [{sec}]")
            obj = getattr(c, sec)
            for k, v in val.items():
                if not hasattr(obj, k):
                    raise ValueError(f"unknown config key [{sec}] {k}")
                setattr(obj, k, v)
        c.validate()
        return c

    @classmethod
    def load(cls, path: str | Path) -> "Config":
        text = Path(path).read_text()
        text = re.sub(r"\$\{(\w+)\}", lambda m: os.environ.get(m.group(1), ""), text)
        return cls.from_dict(tomllib.loads(text))

    def copy(self) -> "Config":
        return copy.deepcopy(self)

    # ------------------------------------------------------------------ checks
    def validate(self) -> None:
        t = self.target
        if t.lead_minutes <= 0 or t.lead_minutes % 10:
            raise ValueError("target.lead_minutes must be a positive multiple of 10")
        if t.past_minutes < 0 or t.past_minutes % 10:
            raise ValueError("target.past_minutes must be a multiple of 10")
        if self.features.frames < 1:
            raise ValueError("features.frames must be >= 1")
        for lag in self.features.trends:
            if lag % 10 or not 0 < lag <= 10 * (self.features.frames - 1):
                raise ValueError(f"features.trends: {lag} min needs a scan {lag} min earlier (frames = {self.features.frames})")
        if self.sample.patch % (2 ** self.model.depth):
            raise ValueError(f"sample.patch must be a multiple of 2**model.depth = {2 ** self.model.depth}")
        periods = {s: parse_periods(getattr(self.split, s)) for s in ("train", "val", "test")}
        names = [s for s in periods if periods[s]]
        for i, a in enumerate(names):
            for b in names[i + 1:]:
                for p in periods[a]:
                    for q in periods[b]:
                        gap = max((q[0] - p[1]).days, (p[0] - q[1]).days) - 1
                        if gap < self.split.buffer_days:
                            raise ValueError(f"split periods {a} {p} and {b} {q} are closer than buffer_days={self.split.buffer_days}: "
                                             "neighbouring days share weather systems, which leaks information")

    def split_of(self, t: datetime) -> str | None:
        """'train', 'val', 'test' or None for a time (by its UTC day and hour)."""
        h0, h1 = self.split.hours
        if not (h0 <= t.hour < h1):
            return None
        d = t.date()
        for s in ("train", "val", "test"):
            for a, b in parse_periods(getattr(self.split, s)):
                if a <= d <= b:
                    return s
        return None


def parse_periods(periods) -> list[tuple[date, date]]:
    out = []
    for p in periods or []:
        a, b = (p, p) if isinstance(p, str) else p
        a, b = date.fromisoformat(str(a)), date.fromisoformat(str(b))
        if b < a:
            raise ValueError(f"period {p}: end before start")
        out.append((a, b))
    return out


def utc(t) -> datetime:
    if isinstance(t, datetime):
        return t if t.tzinfo else t.replace(tzinfo=timezone.utc)
    s = str(t).strip()
    if s.startswith("now"):
        m = re.fullmatch(r"now(?:-(\d+)([mhd]))?", s)
        if not m:
            raise ValueError(f"bad time {t!r}")
        now = datetime.now(timezone.utc)
        if m.group(1):
            now -= timedelta(**{{"m": "minutes", "h": "hours", "d": "days"}[m.group(2)]: int(m.group(1))})
        return now
    import numpy as np

    if isinstance(t, np.datetime64):
        s = str(t.astype("datetime64[s]"))
    d = datetime.fromisoformat(s.replace("Z", "+00:00"))
    return d if d.tzinfo else d.replace(tzinfo=timezone.utc)


TEMPLATE = '''# fcibolt experiment: next-hour lightning from MTG FCI (inputs) and MTG LI (truth)
# Paths may use ${ENV_VARS}. All times UTC.

[data]
cube = "data/greece.zarr"        # fcicube cube with the channels below (2 km group; vis_06/nir_16 from 1 km)
flashes = "data/flashes"         # LI flashes, written by: fcibolt fetch-li
work = "work"                    # labels, patches, runs, reports

[target]
lead_minutes = 60                # predict: any LI flash in (T, T+60 min], T = end of the FCI scan
radius_px = 2                    # ... within 2 pixels (~6-8 km over Greece) of the pixel
past_minutes = 30                # input: LI flashes in (T-30 min, T] (known at prediction time)
min_confidence = 0.0             # LI flash_filter_confidence threshold (0 keeps all)
initiation_radius_px = 8         # positives with no flash within 8 px in the past window = "new lightning"

[features]
bt = ["ir_38", "wv_63", "wv_73", "ir_87", "ir_105", "ir_123"]
solar = ["vis_06", "nir_16"]     # daytime only; set [] for a day/night-uniform model
frames = 4                       # scans at T, T-10, T-20, T-30 min
trends = [10, 30]                # + brightness-temperature changes over 10 and 30 min (cooling rates)
past_lightning = true
past_near_px = 8                 # + "a flash within 8 px in the past window"
sun = true

[split]                          # whole UTC days; >= buffer_days between periods of different splits
train = [["2025-05-01", "2025-07-25"], ["2025-08-05", "2025-08-31"]]
val   = [["2025-07-28", "2025-08-02"], ["2025-09-03", "2025-09-12"]]
test  = [["2025-09-15", "2025-10-15"]]
buffer_days = 1
hours = [0, 24]

[sample]
patch = 128
stride_minutes = 20
neg_per_pos = 1.0
max_pos_per_scene = 6
max_patches = 200000
seed = 0

[model]
base = 32
depth = 4
dropout = 0.1

[train]
epochs = 30
batch = 16
lr = 0.001
weight_decay = 0.0001
warmup_epochs = 1
patience = 6
augment = true
workers = 2
seed = 42
device = "auto"

[eval]
stride_minutes = 10
bootstrap = 1000
margin_px = 8

# ---------------------------------------------------------------- operations (fcibolt live / serve)
[ops]
interval_seconds = 60
li_source = "datastore"          # or a folder that receives LI LFL files
max_age_minutes = 60             # never forecast from scans older than this
stale_minutes = 25               # viewer and monitor turn red after this
verify_every_minutes = 60
keep_frames = 12                 # viewer animation: last 12 forecasts (2 h)
web_resolution = 0.02            # degrees
polygon_threshold = 0            # 0: the model's calibrated threshold
min_area_px = 4

[alerts]
clear_after = 3                  # all clear after 3 forecasts (30 min) below the threshold
observed_minutes = 10            # also alert when LI saw a flash within the radius in the last 10 min
webhook_url = "${ALERT_WEBHOOK_URL}"
telegram_token = "${TELEGRAM_BOT_TOKEN}"
telegram_chat_id = "${TELEGRAM_CHAT_ID}"
smtp_host = "${SMTP_HOST}"
smtp_port = 587
smtp_user = "${SMTP_USER}"
smtp_password = "${SMTP_PASSWORD}"
email_from = "${ALERT_EMAIL_FROM}"
email_to = "${ALERT_EMAIL_TO}"

[[alerts.sites]]
name = "Athens OAKA stadium"
lon = 23.787
lat = 38.036
radius_km = 10
threshold = 0                    # 0: the model's threshold
notify = ["log", "webhook", "telegram"]

[[alerts.sites]]
name = "Thessaloniki port"
lon = 22.93
lat = 40.63
radius_km = 15
threshold = 0.4
notify = ["log", "email"]
'''
