# fcibolt ⚡

**Next-hour lightning nowcasting from Meteosat Third Generation, trained on the satellite's own
Lightning Imager, and verified the way operational forecasts are verified.**

For every 2 km pixel over your area, fcibolt gives the probability that lightning will occur nearby
in the next 60 minutes, computed from what MTG's imager (FCI) saw in the last 30 minutes. It works
day and night, over land and sea, without radar.

```
FCI scans T−30…T (fcicube) ─┐
                            ├─▶ U-Net (+ LightGBM) ─▶ calibrated P(lightning in T…T+60 min) ─▶ Zarr / COG / PNG
LI flashes T−30…T ──────────┘                                         │
                                                                       ▼ an hour later
LI flashes T…T+60 (the truth) ─────────────────────────────▶ verify: CSI, POD, FAR, BSS vs persistence
```

## Is this new?

The idea is proven, which is good news: it is known to work. NOAA/CIMSS **LightningCast** (Cintineo
et al., 2022, *Weather and Forecasting*) trained a U-Net on GOES-16 imager channels to predict the
next hour of lightning seen by the GOES Lightning Mapper, it is being transitioned to NOAA operations, and it is distributed as free software (CSPP Geo).
CIMSS has also run its GOES-trained model on MTG FCI data.

What fcibolt adds:

- **Native MTG.** It is trained on FCI and verified on the MTG **Lightning Imager**. Both
  instruments are on the same satellite and see the same cloud tops, and both are free from EUMETSAT.
- **Your region.** Train it on Greece and the Mediterranean (or anywhere in the MTG disc) with your
  own data, in one reproducible pipeline.
- **Open and complete.** Data download, datacube, labels, training, baselines, calibration,
  evaluation, real-time prediction and verification, all in one place and all tested.
- **Evaluation built against self-deception.** See [docs/VALIDATION.md](docs/VALIDATION.md).

## Why you can trust (or distrust) the numbers

Most ML weather models that look great on paper fail on new data, for reasons that have nothing to
do with the network. fcibolt closes each of these traps in code and in tests:

| trap | what fcibolt does |
|---|---|
| random splits share storms between train and test | splits are whole days, with buffer days; the test is ideally another year |
| the future leaks into the inputs | one timing rule (T = end of scan, inputs ≤ T < target), tested pixel by pixel |
| missing truth counted as "no lightning" | missing LI periods are *unknown* and excluded |
| scored on hand-picked samples | the test runs on every full scene, at the real base rate |
| no baseline | always compared with climatology, persistence and LightGBM |
| tuned on the test set | calibration, threshold and early stopping use validation only |
| a few lucky days | 95 % intervals from resampling whole days; a per-day plot |
| easy cases hide the hard ones | new lightning (storms that have not flashed yet) is scored separately |
| overconfident probabilities | isotonic calibration, reliability diagram, Brier skill score |
| works only in the notebook | `predict` + `verify`: real forecasts, scored after the fact, continuously |

## Quick start (no download, any laptop)

```bash
pip install "fcicube[all]"     # or: pip install git+https://github.com/mixstam1821/fcicube
pip install -e .
fcibolt demo demo              # the whole pipeline on a synthetic world: ~45 min on a 2-core CPU
fcibolt demo quick --days 15 --epochs 2 --base 8    # a 6-minute smoke run
```

The demo writes a synthetic FCI cube and synthetic LI products, in the real formats. Its storms
grow, cool and start flashing 5–20 minutes after their tops pass 236 K. It also has failed storms,
cold cirrus that never flashes, random lightning and missing LI files. Then it runs every real step:
labels, patches, baselines, U-Net training, calibration, test evaluation, prediction and
verification. The report is at `demo/work/runs/main/eval_test/report.md`.

## Results on the synthetic demo

These are **synthetic** results. They prove that the chain works and that the evaluation is strict.
They say nothing yet about real weather: your real-data test does. Test period: 6 days never seen
in training, 393 full scenes, every 10 min, base rate 0.9 % of pixels. Reproduce it with
`fcibolt demo demo` (30 days, 20 epochs). The full report is in [docs/demo_report.md](docs/demo_report.md).

| model | Brier skill | AP | CSI | POD | FAR | POD **new** lightning |
|---|---|---|---|---|---|---|
| **U-Net + LightGBM** | **0.540** [0.491, 0.590] | **0.717** | **0.513** | 0.682 | 0.326 | 0.457 |
| U-Net | 0.510 [0.473, 0.549] | 0.686 | 0.495 | 0.660 | 0.336 | **0.499** |
| LightGBM | 0.508 [0.436, 0.574] | 0.674 | 0.494 | 0.643 | 0.320 | 0.341 |
| persistence | 0.231 [0.152, 0.310] | 0.299 | 0.281 | 0.394 | 0.504 | 0.000 |

The verdict against the best baseline (LightGBM), from a paired day-block bootstrap:

- the **U-Net alone** is *not distinguishable* overall (AP +0.012 [−0.037, +0.065]), but **better
  at new lightning** (POD +0.157 [+0.116, +0.185]);
- the **ensemble** is **better on every score**: AP +0.043 [+0.017, +0.073], BSS +0.032
  [+0.011, +0.057], CSI +0.020 [+0.007, +0.033], new-lightning POD +0.116 [+0.101, +0.128].

The report shows a tie as a tie. A first version of the U-Net, with raw frames only and fewer
patches, lost to LightGBM on validation and on test, and the report said exactly that. Two standard
fixes followed: explicit cooling rates as inputs, and more training scenes. They were confirmed on
validation (U-Net CSI 0.459 → 0.547) before the test ran again. Strictly, that is a second look at
the same test days. With real data, keep a fresh test season for the final claim
([docs/VALIDATION.md](docs/VALIDATION.md), trap 6).

![a new-lightning case: persistence sees nothing, the U-Net catches both new storms](docs/img/case_20260626_1820.png)

| | |
|---|---|
| ![precision-recall and performance diagram](docs/img/pr_performance.png) | ![reliability](docs/img/reliability.png) |


## Real data

You need a free EUMETSAT account. Then follow **[docs/GUIDE.md](docs/GUIDE.md)** step by step:

1. `fcibolt fetch-li`: LI Lightning Flashes (`EO:EUM:DAT:0691`) for a season (small);
2. `fcibolt li-days`: rank days by lightning, then fetch FCI for those days with **fcicube**;
3. `fcibolt labels` and `fcibolt check`: **look** at flashes over clouds before trusting anything;
4. `fcibolt dataset`, `baselines`, `train` (GPU), `calibrate`, `evaluate --split val`;
5. `fcibolt evaluate --split test`: once, at the end;
6. `fcibolt predict` / `fcibolt live` and `fcibolt verify`: forecasts on new data, scored
   once the truth arrives.

What data, where, how much: **[docs/DATA.md](docs/DATA.md)**. Model card template:
**[docs/MODEL_CARD.md](docs/MODEL_CARD.md)**.

## In production

`fcibolt live` runs the service. For every new FCI scan it:
- forecasts, and writes the warning areas as **GeoJSON polygons**;
- updates the **map viewer** (`fcibolt serve`: Leaflet map, warning areas, animation, stale banner);
- sends **alerts for your sites** (warning and 30-min all-clear, by log, webhook, Telegram or e-mail);
- logs the latency.

Every hour it verifies the past forecasts against LI and refreshes a **monitoring page**: latency,
gaps, and live scores against test scores. `deploy/docker-compose.yml` runs it all: the fcicube
watcher, the live service and the web server. See **[docs/OPERATIONS.md](docs/OPERATIONS.md)**.

![viewer](docs/img/viewer.png)

## Commands

| command | what it does |
|---|---|
| `init-config` | write a commented `experiment.toml` |
| `fetch-li` / `ingest-li` | LI flashes from the Data Store (BODY files only) / from local files → daily Parquet + coverage log |
| `li-days` | days ranked by lightning in the area (choose which FCI days to download) |
| `labels` | past (input) and next-hour (target) lightning on the cube grid |
| `check` | flashes drawn on an FCI scan, with an alignment score |
| `dataset` | training/validation patches and normalisation statistics |
| `baselines` | climatology, persistence and LightGBM, fitted on the training period |
| `train` | the U-Net (CUDA / Apple / CPU) |
| `calibrate` | isotonic calibration and CSI-optimal thresholds, on validation |
| `evaluate` | full-scene scores, bootstrap intervals, figures, verdict |
| `predict` | probability maps for new scans (Zarr, PNG, COG); U-Net or ensemble |
| `verify` | scores stored forecasts once their next hour of LI data is in |
| `publish` | one forecast published everywhere: polygons, viewer, alerts, latency log |
| `live` | the service loop: forecast every new scan, publish, alert, verify, monitor |
| `monitor` | write the monitoring page |
| `serve` | the map viewer and the monitor page over HTTP |
| `demo` | everything above on a synthetic world |

## Model

The model is a residual U-Net: GroupNorm, SiLU and spatial dropout, 4 levels, ~10 M parameters at
`base = 32`.

Its inputs are:
- per scan, 6 brightness temperatures (3.8–12.3 µm) and, by day, 0.6 and 1.6 µm reflectances;
- 4 scans (T−30 … T), plus explicit cooling rates over 10 and 30 minutes;
- cos(solar zenith);
- the LI flashes of the last 30 minutes, as counts and as "any flash within 8 px".

Training uses binary cross-entropy, AdamW, warm-up + cosine decay, flips, and early stopping on the
validation loss. The input normalisation is stored inside the checkpoint. The output is calibrated
with isotonic regression on validation scenes.

The **ensemble** (mean of the calibrated U-Net and LightGBM, calibrated again) is evaluated next to
both, and `predict` uses it when it is available. The report shows which one actually wins on your data.

## The family

- [fcirgb](https://github.com/mixstam1821/fcirgb): fast FCI RGB composites (Rust + Python);
- [fcicube](https://github.com/mixstam1821/fcicube): FCI → cloud-optimised Zarr datacubes. fcibolt
  reads its cubes;
- **fcibolt**: lightning nowcasting on top of them.

## References

- Cintineo, J. L., Pavolonis, M. J., Sieglaff, J. M. (2022). ProbSevere LightningCast: a
  deep-learning model for satellite-based lightning nowcasting. *Weather and Forecasting* 37(7),
  1239–1257. doi:10.1175/WAF-D-22-0019.1
- Leinonen, J., Hamann, U., Germann, U. (2022). Seamless lightning nowcasting with
  recurrent-convolutional deep learning. *Artificial Intelligence for the Earth Systems* 1(4).
- EUMETSAT, MTG LI Level-2 Product User Guide; MTG FCI L1 Product User Guide.

Data: © EUMETSAT. MIT licence © Michael Stamatis.
