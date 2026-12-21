# The data: what, where, how much

fcibolt needs two free EUMETSAT datasets, both from the same satellite (Meteosat-12, MTG-I1, at 0°)
and both downloadable with one free EUMETSAT account.

| | **Inputs: FCI Level-1c** | **Truth: LI Lightning Flashes** |
|---|---|---|
| what | radiances of the imager, 16 channels, every 10 min | every lightning flash the Lightning Imager saw: time, lat, lon, confidence |
| Data Store collection | `EO:EUM:DAT:0662` (FCI L1c FDHSI, full disc, normal resolution) | `EO:EUM:DAT:0691` (LI Lightning Flashes - MTG - 0 degree) |
| short name | FCI-1C-RRAD-FDHSI-FD | LI-2-LFL |
| per product | one repeat cycle (10 min): ~40 strip files + 1 trailer, in a zip | one 10-min product: one BODY NetCDF (+ trailer, quick-looks) |
| downloaded by | **fcicube** (only the strips over your area) | **fcibolt fetch-li** (only the BODY file) |
| stored as | Zarr datacube (`data/greece.zarr`) | one Parquet per day (`data/flashes/2025-07-14.parquet`) |
| channels / variables used | `ir_38 wv_63 wv_73 ir_87 ir_105 ir_123` (2 km), `vis_06 nir_16` (1 km, daytime) | `latitude`, `longitude`, `flash_time`, `flash_filter_confidence` |

The LI flash product has been delivered since July 2024 (pre-operationally, operationally since
31 October 2024), and FCI was declared operational in December 2024. Check what the archive holds
for your period with `fcicube search --start ... --end ...` before planning.

## Account and keys

1. Register (free) at <https://eoportal.eumetsat.int>.
2. Copy your key and secret from <https://api.eumetsat.int/api-key/>.
3. `export EUMETSAT_CONSUMER_KEY=...  EUMETSAT_CONSUMER_SECRET=...`
   (both fcicube and fcibolt read these; never put them in a file you commit).

## Which period

Thunderstorms over Greece and the Eastern Mediterranean: mostly **May–October** over land, and
**September–January** over the sea. A model needs both, so plan around a full year if you can.

A plan that gives an honest answer about unseen data:

| split | period | why |
|---|---|---|
| train | 2025-04-01 … 2025-09-30, minus the validation days | one full warm season |
| val | ~1 week per month taken out of the same season (with a 1-day gap on each side) | calibration, threshold, early stopping |
| test | **2026-05-01 … 2026-09-30** | a **different year**: no shared weather systems with training. Look at it **once**, at the end. |
| (optional) test 2 | the same months over another area, e.g. Italy | does it transfer to other terrain? |

## How much to download

FCI is the big one. Only the strips covering the area are downloaded, but each strip has the full
disc width and all 16 channels. For Greece (34–42°N, 19–30°E) that is about 5 of 40 strips per scan,
**roughly 30–40 MB per 10-minute scan, ~5 GB per day**. A whole season (150 days) would be ~0.75 TB.

Download **LI first** (small) and let lightning choose the FCI days:

```bash
fcibolt fetch-li -c experiment.toml --start 2025-04-01T00:00Z --end 2025-10-01T00:00Z
fcibolt li-days  -c experiment.toml --min-flashes 200 --quiet-fraction 0.25 --out days.txt
scripts/fetch_fci_days.sh days.txt data/greece.zarr 3
```

That keeps every day with lightning in the area plus a quarter as many quiet days (the model must
also learn when *not* to warn). Typically 60–90 days per season → 300–450 GB of downloads,
~0.1–0.2 TB stored. Start smaller (e.g. 20 stormy + 5 quiet days) to get the whole chain working.

The test season is downloaded the same way, later, into the same cube.

## Area

The cube's bounding box is the area. Larger areas give more storms per day (more training data per
GB downloaded) but more strips per scan. Greece + Aegean + Ionian (`bbox = [19, 34, 30, 42]`) is a
good start. The model itself is convolutional: once trained, it can be run on any area of a cube.

## What the files look like (for when something goes wrong)

- An LFL BODY file name: `W_XX-EUMETSAT-Darmstadt,IMG+SAT,MTI1+LI-2-LFL--FD--CHK-BODY--...nc`.
  fcibolt reads `latitude`, `longitude`, `flash_time` (seconds since 2000-01-01, decoded from the
  file's own `units`) and `flash_filter_confidence`. If a file does not read, run
  `ncdump -h <file>` (or `python -c "import xarray as xr; print(xr.open_dataset('<file>'))"`) and
  compare the variable names with `fcibolt/li.py` (`read_lfl`).
- Coverage: every LI product read is recorded in `data/flashes/_coverage/<day>.json`. A 10-minute
  period with no product is **unknown**, and forecasts whose windows touch it are not used.

## Licence

EUMETSAT data are free for these uses under the EUMETSAT data policy; acknowledge EUMETSAT when
you publish results or images. Do not redistribute the raw data in the repository.
