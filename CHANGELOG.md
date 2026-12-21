# Changelog

## 0.2.0 (2026-12)

Operations.

- Warning areas as GeoJSON polygons (lon/lat, probability, area, validity) for every forecast.
- Alerts for sites: warning / all-clear state machine (30-min rule, observed LI flashes also count),
  log, webhook, Telegram and e-mail; failures never stop the service.
- `fcibolt live`: the service loop (new scan → forecast → publish; hourly labels → verify →
  monitor), status file, stale detection, clean shutdown.
- `fcibolt serve` map viewer (Leaflet: probability overlay, warning polygons, sites, animation,
  stale banner) and `monitor.html` (latency, gaps, live vs test scores, live reliability, alerts).
- `fcibolt publish` for one scan; `ops_log.csv` latency log; verification rows carry hit/miss
  counts so days aggregate exactly.
- Docker image (CPU PyTorch) and `deploy/docker-compose.yml` (fcicube watcher + live + web).

## 0.1.0 (2026-12)

First release.

- Data: LI Lightning Flashes reader and Data Store fetcher (only BODY files), daily Parquet store
  with an explicit coverage log; `li-days` to pick FCI days by lightning.
- Labels on the fcicube grid with one timing rule (T = end of scan; inputs ≤ T < targets), unknown
  where LI data are missing; `check` overlay for alignment.
- Features: brightness temperatures, daytime reflectances (1 km → 2 km), 4 scans of history,
  cos(solar zenith), past lightning.
- Model: residual U-Net (GroupNorm, SiLU, dropout), normalisation inside the checkpoint; training
  with AdamW, warm-up + cosine, early stopping on validation loss.
- Baselines: climatology, persistence, LightGBM.
- Calibration (isotonic) and thresholds on validation; full-scene test evaluation with day-block
  bootstrap, initiation scores, reliability / precision-recall / performance diagrams, verdict.
- `predict` (Zarr, PNG, COG) and `verify` (scoring of stored forecasts once LI catches up).
- Synthetic world (fcicube cube + LFL-like files) and `fcibolt demo`; leakage tests.
