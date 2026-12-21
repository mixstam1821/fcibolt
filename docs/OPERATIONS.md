# Running fcibolt as a service

Once a model has passed its test (GUIDE steps 1–13), this is how it runs every day, unattended.

```
fcicube watch ──▶ FCI cube ──┐
                             ├─▶ fcibolt live ──▶ predictions.zarr        (all forecasts, cube grid)
LI (Data Store) ─▶ flashes ──┘        │        ├─▶ warnings/*.geojson     (warning areas, lon/lat)
                                      │        ├─▶ web/ (viewer)  ◀── fcibolt serve :8080
                                      │        ├─▶ alerts: log / webhook / Telegram / e-mail
                                      │        └─▶ ops_log.csv            (latency of every forecast)
                                      └─ hourly: labels → verify → monitor.html, verification.csv
```

## 1. What one forecast produces (`fcibolt publish`, done by `live` for every new scan)

| output | where | for |
|---|---|---|
| probabilities (0–100 %) | `work/predictions.zarr` (same grid and time axis as the cube) | archive, analysis, `verify` |
| warning areas | `work/warnings/warnings_YYYYMMDD_HHMM.geojson` | apps, GIS, other services |
| map overlay + index | `work/web/frames/`, `work/web/latest.json` | the viewer |
| alert state per site | `work/alerts_state.json`, `work/alerts.log` | notifications |
| latency row | `work/ops_log.csv` | the monitor |

**Warning areas** are the connected regions where P ≥ threshold. The threshold is the model's
calibrated one, chosen on validation (or `ops.polygon_threshold`). Regions smaller than
`ops.min_area_px` pixels are dropped. Each polygon (GeoJSON, lon/lat, RFC 7946) carries
`max_probability`, `mean_probability`, `area_km2`, the peak position, the scan it comes from, the
validity (`valid_from`, `valid_to`), the issue time and the model.

Try it on any past scan:

```bash
fcibolt publish -c experiment.toml --time 2025-09-20T14:00Z
```

## 2. Alerts for places

Sites go in the experiment file:

```toml
[alerts]
clear_after = 3               # all clear after 3 forecasts (30 min) below the threshold
observed_minutes = 10         # LI flashes within the radius in the last 10 min also raise a warning
webhook_url = "${ALERT_WEBHOOK_URL}"
telegram_token = "${TELEGRAM_BOT_TOKEN}"
telegram_chat_id = "${TELEGRAM_CHAT_ID}"

[[alerts.sites]]
name = "Athens OAKA stadium"
lon = 23.787
lat = 38.036
radius_km = 10
threshold = 0                 # 0: the model's threshold; or e.g. 0.2 to warn earlier (more false alarms)
notify = ["log", "webhook", "telegram"]
```

**Rules:** a site goes to **warning** when the forecast probability anywhere within its radius
reaches the threshold, or when LI saw a flash there in the last `observed_minutes`. It goes back to
**clear** only after `clear_after` forecasts below the threshold. That is the 30-minute rule used
by lightning-safety plans, and it prevents on/off flapping. A message is sent only when the state
changes.

| channel | setup |
|---|---|
| `log` | always works: one JSON line per alert in `work/alerts.log` |
| `webhook` | `ALERT_WEBHOOK_URL`: a JSON POST with site, state, probability, validity, observed flashes (for Slack/Teams/n8n/your API) |
| `telegram` | create a bot with @BotFather → `TELEGRAM_BOT_TOKEN`; send it a message, then read your chat id from `https://api.telegram.org/bot<token>/getUpdates` → `TELEGRAM_CHAT_ID` |
| `email` | `SMTP_HOST`, `SMTP_USER`, `SMTP_PASSWORD`, `ALERT_EMAIL_FROM`, `ALERT_EMAIL_TO` (STARTTLS, port 587) |

A failing channel is logged and reported in `alerts.log`, and never stops the service.

## 3. The live loop (`fcibolt live`)

Every `ops.interval_seconds` (60 s):

1. it fetches the last 40 min of LI flashes (`ops.li_source = "datastore"`, or a folder that
   receives LFL files);
2. if the cube has a scan that hasn't been forecast yet, and it is less than `ops.max_age_minutes`
   old, it forecasts and publishes it (section 1). Old scans are never forecast as if they were
   new, and an old map is never shown as current;
3. every `ops.verify_every_minutes` (60): it fetches 3 h of LI, rebuilds the labels of the recent
   forecasts, runs `verify` and regenerates `monitor.html`;
4. it writes `work/live_status.json`: `ok`, `degraded` (errors in this pass) or `stale` (no
   forecast for more than `ops.stale_minutes`). The viewer shows a red banner when stale, and the
   Docker health check turns unhealthy.

It stops cleanly on SIGTERM / Ctrl-C. `--once` runs one pass (for cron).

## 4. Viewer and monitor (`fcibolt serve`)

`fcibolt serve -c experiment.toml --port 8080`:

- **`/index.html`**: map (OpenStreetMap), the latest probability overlay, warning polygons
  (click: P, area, validity), sites coloured by state, an animation of the last `ops.keep_frames`
  forecasts, and a stale banner. It reloads `latest.json` every minute.
- **`/monitor.html`**: service state and errors; latency (median and 95th percentile; useful lead
  time = 60 min − latency); warned area per forecast; gaps; live verification per day (CSI, POD, FAR)
  against the test-period scores, with ⚠️ when the live score has dropped by more than 20 %; the live
  reliability curve; recent alerts.

The built-in server is fine for an intranet. For the internet, put the `work/web` folder behind
nginx/Caddy with HTTPS, or copy it to object storage (S3 + CloudFront); it is all static files.

## 5. Docker

```bash
cd deploy
cp .env.example .env                     # EUMETSAT keys + alert channels
mkdir -p data work
cp -r ~/lightning/work/runs ~/lightning/work/baselines work/   # the trained, tested run
docker compose up -d --build
docker compose logs -f live
```

- **Services:** `watcher` (fcicube, FCI → cube), `live` (forecasts, alerts, verification) and
  `web` (port 8080).
- **Images:** the `fcicube` image is built from `../../fcicube`, so keep both repositories side by
  side, or switch to a published image. The `fcibolt` image installs CPU PyTorch: forecasting needs
  no GPU.
- **Config:** `deploy/config/experiment.toml` must have the same `[features]` and `[target]` as
  training (fcibolt refuses otherwise). `deploy/config/cube.toml` must cover the same area.
- **Health:** `docker compose ps` shows `live` as unhealthy when it has been stale too long.

Without Docker, run three processes (systemd units or tmux):
`fcicube watch -c cube.toml`, `fcibolt live -c experiment.toml` and `fcibolt serve -c experiment.toml`.

## 6. Day-to-day operation

| when | what |
|---|---|
| first 2–4 weeks | **shadow mode**: run everything, send alerts only to yourself (`notify = ["log"]`), and compare live scores with the test scores on the monitor |
| daily | glance at the monitor: state ok, latency stable, no ⚠️ |
| a ⚠️ appears | check data first (gaps? LI missing?), then season/weather regime; do not lower thresholds blindly |
| each winter | retrain with the new season added; test on data the model has not seen; switch to the new run only if it wins on the test **and** in a few weeks of shadow running next to the current one |
| always | present it as decision support next to official warnings |

## 7. Latency, honestly

The forecast covers T to T+60 min, where T is the end of the scan. Measure in `ops_log.csv` how
long after T it is issued: that much of the hour is already gone. The FCI data come through the
Data Store, which adds delay; EUMETCast reception is faster, and fcicube can ingest its files with
`--local`. The LI flash product is not distributed via EUMETCast, so with `past_lightning = true`
the forecast also waits for LI from the Data Store. If that becomes the bottleneck, train a variant
with `past_lightning = false` and compare both on validation.
