#!/usr/bin/env bash
# Download new scans, forecast with the U-Net, serve the map. Ctrl-C stops everything.
set -euo pipefail
cd "$(dirname "$0")/../live"
source ../.venv/bin/activate
PORT="${PORT:-8080}"

[ -f ~/.eumetsat_keys ] && source ~/.eumetsat_keys
if [ -z "${EUMETSAT_CONSUMER_KEY:-}" ] || [ -z "${EUMETSAT_CONSUMER_SECRET:-}" ]; then
  echo "Free EUMETSAT keys needed: https://api.eumetsat.int/api-key/"
  read -rp "Consumer key: " EUMETSAT_CONSUMER_KEY
  read -rsp "Consumer secret: " EUMETSAT_CONSUMER_SECRET; echo
  (umask 077; printf 'export EUMETSAT_CONSUMER_KEY=%q\nexport EUMETSAT_CONSUMER_SECRET=%q\n' \
     "$EUMETSAT_CONSUMER_KEY" "$EUMETSAT_CONSUMER_SECRET" > ~/.eumetsat_keys)
fi
export EUMETSAT_CONSUMER_KEY EUMETSAT_CONSUMER_SECRET
[ -f work/runs/main/best.pt ] || { echo "No model. Run scripts/setup.sh first."; exit 1; }

# one copy at a time, so taking over a leftover cube lock is safe
if command -v flock >/dev/null; then
  exec 9>.run.lock
  flock -n 9 || { echo "Already running."; exit 1; }
fi

[ -d data/greece.zarr ] || fcicube init -s data/greece.zarr --bbox=19,34,30,42 \
  --start "$(python -c 'from datetime import *; print((datetime.now(timezone.utc)-timedelta(days=1)).strftime("%Y-%m-%dT00:00Z"))')" \
  --channels ir_38,wv_63,wv_73,ir_87,ir_105,ir_123,vis_06,nir_16

echo "Getting the last 90 minutes of data (a few minutes)..."
fcicube ingest -s data/greece.zarr --start now-90m || echo "Some scans failed; continuing."
fcibolt live -c experiment.toml --model unet --once   # first forecast, creates the map page

trap 'kill 0' EXIT
fcicube watch -s data/greece.zarr --backfill-hours 2 --force-lock &
fcibolt serve -c experiment.toml --port "$PORT" &
echo "Map: http://localhost:$PORT/index.html"
fcibolt live -c experiment.toml --model unet
