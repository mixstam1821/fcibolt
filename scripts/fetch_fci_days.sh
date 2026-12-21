#!/usr/bin/env bash
# Ingest whole UTC days of FCI into the cube, one day after the other (resumable: fcicube skips
# what is already there). Usage:  scripts/fetch_fci_days.sh days.txt data/greece.zarr [parallel]
set -euo pipefail
DAYS=${1:?days file (fcibolt li-days --out days.txt)}
CUBE=${2:?cube path}
PAR=${3:-3}
while read -r d; do
  [ -z "$d" ] && continue
  echo "=== $d"
  # the 30 min before midnight are needed as history for the first forecasts of the day
  fcicube ingest -s "$CUBE" --start "$(date -u -d "$d -30 minutes" +%Y-%m-%dT%H:%MZ)" --end "${d}T23:50Z" --parallel "$PAR"
done < "$DAYS"
