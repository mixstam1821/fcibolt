#!/usr/bin/env bash
# usage: fetch_fci_days2.sh days.txt cube.zarr [parallel] [workers]
set -uo pipefail
DAYS=${1:?}; CUBE=${2:?}; PAR=${3:-6}; WRK=${4:-8}
while read -r d; do
  [ -z "$d" ] && continue
  echo "=== $d $(date +%H:%M)"
  fcicube ingest -s "$CUBE" --start "$(date -u -d "$d -30 minutes" +%Y-%m-%dT%H:%MZ)" --end "${d}T23:50Z" --parallel "$PAR" --workers "$WRK" || echo "WARNING: some slots failed on $d"
done < "$DAYS"
echo "ALL DONE $(date)"
