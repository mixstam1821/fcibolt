#!/usr/bin/env bash
# Maintainer: pack the trained U-Net for a GitHub Release.  Usage: scripts/pack_model.sh <experiment folder>
set -euo pipefail
OUT="$PWD/fcibolt-model.zip"
cd "$1"
rm -f "$OUT"
zip "$OUT" work/runs/main/{best.pt,calibration.json,run.json}
echo "Upload $OUT to a release tagged model-v1"
