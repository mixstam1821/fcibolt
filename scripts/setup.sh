#!/usr/bin/env bash
# One-time setup: virtual environment, packages, trained U-Net.
set -euo pipefail
cd "$(dirname "$0")/.."
MODEL_URL="${MODEL_URL:-https://github.com/mixstam1821/fcibolt/releases/download/model-v1/fcibolt-model.zip}"

python3 -c 'import sys; sys.exit(sys.version_info < (3, 11))' || { echo "Python 3.11 or newer is needed"; exit 1; }
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
if [ "$(uname)" = Linux ]; then       # CPU build: much smaller than the default CUDA one
  pip install torch --index-url https://download.pytorch.org/whl/cpu
fi
pip install "fcicube[all]" || pip install "fcicube[all] @ git+https://github.com/mixstam1821/fcicube"
pip install -e .

echo "Downloading the model..."
python - "$MODEL_URL" <<'PY'
import io, sys, urllib.request, zipfile
data = urllib.request.urlopen(sys.argv[1]).read()
zipfile.ZipFile(io.BytesIO(data)).extractall("live")
PY
echo "Setup done. Now run: scripts/run_live.sh"
