# Step-by-step guide: from zero to a verified lightning nowcast

Every command takes the experiment file with `-c experiment.toml`. Run them from the folder that
holds it. Times are UTC. Each step says what to check before you go on: **don't skip the checks**,
because they are what makes the final numbers trustworthy.

---

## 0. Install

```bash
python -m venv .venv && source .venv/bin/activate
pip install "fcicube[all]"            # or: pip install git+https://github.com/mixstam1821/fcicube
pip install -e ".[test]"              # fcibolt, from this folder
pytest -q                             # all offline, ~3 min on a laptop
fcibolt demo demo                     # the whole chain on synthetic data, ~45 min on a 2-core CPU
                                      # (fcibolt demo quick --days 15 --epochs 2 --base 8: ~6 min)
```

**GPU (for real training):** install the PyTorch build that matches your CUDA *before* fcibolt, from
<https://pytorch.org/get-started/locally/>, e.g.
`pip install torch --index-url https://download.pytorch.org/whl/cu124`. Check it with
`python -c "import torch; print(torch.cuda.is_available())"`. A single 8–12 GB GPU is plenty.
Apple silicon (`mps`) works too. On a CPU, a real training run takes many hours (expect a day or more).

**Check:** `pytest` passes, and `demo/work/runs/main/eval_test/report.md` exists.

---

## 1. Keys and experiment file

```bash
export EUMETSAT_CONSUMER_KEY=...  EUMETSAT_CONSUMER_SECRET=...     # https://api.eumetsat.int/api-key/
fcibolt init-config experiment.toml
```

Edit `experiment.toml`:

- `[data] cube`: where the FCI cube will be, e.g. `data/greece.zarr`;
- `[split]`: the train / val / test periods (see [DATA.md](DATA.md), "Which period"). Keep the test
  period for the very end.

---

## 2. Create the FCI cube (empty)

```bash
fcicube init -s data/greece.zarr --bbox=19,34,30,42 --start 2025-04-01T00:00Z \
    --channels ir_38,wv_63,wv_73,ir_87,ir_105,ir_123,vis_06,nir_16
```

---

## 3. Lightning first: download LI, choose the days

```bash
fcibolt fetch-li -c experiment.toml --start 2025-04-01T00:00Z --end 2025-10-01T00:00Z
fcibolt li-days  -c experiment.toml --min-flashes 200 --quiet-fraction 0.25 --out days.txt
```

`fetch-li` downloads only the BODY file of each 10-minute LI product and keeps the flashes in and
around the cube's area. It is resumable: run it again and it skips what it has.

**Check:** `li-days` prints the stormiest days. Do they match storms you remember, e.g. from news
or from <https://www.meteo.gr>?

---

## 4. Download FCI for those days

```bash
scripts/fetch_fci_days.sh days.txt data/greece.zarr 3
fcicube info -s data/greece.zarr
```

This takes long, roughly 5 GB per day for Greece. It is resumable; leave it running (tmux / nohup).

**Check:** `fcicube info` shows the days, and `fcicube validate --deep` is OK.

---

## 5. Labels, and the most important check

```bash
fcibolt labels -c experiment.toml
fcibolt check  -c experiment.toml --time 2025-07-14T13:00Z      # a stormy time from li-days
```

Open the PNG. The red dots (flashes during the scan) **must sit on the coldest, whitest cloud
tops**, and the printed share "within 3 px of a top colder than 235 K" should be high (most of them).
If dots sit beside the clouds, or on clear sky, something is wrong with the time or position. Check
the file times and the grid before training anything. Look at 3–4 different times.

---

## 6. Training data and baselines

```bash
fcibolt dataset   -c experiment.toml       # patches from train and val periods only
fcibolt baselines -c experiment.toml       # climatology, persistence, LightGBM
```

**Check:** `dataset` reports thousands of training patches, about half around lightning. Then look
at `work/baselines/lightgbm.json`: the top features should be cloud-top temperature minima and
cooling rates. If a feature that couldn't be known at forecast time ranks first, stop and find out why.

---

## 7. Train the U-Net

```bash
fcibolt train -c experiment.toml --device cuda          # -> work/runs/main/best.pt
```

Watch `work/runs/main/history.csv`: the validation loss should fall, then flatten, and early
stopping ends the run. To try variants, give each its own run: `--run work/runs/base48`, after
changing `[model] base = 48`. Compare them on **validation** only (step 8 with `--split val`).

---

## 8. Calibrate on validation, then decide

```bash
fcibolt calibrate -c experiment.toml
fcibolt evaluate  -c experiment.toml --split val        # use this for all your decisions
```

Change the model, inputs or settings as often as you like, using `--split val`.

---

## 9. The test: once

```bash
fcibolt evaluate -c experiment.toml --split test
```

Read `work/runs/main/eval_test/report.md`:

| look at | good sign | bad sign |
|---|---|---|
| Verdict vs best baseline | AP/BSS difference interval above 0 | interval contains 0, or below 0 |
| POD new lightning | clearly > 0 (persistence: 0) | near 0: it only extrapolates existing storms |
| reliability.png | close to the diagonal | far above or below |
| daily.png | stable from day to day | a few days carry everything |
| test vs val scores | similar | test much worse: overfitting to the training season |

If the test result disappoints, **do not tune on it and re-run**. Write it down, form a hypothesis
(more data? more channels? another season?), and test the next idea on validation. A different
year's test set (or a new test year, later) is the honest way to try again.

---

## 10. Use it on new data

**A past time:**

```bash
fcibolt fetch-li -c experiment.toml --start 2026-08-10T12:00Z --end 2026-08-10T14:00Z
fcicube ingest -s data/greece.zarr --start 2026-08-10T12:00Z --end 2026-08-10T14:00Z
fcibolt predict -c experiment.toml --time 2026-08-10T12:30Z --end 2026-08-10T13:30Z --cog
```

→ `work/predictions/lightning_*.png` (quick-looks), `*.tif` (COGs for QGIS),
`work/predictions.zarr` (all probabilities, on the cube grid and time axis).

**Real time:** keep the cube current with `fcicube watch -s data/greece.zarr`. Then, in a second
terminal, run `fcibolt live -c experiment.toml`, and in a third `fcibolt serve -c experiment.toml`
(open http://localhost:8080). You get forecasts, warning polygons, site alerts, verification and the
monitor page. With Docker, use `deploy/docker-compose.yml`. Everything is in
[OPERATIONS.md](OPERATIONS.md).

---

## 11. Validate the predictions on new, unseen data

```bash
fcibolt labels -c experiment.toml --start 2026-08-10T00:00Z --end 2026-08-11T00:00Z   # once LI is in
fcibolt verify -c experiment.toml
```

`verify` scores every stored forecast whose following hour of LI data is complete. It uses the same
metrics as the test and compares against persistence on the same scenes. The results go to
`work/verification.csv` (one row per forecast) and `work/verification.json` (totals).

This is the evidence that matters for a real tool: forecasts made *before* the lightning happened,
scored *after* it happened, accumulating every day you run it.

---

## Troubleshooting

| symptom | cause / fix |
|---|---|
| `scans missing in the cube` | the history scans (T−10…T−30) are not ingested: ingest 30 min before your first time |
| `no LI data for the past-lightning input` | run `fetch-li` for that period, then `labels` |
| `the cube has no ['vis_06'] on its 1 km grid` | ingest those channels, or set `features.solar = []` |
| `differs from the one the model was trained with` | `[features]` / `[target]` changed since training: retrain, or restore them |
| `check` shows flashes beside the clouds | time or grid mismatch: stop and investigate before training |
| out of GPU memory | `[train] batch = 8`, or `[sample] patch = 96` |
