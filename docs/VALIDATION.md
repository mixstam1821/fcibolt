# Why most ML weather models look great and then fail — and what fcibolt does about it

Many published or portfolio models report excellent scores that do not survive new data. The cause
is almost never the network. It is how the data were split, what the model was compared with, and
what the score really measured. These are the traps, and how this project closes each one, with the
place in the code and the test that checks it.

### 1. Random splits of correlated data

If you shuffle scenes and split 80/20, the test set holds scenes from the same storms, ten minutes
apart from training scenes. The model passes the test by remembering yesterday's storm.

**Here:** splits are **whole UTC days**, given as periods, with **buffer days** between periods of
different splits. Config validation refuses overlapping or adjacent periods (`config.validate`). The
recommended test is a **different year**. Tests: `test_config_guards`, `test_no_test_data_in_training`.

### 2. Information from the future in the inputs

Lightning labels built from a window that overlaps the input time, inputs from a scan that ends after
the forecast time, or normalisation computed over all data.

**Here:** one rule, T = end of the scan, and integer 10-minute bins. Inputs use bins ≤ T, targets
bins > T, never shared (`labels.windows`). The past-lightning input is rebuilt from raw flashes in a
test, to prove that no flash after T counts. The normalisation statistics come from training patches
only and are stored inside the model. Tests: `test_pixels_and_windows`, `test_labels_timing`,
`test_future_flash_never_an_input`, `test_no_test_data_in_training`.

### 3. Missing truth counted as "no event"

If an LI file is missing, a naive label says "no lightning". The model is then punished for correct
warnings, and the scores are wrong in both directions.

**Here:** every LI product read is logged. A window with a hole is **unknown**, and that forecast
time is not used for training or scoring (`FlashStore.covered`, `labels.build`).
Test: `test_missing_li_is_unknown`.

### 4. Scores on a sample, not on reality

Evaluating on patches selected around storms (as used for training) inflates every score, because
lightning is rare in reality: 1–3 % of pixels here.

**Here:** the test is run on **every full scene** of the test period at a fixed interval, at the
real base rate (`evaluate.evaluate`). The test period is never cut into patches.

### 5. No baseline

"85 % accuracy" means nothing when 98 % of pixels never have lightning. "AUC 0.9" means little when
"lightning stays where it is" already scores well.

**Here:** every result is shown next to **climatology**, **persistence** (P(lightning | flashes
nearby in the last 30 min), fitted on training data) and **LightGBM** on hand-made features. Skill
scores are relative (Brier skill score against climatology). The report ends with a verdict of the
U-Net against the best baseline.

### 6. Tuning on the test set

Choosing the threshold, the epoch or the architecture by looking at test scores is training on the
test set, slowly.

**Here:** early stopping uses validation loss; the calibration and the CSI-optimal threshold are
fitted on **validation scenes** and applied unchanged to the test (`evaluate.calibrate`, stored in
`calibration.json`). Decide everything on `--split val`, then run `--split test` once.

### 7. Lucky days

With 20 test days, a few big storm days dominate the totals, and a model can win by luck.

**Here:** 95 % intervals come from **resampling whole days** (block bootstrap,
`metrics.bootstrap`). The difference to the best baseline is resampled **paired** (same days for
both models), and its interval decides the verdict ("better", "worse", "not distinguishable"). The
report also plots the score of every day.

### 8. Easy cases hide hard ones

Most lightning pixels in the next hour are next to lightning now, so persistence gets them right.
The valuable forecast is **new** lightning: storms that have not flashed yet.

**Here:** "new lightning" pixels (no flash within 8 px in the last 30 min) are scored separately
(`initiation_pod`). Persistence scores exactly 0 on them, by construction (checked in the tests).

### 9. Overconfident probabilities

Training on balanced patches teaches the network that lightning is common, so its raw outputs are
far too high.

**Here:** isotonic calibration on validation scenes, a reliability diagram in every report, and
the Brier score (which punishes miscalibration) as a headline number.

### 10. It worked in the notebook

**Here:** the same code path predicts new scans (`fcibolt predict`) and scores them once LI has
caught up (`fcibolt verify`), exactly like the test. A live run produces its own, continuously
growing out-of-sample record (`work/verification.csv`).

## What a trustworthy result looks like

- The U-Net beats **LightGBM** (not only climatology) on AP and BSS, with the interval of the
  difference above 0.
- POD of **new** lightning is clearly above 0, at a FAR you could live with.
- The reliability curve stays near the diagonal.
- The daily CSI plot shows no long runs of collapse, and the test-year scores are close to the
  validation scores.

When the U-Net does **not** beat LightGBM, the report says so. That is a valid, publishable result:
it tells you the extra complexity is not justified for your data. With real FCI and LI data, the
U-Net has an advantage the tree model lacks: it sees the shape and texture of the cloud field
around a pixel. That advantage has to show up in the numbers, though, not in the description.
