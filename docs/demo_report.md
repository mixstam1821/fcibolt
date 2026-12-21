# Evaluation on the test period

393 full scenes on 6 days, every 10 min; target: lightning within 2 px in the next 60 min. Base rate 0.0093. Probabilities calibrated and thresholds chosen on the **validation** period, applied unchanged here. Brackets: 95 % intervals from resampling whole days.

| model | BSS | AP | ROC AUC | CSI | POD | FAR | bias | POD new lightning |
|---|---|---|---|---|---|---|---|---|
| U-Net + LightGBM | 0.540 [0.491, 0.590] | 0.717 [0.675, 0.761] | 0.946 | 0.513 [0.471, 0.557] | 0.682 | 0.326 | 1.01 | 0.457 [0.416, 0.515] |
| U-Net | 0.510 [0.473, 0.549] | 0.686 [0.643, 0.721] | 0.935 | 0.495 [0.464, 0.528] | 0.660 | 0.336 | 0.99 | 0.499 [0.464, 0.533] |
| LightGBM | 0.508 [0.436, 0.574] | 0.674 [0.606, 0.738] | 0.935 | 0.494 [0.438, 0.547] | 0.643 | 0.320 | 0.95 | 0.341 [0.294, 0.412] |
| persistence | 0.231 [0.152, 0.310] | 0.299 [0.211, 0.397] | 0.742 | 0.281 [0.216, 0.349] | 0.394 | 0.504 | 0.79 | 0.000 [0.000, 0.000] |
| climatology | -0.000 [-0.001, 0.000] | 0.009 [0.005, 0.014] | 0.500 | 0.009 [0.005, 0.014] | 1.000 | 0.991 | 107.79 | 1.000 [1.000, 1.000] |

BSS: Brier skill score vs the training climatology (0 = no skill, 1 = perfect). AP: area under the precision–recall curve (the base rate = no skill). CSI/POD/FAR/bias at the validation threshold. New lightning: lightning pixels with no flash within 8 px in the past 30 min (86976 pixels).

## Verdict

Each model against the best baseline, **LightGBM** (paired day-block bootstrap, 95 %):

**U-Net**

- AP: +0.012 [-0.037, +0.065] → **not distinguishable (interval contains 0)**
- BSS: +0.002 [-0.044, +0.048] → **not distinguishable (interval contains 0)**
- CSI: +0.001 [-0.028, +0.032] → **not distinguishable (interval contains 0)**
- POD of new lightning: +0.157 [+0.116, +0.185] → **better (interval above 0)**

**U-Net + LightGBM**

- AP: +0.043 [+0.017, +0.073] → **better (interval above 0)**
- BSS: +0.032 [+0.011, +0.057] → **better (interval above 0)**
- CSI: +0.020 [+0.007, +0.033] → **better (interval above 0)**
- POD of new lightning: +0.116 [+0.101, +0.128] → **better (interval above 0)**

## Figures

![reliability.png](img/reliability.png)
![pr_performance.png](img/pr_performance.png)
![daily.png](img/daily.png)
![case_20260626_1820.png](img/case_20260626_1820.png)
