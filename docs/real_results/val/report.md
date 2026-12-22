# Evaluation on the val period

852 full scenes on 8 days, every 10 min; target: lightning within 2 px in the next 60 min. Base rate 0.0024. Probabilities calibrated and thresholds chosen on the **validation** period, applied unchanged here. Brackets: 95 % intervals from resampling whole days.

| model | BSS | AP | ROC AUC | CSI | POD | FAR | bias | POD new lightning |
|---|---|---|---|---|---|---|---|---|
| U-Net + LightGBM | 0.432 [0.325, 0.454] | 0.613 [0.465, 0.640] | 0.992 | 0.412 [0.316, 0.428] | 0.604 | 0.436 | 1.07 | 0.126 [0.106, 0.141] |
| U-Net | 0.443 [0.302, 0.467] | 0.626 [0.447, 0.655] | 0.991 | 0.421 [0.303, 0.441] | 0.619 | 0.432 | 1.09 | 0.229 [0.184, 0.245] |
| LightGBM | 0.361 [0.277, 0.381] | 0.527 [0.396, 0.554] | 0.989 | 0.353 [0.271, 0.368] | 0.550 | 0.503 | 1.11 | 0.025 [0.013, 0.051] |
| persistence | 0.257 [0.187, 0.290] | 0.315 [0.208, 0.354] | 0.795 | 0.296 [0.218, 0.318] | 0.469 | 0.554 | 1.05 | 0.000 [0.000, 0.000] |
| climatology | 0.003 [-0.001, 0.028] | 0.002 [0.001, 0.004] | 0.500 | 0.002 [0.001, 0.004] | 1.000 | 0.998 | 413.20 | 1.000 [1.000, 1.000] |

BSS: Brier skill score vs the training climatology (0 = no skill, 1 = perfect). AP: area under the precision–recall curve (the base rate = no skill). CSI/POD/FAR/bias at the validation threshold. New lightning: lightning pixels with no flash within 8 px in the past 30 min (91441 pixels).

## Verdict

Each model against the best baseline, **LightGBM** (paired day-block bootstrap, 95 %):

**U-Net**

- AP: +0.099 [+0.038, +0.109] → **better (interval above 0)**
- BSS: +0.083 [+0.018, +0.093] → **better (interval above 0)**
- CSI: +0.068 [+0.021, +0.077] → **better (interval above 0)**
- POD of new lightning: +0.204 [+0.142, +0.216] → **better (interval above 0)**

**U-Net + LightGBM**

- AP: +0.086 [+0.060, +0.089] → **better (interval above 0)**
- BSS: +0.072 [+0.047, +0.075] → **better (interval above 0)**
- CSI: +0.059 [+0.040, +0.062] → **better (interval above 0)**
- POD of new lightning: +0.100 [+0.067, +0.108] → **better (interval above 0)**

## Figures

![reliability.png](reliability.png)
![pr_performance.png](pr_performance.png)
![daily.png](daily.png)
![case_20260912_1300.png](case_20260912_1300.png)
![case_20260912_1250.png](case_20260912_1250.png)
![case_20260912_1320.png](case_20260912_1320.png)
![case_20260912_1330.png](case_20260912_1330.png)
