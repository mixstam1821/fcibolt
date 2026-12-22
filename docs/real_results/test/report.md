# Evaluation on the test period

1063 full scenes on 8 days, every 10 min; target: lightning within 2 px in the next 60 min. Base rate 0.0081. Probabilities calibrated and thresholds chosen on the **validation** period, applied unchanged here. Brackets: 95 % intervals from resampling whole days.

| model | BSS | AP | ROC AUC | CSI | POD | FAR | bias | POD new lightning |
|---|---|---|---|---|---|---|---|---|
| U-Net + LightGBM | 0.389 [0.327, 0.430] | 0.565 [0.490, 0.614] | 0.983 | 0.382 [0.332, 0.416] | 0.550 | 0.444 | 0.99 | 0.062 [0.024, 0.106] |
| U-Net | 0.397 [0.333, 0.439] | 0.578 [0.503, 0.626] | 0.981 | 0.388 [0.337, 0.424] | 0.558 | 0.439 | 0.99 | 0.124 [0.063, 0.192] |
| LightGBM | 0.329 [0.277, 0.373] | 0.490 [0.423, 0.544] | 0.978 | 0.333 [0.288, 0.367] | 0.505 | 0.506 | 1.02 | 0.005 [0.004, 0.006] |
| persistence | 0.244 [0.188, 0.305] | 0.311 [0.242, 0.391] | 0.791 | 0.289 [0.243, 0.338] | 0.442 | 0.545 | 0.97 | 0.000 [0.000, 0.000] |
| climatology | -0.002 [-0.003, -0.000] | 0.008 [0.004, 0.012] | 0.500 | 0.008 [0.004, 0.012] | 1.000 | 0.992 | 123.92 | 1.000 [1.000, 1.000] |

BSS: Brier skill score vs the training climatology (0 = no skill, 1 = perfect). AP: area under the precision–recall curve (the base rate = no skill). CSI/POD/FAR/bias at the validation threshold. New lightning: lightning pixels with no flash within 8 px in the past 30 min (380196 pixels).

## Verdict

Each model against the best baseline, **LightGBM** (paired day-block bootstrap, 95 %):

**U-Net**

- AP: +0.088 [+0.060, +0.116] → **better (interval above 0)**
- BSS: +0.067 [+0.045, +0.089] → **better (interval above 0)**
- CSI: +0.055 [+0.035, +0.074] → **better (interval above 0)**
- POD of new lightning: +0.119 [+0.060, +0.187] → **better (interval above 0)**

**U-Net + LightGBM**

- AP: +0.076 [+0.058, +0.095] → **better (interval above 0)**
- BSS: +0.059 [+0.044, +0.074] → **better (interval above 0)**
- CSI: +0.049 [+0.035, +0.061] → **better (interval above 0)**
- POD of new lightning: +0.057 [+0.020, +0.100] → **better (interval above 0)**

## Figures

![reliability.png](reliability.png)
![pr_performance.png](pr_performance.png)
![daily.png](daily.png)
![case_20260922_0630.png](case_20260922_0630.png)
![case_20260922_0620.png](case_20260922_0620.png)
![case_20260922_0830.png](case_20260922_0830.png)
![case_20260922_0820.png](case_20260922_0820.png)
