# Model card: fcibolt U-Net (fill in after your real training run)

## What it does

For every 2 km pixel of the area, the probability that the MTG Lightning Imager will detect at least
one flash within `radius_px` pixels during the next `lead_minutes` (default 60) after the end of an
FCI scan. Inputs come only from data available at that moment: four FCI scans (T−30…T), the solar
geometry and the LI flashes of the last 30 minutes.

## Intended use

- Decision support for nowcasting thunderstorms 0–60 min ahead (outdoor events, aviation ground
  operations, marine activities, power networks), next to radar and ground lightning networks where
  those exist, and instead of them over sea and mountains where they don't.
- Research and teaching on satellite-based nowcasting.

**Not** an official warning. Not for life-safety decisions on its own.

## Training data (fill in)

| | |
|---|---|
| area | e.g. 19–30°E, 34–42°N (Greece) |
| train / val / test periods | … (from `run.json`) |
| days, scenes, patches | … (from `work/patches/stats.json`) |
| inputs | `layout` in `run.json` |
| truth | LI Lightning Flashes (`EO:EUM:DAT:0691`), confidence ≥ … |

## Results on the test period (fill in from `eval_test/report.md`)

| model | BSS | AP | CSI | POD | FAR | POD new lightning |
|---|---|---|---|---|---|---|
| U-Net | | | | | | |
| LightGBM | | | | | | |
| persistence | | | | | | 0 |

Live verification (`work/verification.json`): … forecasts from … to …

## Known limitations

- **The truth is a sensor too.** LI misses some flashes (especially weak ones, and lightning under
  thick cloud by day) and has a few false events; the model learns *LI-detected* lightning.
- **Geometry.** FCI and LI see the cloud top from the same satellite, so they line up with each
  other. Both are, however, displaced from the ground position of a tall storm (parallax, several km
  over Greece). Correct for parallax before comparing with ground lightning networks.
- **Day and night.** Visible/NIR inputs exist only by day. The model receives the solar zenith and
  learns both regimes, but if night storms are rare in training, night skill will be lower. Check
  the per-hour scores, or train a night model with `solar = []`.
- **Domain shift.** Trained on one area and season, it may do worse elsewhere (other terrain,
  tropical convection) or in another season (winter sea storms). Test before relying on it there.
- **Rare extremes.** Unusual events (e.g. medicanes) may be absent from training.
- **Grid.** Probabilities are at FCI 2 km resolution, but meaningful at the `radius_px` scale only.
