"""The monitoring page (``monitor.html`` next to the viewer): is the service running, how late are
the data and the forecasts, and are the live scores still as good as the test scores?

Everything is computed from files the service writes anyway: ``live_status.json``, ``ops_log.csv``,
``verification.csv`` (one row per verified forecast, with hit/miss counts so that days aggregate
exactly), ``verification_hist.json`` (for the live reliability curve) and the run's test metrics.
"""

from __future__ import annotations

import base64
import html
import io
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .config import Config


def _png(fig) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=90, bbox_inches="tight")
    import matplotlib.pyplot as plt

    plt.close(fig)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def daily_scores(v: pd.DataFrame) -> pd.DataFrame:
    v = v.copy()
    v["day"] = pd.to_datetime(v["time"]).dt.strftime("%Y-%m-%d")
    g = v.groupby("day").agg(forecasts=("time", "size"), tp=("tp", "sum"), fp=("fp", "sum"), fn=("fn", "sum"),
                             new=("new_lightning_px", "sum"), new_hit=("new_hit", "sum"),
                             bs=("brier_sum", "sum"), bsc=("brier_clim_sum", "sum"))
    g["csi"] = g.tp / (g.tp + g.fp + g.fn).clip(lower=1)
    g["pod"] = g.tp / (g.tp + g.fn).clip(lower=1)
    g["far"] = g.fp / (g.tp + g.fp).clip(lower=1)
    g["bss"] = 1 - g.bs / g.bsc.where(g.bsc > 0)
    g["new_pod"] = g.new_hit / g.new.where(g.new > 0)
    return g


def write_monitor(cfg: Config, run_dir=None, out=None) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    w = cfg.work
    out = Path(out) if out else cfg.web_path / "monitor.html"
    out.parent.mkdir(parents=True, exist_ok=True)
    status = json.loads((w / "live_status.json").read_text()) if (w / "live_status.json").exists() else {}
    test = {}
    if run_dir and (Path(run_dir) / "eval_test" / "metrics.json").exists():
        m = json.loads((Path(run_dir) / "eval_test" / "metrics.json").read_text())
        model = "ensemble" if "ensemble" in m["scores"] else "unet"
        test = {"model": model, **m["scores"].get(model, {})}
    blocks = []
    # ---- status
    state = status.get("state", "unknown")
    color = {"ok": "#1a7f37", "degraded": "#bf8700", "stale": "#cf222e"}.get(state, "#57606a")
    blocks.append(f'<div class="card"><h2>Service <span class="pill" style="background:{color}">{html.escape(state)}</span></h2>'
                  f'<p>last scan forecast: <b>{html.escape(str(status.get("last_scan")))}</b> · issued {html.escape(str(status.get("last_issued")))} · '
                  f'scan age {status.get("age_minutes")} min · checked {html.escape(str(status.get("checked")))}</p>'
                  + (f'<p class="err">errors: {html.escape("; ".join(status.get("errors", [])))}</p>' if status.get("errors") else "") + "</div>")
    # ---- latency
    if (w / "ops_log.csv").exists():
        o = pd.read_csv(w / "ops_log.csv")
        o["scan"] = pd.to_datetime(o["scan"])
        fig, ax = plt.subplots(1, 2, figsize=(12, 3.2))
        ax[0].plot(o["scan"], o["forecast_latency_min"], ".-", label="forecast issued after scan end")
        if "data_latency_min" in o and pd.to_numeric(o["data_latency_min"], errors="coerce").notna().any():
            ax[0].plot(o["scan"], pd.to_numeric(o["data_latency_min"], errors="coerce"), ".-", label="FCI data in the cube")
        ax[0].set_ylabel("minutes after scan end"); ax[0].legend(fontsize=8); ax[0].set_title("latency (last forecasts)")
        ax[1].bar(o["scan"], o["warning_area_km2"], width=0.006); ax[1].set_title("warned area per forecast (km²)")
        for a in ax:
            a.tick_params(axis="x", labelrotation=30, labelsize=7)
        lat = o["forecast_latency_min"].tail(144)
        blocks.append(f'<div class="card"><h2>Latency and output</h2><p>{len(o)} forecasts logged; median forecast latency '
                      f'(last 144) <b>{lat.median():.1f} min</b>, 95th percentile {lat.quantile(0.95):.1f} min. Useful lead time ≈ '
                      f'{cfg.target.lead_minutes} − latency.</p><img src="{_png(fig)}"></div>')
        gaps = o["scan"].sort_values().diff().dt.total_seconds().div(60)
        n_gaps = int((gaps > 10.5).sum())
        if n_gaps:
            blocks.append(f'<div class="card"><h2>Gaps</h2><p>{n_gaps} times the next forecast came more than 10 min after the previous '
                          f'(largest {gaps.max():.0f} min).</p></div>')
    # ---- live verification vs test
    if (w / "verification.csv").exists():
        v = pd.read_csv(w / "verification.csv")
        if "tp" in v and len(v):
            d = daily_scores(v)
            tot = d[["tp", "fp", "fn", "new", "new_hit", "bs", "bsc"]].sum()
            live = {"csi": tot.tp / max(tot.tp + tot.fp + tot.fn, 1), "pod": tot.tp / max(tot.tp + tot.fn, 1),
                    "far": tot.fp / max(tot.tp + tot.fp, 1), "bss": 1 - tot.bs / tot.bsc if tot.bsc else float("nan"),
                    "initiation_pod": tot.new_hit / tot.new if tot.new else float("nan")}
            rows = "".join(f"<tr><td>{k}</td><td>{live[k]:.3f}</td><td>{test.get(k, float('nan')):.3f}</td>"
                           f"<td>{'⚠️' if test.get(k) is not None and k != 'far' and live[k] < 0.8 * test[k] else ('⚠️' if k == 'far' and test.get(k) is not None and live[k] > 1.25 * test[k] else '')}</td></tr>"
                           for k in ("csi", "pod", "far", "bss", "initiation_pod"))
            fig, ax = plt.subplots(figsize=(12, 3.2))
            x = pd.to_datetime(d.index)
            ax.plot(x, d.csi, "o-", label="CSI live (per day)")
            ax.plot(x, d.pod, "o-", alpha=0.6, label="POD")
            ax.plot(x, d.far, "o-", alpha=0.6, label="FAR")
            if test.get("csi") is not None:
                ax.axhline(test["csi"], color="k", ls="--", lw=1, label=f"CSI on the test period ({test['csi']:.2f})")
            ax.set_ylim(0, 1); ax.legend(fontsize=8, ncol=4); ax.set_title("live verification, day by day")
            fig2 = None
            hp = w / "verification_hist.json"
            if hp.exists():
                from .metrics import Acc, reliability

                hs = json.loads(hp.read_text())
                fig2, a2 = plt.subplots(figsize=(4.2, 4))
                a2.plot([0, 1], [0, 1], "k:")
                for name, dd in hs.items():
                    r = reliability(Acc.from_dict(dd).total())
                    n = np.asarray(r["count"]) > 50
                    a2.plot(np.asarray(r["forecast"])[n], np.asarray(r["observed"])[n], "o-", label=name)
                a2.set_xlabel("forecast"); a2.set_ylabel("observed"); a2.set_title("live reliability"); a2.legend(fontsize=8)
            blocks.append('<div class="card"><h2>Live forecasts vs what happened</h2>'
                          f'<p>{len(v)} verified forecasts, {len(d)} days ({html.escape(str(d.index[0]))} … {html.escape(str(d.index[-1]))}). '
                          'Compare with the test period: a ⚠️ means the live score has dropped by more than 20 % (FAR: risen by more than 25 %).</p>'
                          f'<table><tr><th>score</th><th>live</th><th>test ({html.escape(str(test.get("model", "-")))})</th><th></th></tr>{rows}</table>'
                          f'<img src="{_png(fig)}">' + (f'<img src="{_png(fig2)}">' if fig2 else "") + "</div>")
    # ---- alerts
    al = w / "alerts.log"
    if al.exists():
        lines = [json.loads(x) for x in al.read_text().splitlines()[-20:]]
        rows = "".join(f"<tr><td>{html.escape(str(x.get('logged')))}</td><td>{html.escape(str(x.get('subject')))}</td>"
                       f"<td>{x.get('probability', 0):.0%}</td><td>{html.escape(str(x.get('valid_from', ''))[11:16])}–{html.escape(str(x.get('valid_to', ''))[11:16])}</td></tr>"
                       for x in reversed(lines))
        blocks.append(f'<div class="card"><h2>Recent alerts</h2><table><tr><th>sent</th><th>alert</th><th>P</th><th>valid (UTC)</th></tr>{rows}</table></div>')
    page = f"""<!DOCTYPE html><html><head><meta charset="utf-8"><meta http-equiv="refresh" content="300">
<title>fcibolt monitor</title><style>
body{{font-family:system-ui,sans-serif;margin:20px;background:#f6f8fa;color:#1f2328}} h1{{margin:0 0 12px}}
.card{{background:#fff;border:1px solid #d0d7de;border-radius:8px;padding:12px 16px;margin-bottom:14px}}
.pill{{color:#fff;border-radius:10px;padding:2px 10px;font-size:14px}} .err{{color:#cf222e}} img{{max-width:100%}}
table{{border-collapse:collapse}} td,th{{border-bottom:1px solid #eee;padding:4px 10px;text-align:left}}
</style></head><body><h1>⚡ fcibolt monitor</h1><p><a href="index.html">map viewer</a> · refreshes every 5 min</p>
{"".join(blocks) or "<p>No data yet.</p>"}</body></html>"""
    out.write_text(page)
    return out
