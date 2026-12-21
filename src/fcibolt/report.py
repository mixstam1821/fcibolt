"""Figures and the Markdown report of an evaluation."""

from __future__ import annotations

import numpy as np


LABEL = {"ensemble": "U-Net + LightGBM", "unet": "U-Net", "lightgbm": "LightGBM", "persistence": "persistence", "climatology": "climatology"}
COLOR = {"ensemble": "#9467bd", "unet": "#d62728", "lightgbm": "#1f77b4", "persistence": "#2ca02c", "climatology": "#7f7f7f"}


def figures(res, accs, out):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    files = []
    # reliability
    fig, ax = plt.subplots(figsize=(5.2, 5))
    ax.plot([0, 1], [0, 1], "k:", lw=1)
    for k, r in res["reliability"].items():
        if k == "climatology":
            continue
        n = np.asarray(r["count"])
        ok = n > 100
        ax.plot(np.asarray(r["forecast"])[ok], np.asarray(r["observed"])[ok], "o-", color=COLOR.get(k), label=LABEL.get(k, k))
    ax.set_xlabel("forecast probability"); ax.set_ylabel("observed frequency"); ax.set_title("reliability (test)")
    ax.legend(); ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    fig.tight_layout(); fig.savefig(out / "reliability.png", dpi=110); plt.close(fig); files.append("reliability.png")
    # precision-recall + performance diagram
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.8))
    sr_g, pod_g = np.meshgrid(np.linspace(0.01, 1, 200), np.linspace(0.01, 1, 200))
    csi_g = 1 / (1 / sr_g + 1 / pod_g - 1)
    cs = axs[1].contour(sr_g, pod_g, csi_g, levels=np.arange(0.1, 1, 0.1), colors="grey", linewidths=0.5)
    axs[1].clabel(cs, fmt="%.1f", fontsize=7)
    for k, a in accs.items():
        if k == "climatology":
            continue
        t = a.total()
        tp = np.cumsum(t["pos"][::-1]); fp = np.cumsum(t["neg"][::-1])
        rec = tp / max(t["pos"].sum(), 1); prec = tp / np.maximum(tp + fp, 1)
        axs[0].plot(rec, prec, color=COLOR.get(k), label=f"{LABEL.get(k, k)} (AP {res['scores'][k]['ap']:.3f})")
        axs[1].plot(prec, rec, color=COLOR.get(k), alpha=0.6)
        s = res["scores"][k]
        axs[1].plot(1 - s["far"], s["pod"], "o", color=COLOR.get(k), ms=8, label=f"{LABEL.get(k, k)} @ {s['threshold']:.2f}")
    axs[0].axhline(res["scores"][next(iter(res["scores"]))]["base_rate"], color="k", ls=":", lw=1)
    axs[0].set_xlabel("recall (POD)"); axs[0].set_ylabel("precision (1 − FAR)"); axs[0].set_title("precision–recall (test)"); axs[0].legend(fontsize=8)
    axs[1].set_xlabel("success ratio (1 − FAR)"); axs[1].set_ylabel("POD"); axs[1].set_title("performance diagram (CSI contours)")
    axs[1].legend(fontsize=8); axs[1].set_xlim(0, 1); axs[1].set_ylim(0, 1)
    fig.tight_layout(); fig.savefig(out / "pr_performance.png", dpi=110); plt.close(fig); files.append("pr_performance.png")
    # daily scores
    fig, ax = plt.subplots(figsize=(11, 3.6))
    for k, d in res["daily"].items():
        if k == "climatology":
            continue
        days = sorted(d)
        ax.plot(range(len(days)), [d[x]["csi"] for x in days], "o-", ms=3, color=COLOR.get(k), label=LABEL.get(k, k))
    days = sorted(next(iter(res["daily"].values())))
    ax.set_xticks(range(len(days))[:: max(1, len(days) // 12)], [x[5:] for x in days][:: max(1, len(days) // 12)])
    ax.set_ylabel("CSI per day"); ax.set_title("day by day (test): is the skill stable, or a few lucky days?"); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(out / "daily.png", dpi=110); plt.close(fig); files.append("daily.png")
    return files


def _ci(res, m, k):
    b = res["bootstrap"].get(m, {}).get(k)
    return f" [{b[0]:.3f}, {b[1]:.3f}]" if b else ""


def write_report(res, figs, path, cfg):
    s = res["scores"]
    order = [k for k in ("ensemble", "unet", "lightgbm", "persistence", "climatology") if k in s]
    L = [f"# Evaluation on the {res['split']} period", "",
         f"{res['scenes']} full scenes on {res['days']} days, every {cfg.eval.stride_minutes} min; target: lightning within "
         f"{cfg.target.radius_px} px in the next {cfg.target.lead_minutes} min. Base rate {s[order[0]]['base_rate']:.4f}. "
         "Probabilities calibrated and thresholds chosen on the **validation** period, applied unchanged here. "
         "Brackets: 95 % intervals from resampling whole days.", "",
         "| model | BSS | AP | ROC AUC | CSI | POD | FAR | bias | POD new lightning |", "|---|---|---|---|---|---|---|---|---|"]
    for k in order:
        x = s[k]
        L.append(f"| {LABEL.get(k, k)} | {x['bss']:.3f}{_ci(res, k, 'bss')} | {x['ap']:.3f}{_ci(res, k, 'ap')} | {x['auc']:.3f} | "
                 f"{x['csi']:.3f}{_ci(res, k, 'csi')} | {x['pod']:.3f} | {x['far']:.3f} | {x['bias']:.2f} | {x['initiation_pod']:.3f}{_ci(res, k, 'initiation_pod')} |")
    L += ["", "BSS: Brier skill score vs the training climatology (0 = no skill, 1 = perfect). AP: area under the "
          "precision–recall curve (the base rate = no skill). CSI/POD/FAR/bias at the validation threshold. "
          f"New lightning: lightning pixels with no flash within {cfg.target.initiation_radius_px} px in the past "
          f"{cfg.target.past_minutes} min ({int(s[order[0]]['initiation_pixels'])} pixels).", ""]
    ref = res.get("reference")
    diffs = res["bootstrap"].get(f"_diff_vs_{ref}", {})
    if diffs:
        L += ["## Verdict", "", f"Each model against the best baseline, **{LABEL.get(ref, ref)}** (paired day-block bootstrap, 95 %):", ""]
        for mname in ("unet", "ensemble"):
            dd = diffs.get(mname)
            if not dd or mname not in s:
                continue
            L.append(f"**{LABEL.get(mname)}**")
            L.append("")
            for key, name in (("ap", "AP"), ("bss", "BSS"), ("csi", "CSI"), ("initiation_pod", "POD of new lightning")):
                lo, hi = dd[key]
                diff = s[mname][key] - s[ref][key]
                sig = "better (interval above 0)" if lo > 0 else ("worse (interval below 0)" if hi < 0 else "not distinguishable (interval contains 0)")
                L.append(f"- {name}: {diff:+.3f} [{lo:+.3f}, {hi:+.3f}] → **{sig}**")
            L.append("")
    L += ["## Figures", ""] + [f"![{f}]({f})" for f in figs]
    path.write_text("\n".join(L) + "\n")
