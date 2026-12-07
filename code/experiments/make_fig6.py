import os, sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "code"))
from experiments.plot_style import C, METHOD_COLORS, METHOD_MARKERS, panel_label  # noqa: E402

RES = os.path.join(ROOT, "data", "results")
FIG = os.path.join(ROOT, "manuscript", "figures")
df = pd.read_csv(os.path.join(RES, "enhancement_metrics.csv"))
order = ["Input", "Gamma", "CLAHE", "MSR", "LIME", "Zero-DCE", "PAX"]
levels = [0.3, 1.0, 3.0, 10.0]


def main():
    fig, axes = plt.subplots(1, 3, figsize=(7.1, 2.35), gridspec_kw=dict(wspace=0.34))
    for ax, metric, ylab, lab in zip(axes[:2], ["psnr", "ssim"], ["PSNR (dB)", "SSIM"], ["a", "b"]):
        for m in order:
            sub = df[df["method"] == m]
            ys = [sub[sub["illum"] == l][metric].mean() for l in levels]
            ax.plot(range(4), ys, color=METHOD_COLORS[m], marker=METHOD_MARKERS[m],
                    ms=3.2, lw=0.9, label=m)
        ax.set_xticks(range(4)); ax.set_xticklabels(["0.3", "1", "3", "10"])
        ax.set_xlabel("Illuminance (lx)"); ax.set_ylabel(ylab)
        ax.set_xlim(-0.2, 3.2)
        panel_label(ax, lab)
    axes[1].legend(frameon=True, framealpha=0.9, edgecolor="none", fontsize=7, ncol=2,
                   loc="lower left", handlelength=1.4, borderpad=0.2, labelspacing=0.2)
    ax = axes[2]
    for m in order:
        sub = df[df["method"] == m]
        ax.scatter(sub["time_ms"].mean(), sub["psnr"].mean(), s=22, color=METHOD_COLORS[m],
                   marker=METHOD_MARKERS[m], edgecolor="white", linewidth=0.4, zorder=3)
        dx, dy = 3, 3
        if m in ("CLAHE", "Gamma"):
            dx, dy = 3, -8
        ax.annotate(m, (sub["time_ms"].mean(), sub["psnr"].mean()), fontsize=7,
                    xytext=(dx, dy), textcoords="offset points")
    ax.set_xscale("log"); ax.set_xlabel("Runtime (ms)"); ax.set_ylabel("Mean PSNR (dB)")
    panel_label(ax, "c")
    fig.savefig(os.path.join(FIG, "fig06_enhancement_metrics.png"), dpi=600)
    fig.savefig(os.path.join(FIG, "fig06_enhancement_metrics.pdf"))
    plt.close(fig)
    print("saved")


if __name__ == "__main__":
    main()
