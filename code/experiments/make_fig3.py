import os, sys, json
import numpy as np
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "code"))
from methods.common import load_rgb, estimate_noise_level, srgb_to_linear, luminance  # noqa: E402
from experiments.plot_style import C, panel_label  # noqa: E402

DATA = os.path.join(ROOT, "data", "nds")
FIG = os.path.join(ROOT, "manuscript", "figures")
recs = json.load(open(os.path.join(DATA, "test", "labels.json")))
levels = [0.3, 1.0, 3.0, 10.0]
noise, mean_lum = [], []
for il in levels:
    sub = [r for r in recs if r["illum"] == il and r["weather"] == "clear" and r["glare"] == 1.0][:12]
    s, m = [], []
    for r in sub:
        im = load_rgb(os.path.join(DATA, "test", "images", r["name"]))
        L = srgb_to_linear(im.astype(np.float32) / 255.0)
        s.append(estimate_noise_level(L) * 255.0)
        m.append(float(np.mean(im)) / 255.0)
    noise.append(s); mean_lum.append(m)

fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.45), gridspec_kw=dict(wspace=0.32))
ax = axes[0]
bp = ax.boxplot(noise, positions=np.arange(4), widths=0.45, patch_artist=True, showfliers=False,
                medianprops=dict(color="black", lw=0.8))
for p in bp["boxes"]:
    p.set_facecolor("#DCE9F2"); p.set_edgecolor(C["blue"]); p.set_linewidth(0.7)
ax.set_xticks(range(4)); ax.set_xticklabels(["0.3", "1", "3", "10"])
ax.set_xlabel("Illuminance (lx)"); ax.set_ylabel("Estimated noise $\\hat{\\sigma}$ (8-bit)")
ax.set_ylim(0, max(max(x) for x in noise) * 1.25)
panel_label(ax, "a")

ax = axes[1]
means = [np.mean(x) for x in mean_lum]
stds = [np.std(x) for x in mean_lum]
ax.errorbar(range(4), means, yerr=stds, color=C["blue"], marker="o", ms=3, lw=0.9,
            capsize=2, elinewidth=0.7, label="mean luminance")
ax.set_xticks(range(4)); ax.set_xticklabels(["0.3", "1", "3", "10"])
ax.set_xlabel("Illuminance (lx)"); ax.set_ylabel("Mean sRGB luminance")
ax.set_ylim(0, 0.30)
ax2 = ax.twinx()
snr = [np.mean(np.array(m) / np.maximum(np.array(s) / 255.0, 1e-6)) for m, s in zip(mean_lum, noise)]
ax2.plot(range(4), snr, color=C["red"], marker="s", ms=2.8, lw=0.8, label="signal-to-noise ratio")
ax2.set_ylabel("Mean SNR", color=C["red"])
ax2.tick_params(axis="y", colors=C["red"], width=0.5)
ax2.spines["right"].set_visible(True); ax2.spines["right"].set_color(C["red"])
ax.legend(frameon=False, fontsize=6, loc="upper left")
panel_label(ax, "b")
fig.savefig(os.path.join(FIG, "fig03_noise.png"), dpi=600)
fig.savefig(os.path.join(FIG, "fig03_noise.pdf"))
plt.close(fig)
print("saved", [round(float(np.mean(x)), 2) for x in noise], [round(float(x), 3) for x in means])
