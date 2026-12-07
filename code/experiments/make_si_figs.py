import os, sys, json
import numpy as np
import cv2
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "code"))
from methods import pax  # noqa: E402
from methods.common import load_rgb  # noqa: E402
from experiments.plot_style import C, panel_label  # noqa: E402

DATA = os.path.join(ROOT, "data", "nds")
FIG = os.path.join(ROOT, "manuscript", "figures")

log = json.load(open(os.path.join(ROOT, "data", "models", "detector_day_log.json")))
ep = [r["epoch"] for r in log]
fig, ax = plt.subplots(figsize=(3.4, 2.2))
ax.plot(ep, [r["mAP"] for r in log], color=C["blue"], marker="o", ms=2.2, lw=0.8, label="mAP")
ax.plot(ep, [r["AP50"] for r in log], color=C["orange"], marker="s", ms=2.2, lw=0.8, label="AP$_{50}$")
ax.set_xlabel("Epoch"); ax.set_ylabel("Validation score"); ax.set_ylim(0, 1.0)
ax.legend(frameon=False, fontsize=6, loc="lower right")
fig.savefig(os.path.join(FIG, "si_training.pdf")); fig.savefig(os.path.join(FIG, "si_training.png"), dpi=600)
plt.close(fig)

recs = json.load(open(os.path.join(DATA, "test", "labels.json")))
picks = [r for r in recs if r["illum"] == 0.3 and r["weather"] == "clear" and r["glare"] == 1.0][:3]
fig, axes = plt.subplots(2, 3, figsize=(7.1, 3.2), gridspec_kw=dict(wspace=0.04, hspace=0.10))
for j, r in enumerate(picks):
    img = load_rgb(os.path.join(DATA, "test", "images", r["name"]))
    out = pax.enhance(img, 0.4, 1.0, 0.035)
    axes[0, j].imshow(img); axes[1, j].imshow(out)
    for i in range(2):
        axes[i, j].set_xticks([]); axes[i, j].set_yticks([])
        for s in axes[i, j].spines.values():
            s.set_linewidth(0.4); s.set_color("#AAAAAA")
    axes[0, j].set_title(f"Scene {j+1}", fontsize=7)
    panel_label(axes[0, j], chr(97 + j), fs=7)
    panel_label(axes[1, j], chr(100 + j), fs=7)
fig.savefig(os.path.join(FIG, "si_qualitative.pdf")); fig.savefig(os.path.join(FIG, "si_qualitative.png"), dpi=600)
plt.close(fig)
print("saved")
