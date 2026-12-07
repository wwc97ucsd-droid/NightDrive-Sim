import os, sys, json
import numpy as np
import cv2
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "code"))
from methods.common import load_rgb  # noqa: E402
from experiments.plot_style import C  # noqa: E402

DATA = os.path.join(ROOT, "data", "nds")
OUT = os.path.join(ROOT, "author")

recs = json.load(open(os.path.join(DATA, "test", "labels.json")))
seed = 30003
imgs = []
for il in (0.3, 1.0, 10.0):
    r = [q for q in recs if q["seed"] == seed and q["illum"] == il
         and q["weather"] == "clear" and q["glare"] == 1.0][0]
    imgs.append((load_rgb(os.path.join(DATA, "test", "images", r["name"])), f"{il:g} lx"))

fig = plt.figure(figsize=(16.0, 10.4))
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 100); ax.set_ylim(0, 68); ax.axis("off")

# ---------------- header ----------------
ax.text(50, 65.0, "Perception-oriented low-light imaging for nighttime object detection",
        ha="center", va="center", fontsize=17, fontweight="bold", color="#111111")
ax.text(50, 62.0, "NightDrive-Sim benchmark  +  Pax pipeline  +  learned detection-utility policy",
        ha="center", va="center", fontsize=12, color="#555555")

# ---------------- left: benchmark ----------------
ax.text(19, 58.4, "NightDrive-Sim benchmark", ha="center", va="center",
        fontsize=12.5, fontweight="bold", color="#111111")
for k, (im, lab) in enumerate(imgs):
    x0 = 4.0 + k * 12.2
    ax.imshow(im, extent=[x0, x0 + 10.8, 45.0, 53.2], aspect="auto", zorder=2)
    ax.add_patch(FancyBboxPatch((x0, 45.0), 10.8, 8.2, boxstyle="round,pad=0.2,rounding_size=0.5",
                                fill=False, edgecolor="#888888", linewidth=0.7, zorder=3))
    ax.text(x0 + 5.4, 43.2, lab, ha="center", va="center", fontsize=11)
ax.text(19, 40.8, "controlled illuminance  |  rain  |  glare  |  camera response",
        ha="center", va="center", fontsize=9.8, color="#666666")
ax.text(19, 38.6, "paired noise-free references", ha="center", va="center",
        fontsize=9.8, color="#666666")

# ---------------- right: pipeline ----------------
def box(x, y, w, h, text, edge, fc, fs=10.5):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3,rounding_size=0.8",
                                linewidth=1.2, edgecolor=edge, facecolor=fc, zorder=2))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, zorder=3)

def arr(x0, y0, x1, y1, style="-|>", color="#444444", lw=1.3):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle=style, mutation_scale=12,
                                 linewidth=lw, color=color, zorder=4,
                                 connectionstyle="arc3,rad=0.0"))

ax.text(71, 58.4, "Pax pipeline", ha="center", va="center", fontsize=12.5,
        fontweight="bold", color="#111111")

# front-end row (physical, deterministic)
box(46.5, 45.0, 15.0, 8.0, "Noise\ncalibration", C["blue"], "#E8F1F8")
box(63.5, 45.0, 15.0, 8.0, "Clipping-constrained\nlocal exposure", C["blue"], "#E8F1F8")
box(80.5, 45.0, 15.0, 8.0, "Noise-matched\ndenoising", C["blue"], "#E8F1F8")
arr(61.8, 49.0, 63.2, 49.0)
arr(78.8, 49.0, 80.2, 49.0)

# learned row
box(46.5, 31.5, 15.0, 8.0, "Image\nstatistics", C["orange"], "#FDF3E2")
box(63.5, 31.5, 15.0, 8.0, "Utility model\n$u_\\phi$", C["orange"], "#FDF3E2")
box(80.5, 31.5, 15.0, 8.0, "Operating\npoint $\\theta^\\star$", C["orange"], "#FDF3E2")
arr(61.8, 35.5, 63.2, 35.5)
arr(78.8, 35.5, 80.2, 35.5)

# policy drives the front end
arr(88.0, 39.6, 88.0, 44.6, style="-|>", color="#888888", lw=1.2)
ax.text(90.0, 42.0, "gate://nbypass//nwell-exposed//nframes", ha="left", va="center",
        fontsize=8.8, color="#666666")

ax.text(71, 28.4, "detection-aware policy: decide whether and how strongly to process",
        ha="center", va="center", fontsize=9.8, color="#666666")

# detector + calibration
box(55.0, 16.0, 14.0, 7.5, "Detector\n(frozen)", "#444444", "#F2F2F2", fs=10.5)
box(76.0, 16.0, 15.0, 7.5, "Illumination-\nconditioned\ncalibration", "#444444", "#F2F2F2", fs=9.4)
arr(69.3, 19.8, 75.7, 19.8)
arr(54.7, 19.8, 41.5, 19.8)
ax.text(47.0, 22.0, "to perception", ha="center", va="center", fontsize=9.6, color="#444444")

# ---------------- results strip ----------------
ax.plot([3, 97], [13.0, 13.0], color="#DDDDDD", lw=1.0)
ax.text(3, 11.2, "Results on 624 controlled night scenes", ha="left", va="center",
        fontsize=11.5, fontweight="bold", color="#111111")

items = [
    ("AP$_{75}$ at 0.3 lx", "0.429 $\\rightarrow$ 0.490", "+14.2% vs input", C["orange"]),
    ("Pedestrian AP$_{50}$", "0.908 $\\rightarrow$ 0.949", "+4.1 points", C["blue"]),
    ("ECE", "0.129 $\\rightarrow$ 0.116", "-9.9% vs input", C["green"]),
]
for k, (lab, val, note, col) in enumerate(items):
    x = 3 + k * 23.5
    ax.text(x, 7.4, lab, ha="left", va="center", fontsize=10.4, color="#444444")
    ax.text(x, 4.4, val, ha="left", va="center", fontsize=12.5, fontweight="bold", color=col)
    ax.text(x, 1.4, note, ha="left", va="center", fontsize=9.6, color="#666666")

fig.savefig(os.path.join(OUT, "graphical_abstract.png"), dpi=100)
fig.savefig(os.path.join(OUT, "graphical_abstract.pdf"))
plt.close(fig)
print("saved")
