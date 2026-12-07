import os, sys, json
import numpy as np
import cv2
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "code"))
from experiments.plot_style import panel_label  # noqa: E402

DATA = os.path.join(ROOT, "data", "nds")
FIG = os.path.join(ROOT, "manuscript", "figures")
CLS_COLOR = {"car": "#00FF66", "pedestrian": "#FFD400", "sign": "#00E5FF"}


def load(name, split="test"):
    im = cv2.imread(os.path.join(DATA, split, "images", name))
    return cv2.cvtColor(im, cv2.COLOR_BGR2RGB)


def draw(ax, img, boxes=None, title=None, label=None):
    ax.imshow(img)
    if boxes is not None:
        for b in boxes:
            c = CLS_COLOR[b["cls"]]
            ax.add_patch(Rectangle((b["x0"], b["y0"]), b["x1"] - b["x0"], b["y1"] - b["y0"],
                                   fill=False, lw=0.8, edgecolor=c))
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_linewidth(0.5); s.set_color("#AAAAAA")
    if title:
        ax.set_title(title, fontsize=7, pad=2)
    if label:
        ax.text(0.015, 0.985, label, transform=ax.transAxes, ha="left", va="top",
                fontsize=7, fontweight="bold", color="white",
                bbox=dict(boxstyle="square,pad=0.12", fc="black", ec="none", alpha=0.55))


def main():
    recs = json.load(open(os.path.join(DATA, "test", "labels.json")))
    seed = 30003
    panels = []
    for il in (0.3, 1.0, 3.0, 10.0):
        r = [q for q in recs if q["seed"] == seed and q["illum"] == il
             and q["weather"] == "clear" and q["glare"] == 1.0][0]
        panels.append((load(r["name"]), r["boxes"], f"{il:g} lx"))
    ref = cv2.imread(os.path.join(DATA, "test", "refs", f"ref_{seed}_0030.png"))
    panels.append((cv2.cvtColor(ref, cv2.COLOR_BGR2RGB), None, "reference (0.3 lx scene)"))
    r = [q for q in recs if q["seed"] == seed and q["illum"] == 0.3 and q["weather"] == "rain"][0]
    panels.append((load(r["name"]), r["boxes"], "rain, 0.3 lx"))
    r = [q for q in recs if q["seed"] == seed and q["illum"] == 0.3 and q["weather"] == "clear" and q["glare"] == 2.0][0]
    panels.append((load(r["name"]), r["boxes"], "glare $2\\times$, 0.3 lx"))
    rs = json.load(open(os.path.join(DATA, "shift", "labels.json")))
    r = rs[0]
    panels.append((load(r["name"], "shift"), r["boxes"], "unseen camera"))

    fig, axes = plt.subplots(2, 4, figsize=(7.1, 3.55), gridspec_kw=dict(wspace=0.04, hspace=0.10))
    for i, (ax, (img, boxes, t)) in enumerate(zip(axes.ravel(), panels)):
        draw(ax, img, boxes, t, chr(97 + i))
    fig.savefig(os.path.join(FIG, "fig01_benchmark.png"), dpi=600)
    fig.savefig(os.path.join(FIG, "fig01_benchmark.pdf"))
    plt.close(fig)
    print("saved")


if __name__ == "__main__":
    main()
