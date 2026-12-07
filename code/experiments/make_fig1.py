import os, sys
import numpy as np
import cv2
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "code"))
from experiments.plot_style import C  # noqa: E402

FIG = os.path.join(ROOT, "manuscript", "figures")
os.makedirs(FIG, exist_ok=True)


def rbox(ax, x, y, w, h, edge, fc, lw=0.8, rad=0.8):
    p = FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0.25,rounding_size={rad}",
                       linewidth=lw, edgecolor=edge, facecolor=fc, zorder=1)
    ax.add_patch(p)


def arrow(ax, x0, y0, x1, y1, color="#555555", lw=0.8, style="-|>", rad=0.0):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle=style, mutation_scale=7,
                                 linewidth=lw, color=color, zorder=3,
                                 connectionstyle=f"arc3,rad={rad}"))


def main():
    img = cv2.imread(os.path.join(ROOT, "data", "samples", "z1.png"))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    fig = plt.figure(figsize=(7.1, 3.25))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 100); ax.set_ylim(0, 46); ax.axis("off")

    y0, h = 24.0, 12.5
    xs = [1.0, 17.5, 34.0, 50.5, 67.0, 83.5]
    w = 14.5
    labels = ["", "Noise\ncalibration", "Local exposure\nfield",
              "Noise-matched\ndenoising", "Object\ndetector", ""]
    edges = [C["grey"], C["blue"], C["blue"], C["blue"], C["red"], C["red"]]
    fills = ["#F2F2F2", "#E8F1F8", "#E8F1F8", "#E8F1F8", "#FBEDE6", "#FBEDE6"]
    for x, lab, e, f in zip(xs, labels, edges, fills):
        rbox(ax, x, y0, w, h, e, f)
        if lab:
            ax.text(x + w / 2, y0 + h / 2, lab, ha="center", va="center", fontsize=8.2)
    # thumbnails
    ax.imshow(img, extent=[xs[0] + 1.0, xs[0] + w - 1.0, y0 + 4.4, y0 + h - 1.0],
              aspect="auto", zorder=2)
    ax.text(xs[0] + w / 2, y0 + 2.0, "Low-light input", ha="center", va="center", fontsize=8.2)

    enh = cv2.imread(os.path.join(ROOT, "data", "samples", "nlm4.png"))
    if enh is not None:
        enh = cv2.cvtColor(enh, cv2.COLOR_BGR2RGB)
        ax.imshow(enh, extent=[xs[5] + 1.0, xs[5] + w - 1.0, y0 + 4.4, y0 + h - 1.0],
                  aspect="auto", zorder=2)
    ax.text(xs[5] + w / 2, y0 + 2.0, "Calibrated detections", ha="center", va="center", fontsize=8.0)

    for i in range(len(xs) - 1):
        arrow(ax, xs[i] + w + 0.35, y0 + h / 2, xs[i + 1] - 0.45, y0 + h / 2, lw=0.9)

    # operating-point branch
    yb = 5.0
    rbox(ax, 17.5, yb, 14.5, 8.0, C["orange"], "#FDF3E2")
    ax.text(24.75, yb + 4.0, "Image statistics\n$\\mathbf{f}(\\mathbf{I})$", ha="center", va="center", fontsize=8.0)
    rbox(ax, 36.0, yb, 14.5, 8.0, C["orange"], "#FDF3E2")
    ax.text(43.25, yb + 4.0, "Utility model\n$u_\\phi(\\mathbf{f},\\theta)$", ha="center", va="center", fontsize=8.0)
    rbox(ax, 54.5, yb, 14.5, 8.0, C["orange"], "#FDF3E2")
    ax.text(61.75, yb + 4.0, "Operating point\n$\\theta^\\star$", ha="center", va="center", fontsize=8.0)
    arrow(ax, 32.3, yb + 4, 35.7, yb + 4)
    arrow(ax, 50.8, yb + 4, 54.2, yb + 4)
    arrow(ax, 61.75, yb + 8.4, 57.0, y0 - 0.4, rad=-0.12)
    ax.text(24.75, yb - 1.6, "offline detector feedback", ha="center", va="center",
            fontsize=8.0, color="#555555")
    ax.text(43.25, yb - 1.6, "fitted on a calibration set", ha="center", va="center",
            fontsize=8.0, color="#555555")
    ax.text(61.75, yb - 1.6, "applied per frame", ha="center", va="center",
            fontsize=8.0, color="#555555")

    # bypass gate: well-exposed frames are forwarded unchanged
    rbox(ax, 3.0, yb, 12.5, 8.0, C["green"], "#E4F3EE")
    ax.text(9.25, yb + 4.0, "Bypass gate\n(well-exposed)", ha="center", va="center", fontsize=8.0)
    arrow(ax, 9.25, yb + 8.4, 9.25, y0 - 0.4)
    ax.text(9.25, yb - 1.6, "skip processing", ha="center", va="center",
            fontsize=8.0, color="#555555")

    # group brackets
    ax.plot([17.5, 65.0], [38.2, 38.2], color=C["blue"], lw=0.8)
    ax.plot([17.5, 17.5], [37.7, 38.7], color=C["blue"], lw=0.8)
    ax.plot([65.0, 65.0], [37.7, 38.7], color=C["blue"], lw=0.8)
    ax.text(41.25, 38.6, "PAX imaging pipeline", ha="center", va="bottom", fontsize=8.0, color=C["blue"])
    ax.plot([67.0, 98.0], [38.2, 38.2], color=C["red"], lw=0.8)
    ax.plot([67.0, 67.0], [37.7, 38.7], color=C["red"], lw=0.8)
    ax.plot([98.0, 98.0], [37.7, 38.7], color=C["red"], lw=0.8)
    ax.text(82.5, 38.6, "perception and calibration", ha="center", va="bottom", fontsize=8.0, color=C["red"])

    fig.savefig(os.path.join(FIG, "fig02_framework.png"), dpi=600)
    fig.savefig(os.path.join(FIG, "fig02_framework.pdf"))
    plt.close(fig)
    print("saved")


if __name__ == "__main__":
    main()
