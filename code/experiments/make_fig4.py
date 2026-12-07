import os, sys, json
import numpy as np
import cv2
import matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1 import make_axes_locatable

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "code"))
from methods.common import load_rgb, srgb_to_linear, luminance, guided_filter, estimate_noise_level  # noqa: E402
from methods import pax  # noqa: E402
from experiments.plot_style import panel_label  # noqa: E402

DATA = os.path.join(ROOT, "data", "nds")
FIG = os.path.join(ROOT, "manuscript", "figures")


def main():
    recs = json.load(open(os.path.join(DATA, "test", "labels.json")))
    r = [q for q in recs if q["illum"] == 0.3 and q["weather"] == "clear" and q["glare"] == 1.0][3]
    img = load_rgb(os.path.join(DATA, "test", "images", r["name"]))
    L = srgb_to_linear(img.astype(np.float32) / 255.0)
    Y = luminance(L)
    I = guided_filter(Y, Y, r=12, eps=5e-3)
    med = float(np.median(I)) + 1e-5
    beta, target = 0.4, 0.035
    g0 = target / med
    g = g0 * np.power((I + 1e-4) / med, -beta)
    g = np.clip(g, 0.35 * g0, 3.5 * g0)
    g = np.minimum(g, 0.98 / (Y + 0.02))
    out = pax.enhance(img, beta, 1.0, target)
    sig = estimate_noise_level(L)

    fig = plt.figure(figsize=(7.1, 1.95))
    gs = fig.add_gridspec(1, 4, wspace=0.16)
    ax = fig.add_subplot(gs[0, 0]); ax.imshow(img); ax.set_xticks([]); ax.set_yticks([])
    ax.set_title("Input", fontsize=7); panel_label(ax, "a", fs=7)
    ax = fig.add_subplot(gs[0, 1])
    im = ax.imshow(np.log10(I + 1e-4), cmap="inferno"); ax.set_xticks([]); ax.set_yticks([])
    ax.set_title("$\\log_{10}\\mathbf{I}$", fontsize=7); panel_label(ax, "b", fs=7)
    div = make_axes_locatable(ax); cax = div.append_axes("right", size="3%", pad=0.02)
    fig.colorbar(im, cax=cax).ax.tick_params(labelsize=5, width=0.4, length=2)
    ax = fig.add_subplot(gs[0, 2])
    im = ax.imshow(np.log10(np.maximum(g, 1e-3)), cmap="viridis"); ax.set_xticks([]); ax.set_yticks([])
    ax.set_title("$\\log_{10} g$", fontsize=7); panel_label(ax, "c", fs=7)
    div = make_axes_locatable(ax); cax = div.append_axes("right", size="3%", pad=0.02)
    fig.colorbar(im, cax=cax).ax.tick_params(labelsize=5, width=0.4, length=2)
    ax = fig.add_subplot(gs[0, 3]); ax.imshow(out); ax.set_xticks([]); ax.set_yticks([])
    ax.set_title("Output", fontsize=7); panel_label(ax, "d", fs=7)
    fig.savefig(os.path.join(FIG, "fig04_method.png"), dpi=600)
    fig.savefig(os.path.join(FIG, "fig04_method.pdf"))
    plt.close(fig)
    print("saved")


if __name__ == "__main__":
    main()
