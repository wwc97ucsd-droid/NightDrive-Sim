import os, sys, json
import numpy as np
import cv2
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "code"))
from methods import baselines, pax  # noqa: E402
from methods.zerodce_numpy import load_weights, zerodce_numpy  # noqa: E402
from methods.common import load_rgb, to_u8  # noqa: E402
from experiments.plot_style import panel_label  # noqa: E402

DATA = os.path.join(ROOT, "data", "nds")
FIG = os.path.join(ROOT, "manuscript", "figures")


def zerodce(weights):
    """Zero-DCE inference without a GPU dependency (see methods/zerodce_numpy)."""
    def f(img):
        return zerodce_numpy(img, weights)
    return f


def main():
    recs = json.load(open(os.path.join(DATA, "test", "labels.json")))
    r = [q for q in recs if q["illum"] == 0.3 and q["weather"] == "clear" and q["glare"] == 1.0][3]
    img = load_rgb(os.path.join(DATA, "test", "images", r["name"]))
    ref = load_rgb(os.path.join(DATA, "test", "refs", f"ref_{r['seed']}_{int(r['illum']*100):04d}.png"))
    weights = load_weights(os.path.join(ROOT, "data", "models", "zerodce.pt"))
    outs = [
        ("Input", img),
        ("Gamma", baselines.gamma(img, 0.80)),
        ("CLAHE", baselines.clahe(img, 1.5, 8)),
        ("MSR", baselines.msr(img, scale=0.35)),
        ("LIME", baselines.lime(img, scale=0.35)),
        ("Zero-DCE", zerodce(weights)(img)),
        ("PAX", pax.enhance(img, 0.4, 1.0, 0.035)),
        ("Reference", ref),
    ]
    fig, axes = plt.subplots(2, 4, figsize=(7.1, 3.8), gridspec_kw=dict(wspace=0.04, hspace=0.16))
    for i, (ax, (t, o)) in enumerate(zip(axes.ravel(), outs)):
        ax.imshow(o); ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_linewidth(0.8); s.set_color("#AAAAAA")
        ax.set_title(t, fontsize=8, pad=2)
        panel_label(ax, chr(97 + i))
    fig.savefig(os.path.join(FIG, "fig05_qualitative.png"), dpi=600)
    fig.savefig(os.path.join(FIG, "fig05_qualitative.pdf"))
    plt.close(fig)
    print("saved")


if __name__ == "__main__":
    main()
