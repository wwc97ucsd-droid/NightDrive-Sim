import os, sys, json, pickle
import numpy as np
import cv2
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "code"))
from experiments.plot_style import (C, METHOD_COLORS, METHOD_MARKERS,
                                        METHOD_LINESTYLES, METHOD_LINEWIDTHS,
                                        panel_label, soft_grid)  # noqa: E402
from detection.metrics import iou_matrix  # noqa: E402
from methods import pax  # noqa: E402
from methods.common import load_rgb  # noqa: E402

DATA = os.path.join(ROOT, "data", "nds")
RES = os.path.join(ROOT, "data", "results")
FIG = os.path.join(ROOT, "manuscript", "figures")
CLS_NAME = ["car", "pedestrian", "sign"]
CLS_COLOR = ["#00E676", "#FFD600", "#00E5FF"]


def load_det(name):
    return pickle.load(open(os.path.join(RES, f"det_{name}.pkl"), "rb"))


def draw_det(ax, img, boxes, scores, classes, thr=0.35):
    ax.imshow(img)
    for b, s, c in zip(boxes, scores, classes):
        if s < thr:
            continue
        ax.add_patch(Rectangle((b[0], b[1]), b[2] - b[0], b[3] - b[1], fill=False,
                               lw=0.9, edgecolor=CLS_COLOR[int(c)]))
        ax.text(b[0], b[1] - 1.5, f"{s:.2f}", fontsize=7, color="white",
                bbox=dict(boxstyle="square,pad=0.05", fc=CLS_COLOR[int(c)], ec="none", alpha=0.75))
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_linewidth(0.5); sp.set_color("#AAAAAA")


def pr_curve(preds, gts, iou_thr=0.5):
    recs = []
    npos = 0
    for (pb, ps, pc), (gb, gc) in zip(preds, gts):
        npos += len(gb)
        for b, s in zip(pb, ps):
            recs.append((float(s), b))
    recs.sort(key=lambda r: -r[0])
    used = [np.zeros(len(g[0]), bool) for g in gts]
    tp, fp = [], []
    for s, b in recs:
        best_iou, best = 0.0, None
        for i, (gb, gc) in enumerate(gts):
            if len(gb) == 0:
                continue
            ious = iou_matrix(b[None], gb)[0]
            j = int(np.argmax(ious))
            if ious[j] > best_iou and not used[i][j]:
                best_iou, best = ious[j], (i, j)
        if best is not None and best_iou >= iou_thr:
            used[best[0]][best[1]] = True
            tp.append(1); fp.append(0)
        else:
            tp.append(0); fp.append(1)
    tp = np.cumsum(tp); fp = np.cumsum(fp)
    rec = tp / max(npos, 1)
    prec = tp / np.maximum(tp + fp, 1e-9)
    return rec, prec


def fig7():
    d_in = load_det("Input"); d_pax = load_det("PAXP")
    names = d_in["names"]
    idx = [i for i, n in enumerate(names) if "_0030_" in n and "clear" in n and "g10" in n]
    # choose a scene with four or more objects
    idx.sort(key=lambda i: -len(d_in["gts"][i][0]))
    picks = idx[:2]
    fig, axes = plt.subplots(2, 3, figsize=(7.1, 3.35), gridspec_kw=dict(wspace=0.03, hspace=0.10))
    for r, i in enumerate(picks):
        img = load_rgb(os.path.join(DATA, "test", "images", names[i]))
        draw_det(axes[r, 0], img, d_in["preds"][i][0], d_in["preds"][i][1], d_in["preds"][i][2])
        draw_det(axes[r, 1], img, d_pax["preds"][i][0], d_pax["preds"][i][1], d_pax["preds"][i][2])
        axes[r, 2].imshow(img)
        for b in d_in["gts"][i][0]:
            axes[r, 2].add_patch(Rectangle((b[0], b[1]), b[2] - b[0], b[3] - b[1],
                                           fill=False, lw=0.9, edgecolor="white"))
        axes[r, 2].set_xticks([]); axes[r, 2].set_yticks([])
        for sp in axes[r, 2].spines.values():
            sp.set_linewidth(0.5); sp.set_color("#AAAAAA")
    axes[0, 0].set_title("Input + detections", fontsize=8)
    axes[0, 1].set_title("PAX-P + detections", fontsize=8)
    axes[0, 2].set_title("Ground truth", fontsize=8)
    for ax, lab in zip(axes[:, 0], ["a", "d"]):
        panel_label(ax, lab)
    for ax, lab in zip(axes[:, 1], ["b", "e"]):
        panel_label(ax, lab)
    for ax, lab in zip(axes[:, 2], ["c", "f"]):
        panel_label(ax, lab)
    fig.savefig(os.path.join(FIG, "fig08_det_qual.png"), dpi=600)
    fig.savefig(os.path.join(FIG, "fig08_det_qual.pdf"))
    plt.close(fig)


def fig8():
    df = pd.read_csv(os.path.join(RES, "detection_summary.csv"))
    d = df[df["condition"].astype(str).str.startswith("illum=")]
    methods = ["Input", "Gamma", "CLAHE", "LIME", "MSR", "Zero-DCE", "PAX", "PAX-P"]
    levels = [0.3, 1.0, 3.0, 10.0]
    fig, axes = plt.subplots(2, 2, figsize=(7.1, 4.9), gridspec_kw=dict(wspace=0.26, hspace=0.38))
    for ax, metric, ylab, lab in zip(axes.ravel()[:2], ["mAP", "AP50"], ["mAP", "AP$_{50}$"], ["a", "b"]):
        for m in methods:
            ys = [float(d[(d["condition"] == f"illum={l}") & (d["method"] == m)][metric].values[0]) for l in levels]
            ax.plot(range(4), ys, color=METHOD_COLORS[m], marker=METHOD_MARKERS[m],
                    ms=4, lw=METHOD_LINEWIDTHS[m],
                    linestyle=METHOD_LINESTYLES[m], label=m)
        ax.set_xticks(range(4)); ax.set_xticklabels(["0.3", "1", "3", "10"])
        ax.set_xlabel("Illuminance (lx)"); ax.set_ylabel(ylab)
        ax.set_xlim(-0.2, 3.2); panel_label(ax, lab); soft_grid(ax, axis="y")
    axes[0, 1].legend(frameon=True, framealpha=0.92, edgecolor="none", fontsize=7, ncol=2,
                      loc="lower right", handlelength=1.3, borderpad=0.2, labelspacing=0.25)

    d_in = load_det("Input"); d_g = load_det("Gamma"); d_p = load_det("PAXP")
    names = d_in["names"]
    idx = [i for i, n in enumerate(names) if "_0030_" in n]
    ax = axes[1, 0]
    width = 0.26
    per = {}
    for k, (label, d) in enumerate([("Input", d_in), ("Gamma", d_g), ("PAX-P", d_p)]):
        p = [d["preds"][i] for i in idx]; g = [d["gts"][i] for i in idx]
        aps = []
        for c in range(3):
            rec_all, prec_all = [], []
            # per-class AP via 101-point
            from detection.metrics import average_precision
            aps.append(average_precision(p, g, 0.5, 3)[c])
        per[label] = aps
    xs = np.arange(3)
    for k, label in enumerate(["Input", "Gamma", "PAX-P"]):
        ax.bar(xs + (k - 1) * width, per[label], width * 0.92,
               color=METHOD_COLORS[label], edgecolor="white", linewidth=0.3, label=label)
    ax.set_xticks(xs); ax.set_xticklabels(CLS_NAME); ax.set_ylabel("AP$_{50}$ at 0.3 lx")
    ax.set_ylim(0.55, 1.05); ax.legend(frameon=False, fontsize=7, ncol=3, loc="upper center",
                                      handlelength=1.2, columnspacing=1.2)
    panel_label(ax, "c")

    ax = axes[1, 1]
    for label, d in [("Input", d_in), ("Gamma", d_g), ("PAX-P", d_p)]:
        p = [d["preds"][i] for i in idx]; g = [d["gts"][i] for i in idx]
        rec, prec = pr_curve(p, g, 0.5)
        ax.plot(rec, prec, color=METHOD_COLORS[label], lw=0.9, label=label)
    ax.set_xlabel("Recall"); ax.set_ylabel("Precision"); ax.set_xlim(0, 1); ax.set_ylim(0, 1.02)
    ax.legend(frameon=False, fontsize=7, loc="lower left"); panel_label(ax, "d"); soft_grid(ax, axis="both")
    fig.savefig(os.path.join(FIG, "fig07_detection.png"), dpi=600)
    fig.savefig(os.path.join(FIG, "fig07_detection.pdf"))
    plt.close(fig)


def fig9():
    icc = json.load(open(os.path.join(RES, "icc.json")))
    rb, ra = icc["reliability_before"], icc["reliability_after"]
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.5), gridspec_kw=dict(wspace=0.32))
    ax = axes[0]
    ax.plot([0, 1], [0, 1], color="#999999", lw=0.7, ls="--")
    ax.plot(rb[0], rb[1], color=C["blue"], marker="o", ms=2.4, lw=0.8, label="before")
    ax.plot(ra[0], ra[1], color=C["orange"], marker="s", ms=2.4, lw=0.8, label="after ICC")
    ax.set_xlabel("Confidence"); ax.set_ylabel("Empirical accuracy")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1.02); ax.legend(frameon=False, fontsize=7, loc="lower right")
    panel_label(ax, "a"); soft_grid(ax, axis="y")
    ax = axes[1]
    df = pd.read_csv(os.path.join(RES, "detection_summary.csv"))
    d = df[df["condition"].isna()]
    order = ["Input", "Gamma", "CLAHE", "LIME", "MSR", "Zero-DCE", "PAX", "PAX-P"]
    vals = [float(d[d["method"] == m]["ECE"].values[0]) for m in order]
    bars = ax.bar(range(len(order)), vals, color=[METHOD_COLORS[m] for m in order],
                  edgecolor="white", linewidth=0.3)
    bars[-1].set_hatch("//")
    ax.set_xticks(range(len(order))); ax.set_xticklabels(order, rotation=40, ha="right", fontsize=8)
    ax.set_ylabel("ECE (0-1)"); ax.set_ylim(0, 0.20); panel_label(ax, "b")
    fig.savefig(os.path.join(FIG, "fig09_calibration.png"), dpi=600)
    fig.savefig(os.path.join(FIG, "fig09_calibration.pdf"))
    plt.close(fig)


def fig10():
    df = pd.read_csv(os.path.join(RES, "detection_summary.csv"))
    d = df[df["condition"].isna()]
    order = ["Input", "PAX-NoLocal", "PAX-NoDenoise", "PAX", "PAX-P"]
    # Compact two-line labels; full ablation names are explained in the caption.
    labels = ["Input", "w/o\nlocal", "w/o\ndenoise", "fixed\nPAX", "policy\nPAX-P"]
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.7), gridspec_kw=dict(wspace=0.30, width_ratios=[1, 1.1]))
    ax = axes[0]
    x = np.arange(len(order)); w = 0.36
    m1 = [float(d[d["method"] == m]["mAP"].values[0]) for m in order]
    m2 = [float(d[d["method"] == m]["AP75"].values[0]) for m in order]
    ax.bar(x - w / 2, m1, w, color=C["blue"], edgecolor="white", linewidth=0.3, label="mAP")
    ax.bar(x + w / 2, m2, w, color=C["orange"], edgecolor="white", linewidth=0.3, label="AP$_{75}$")
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=8); ax.set_ylabel("Detection score (0-1)")
    ax.set_ylim(0.45, 0.72)
    ax.legend(frameon=True, facecolor="white", framealpha=0.95, edgecolor="#DDDDDD",
              fontsize=7, ncol=2, loc="upper right", handlelength=1.4, columnspacing=1.0,
              borderpad=0.4)
    panel_label(ax, "a")

    # policy action distribution by illuminance
    with open(os.path.join(ROOT, "data", "models", "policy.pkl"), "rb") as f:
        p = pickle.load(f)
    models, grid = p["models"], p["grid"]
    recs = json.load(open(os.path.join(DATA, "test", "labels.json")))
    recs = [r for r in recs if r["weather"] == "clear" and r["glare"] == 1.0]
    counts = {l: {"identity": 0, "mild": 0, "strong": 0} for l in [0.3, 1.0, 3.0, 10.0]}
    for r in recs:
        img = load_rgb(os.path.join(DATA, "test", "images", r["name"]))
        f = pax.image_features(img)[None]
        k = int(np.argmax([m.predict(f)[0] for m in models]))
        g = grid[k]
        if g.get("identity"):
            counts[r["illum"]]["identity"] += 1
        elif g["beta"] >= 0.4:
            counts[r["illum"]]["strong"] += 1
        else:
            counts[r["illum"]]["mild"] += 1
    ax = axes[1]
    levels = [0.3, 1.0, 3.0, 10.0]
    bottom = np.zeros(4)
    for key, col, lab in [("identity", "#BBBBBB", "bypass"), ("mild", "#56B4E9", "mild"),
                          ("strong", "#D55E00", "strong")]:
        vals = np.array([counts[l][key] for l in levels], float)
        tot = np.array([sum(counts[l].values()) for l in levels], float)
        vals = vals / np.maximum(tot, 1)
        ax.bar(range(4), vals, bottom=bottom, color=col, edgecolor="white", linewidth=0.3, label=lab)
        bottom += vals
    ax.set_xticks(range(4)); ax.set_xticklabels(["0.3", "1", "3", "10"])
    ax.set_xlabel("Illuminance (lx)"); ax.set_ylabel("Action share (fraction)"); ax.set_ylim(0, 1)
    # Legend moved OUTSIDE the plotting area so it no longer overlaps the
    # stacked bars (it used to sit at upper center, on top of the orange bar).
    ax.legend(frameon=True, facecolor="white", framealpha=0.98, edgecolor="#DDDDDD",
              fontsize=7, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.01),
              handlelength=1.2, columnspacing=0.9, borderpad=0.35)
    panel_label(ax, "b")
    fig.subplots_adjust(top=0.82)
    fig.savefig(os.path.join(FIG, "fig10_ablation.png"), dpi=600, bbox_inches="tight", pad_inches=0.04)
    fig.savefig(os.path.join(FIG, "fig10_ablation.pdf"), bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)


if __name__ == "__main__":
    fig7(); print("7")
    fig8(); print("8")
    fig9(); print("9")
    fig10(); print("10")
