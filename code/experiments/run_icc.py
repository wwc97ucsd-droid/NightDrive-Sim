"""Post-hoc illumination-conditioned temperature scaling (ICC)."""
import os
import sys
import json
import pickle
import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "code"))
from methods.common import load_rgb  # noqa: E402
from methods import pax  # noqa: E402
from experiments.detector_utils import load_detector, detect  # noqa: E402
from detection.metrics import iou_matrix, evaluate, ece  # noqa: E402

DATA = os.path.join(ROOT, "data", "nds")
OUT = os.path.join(ROOT, "data", "results")
CLS = {"car": 0, "pedestrian": 1, "sign": 2}


def load_policy():
    with open(os.path.join(ROOT, "data", "models", "policy.pkl"), "rb") as f:
        d = pickle.load(f)
    models, grid = d["models"], d["grid"]

    def select(img):
        f = pax.image_features(img)[None]
        return int(np.argmax([m.predict(f)[0] for m in models]))
    return select, grid


def run(model, recs, method):
    preds, gts = [], []
    for r in recs:
        img = load_rgb(os.path.join(DATA, "train", "images", r["name"]))
        out = method(img)
        b, s, c = detect(model, out)
        preds.append((b, s, c))
        gts.append((np.array([[q["x0"], q["y0"], q["x1"], q["y1"]] for q in r["boxes"]], np.float32),
                    np.array([CLS[q["cls"]] for q in r["boxes"]])))
    return preds, gts


def matched(preds, gts, thr=0.5):
    conf, correct = [], []
    for (pb, ps, pc), (gb, gc) in zip(preds, gts):
        used = np.zeros(len(gb), bool)
        for k in np.argsort(-ps):
            m = gc == pc[k]
            if m.sum() == 0:
                conf.append(ps[k]); correct.append(0.0); continue
            ious = iou_matrix(pb[k][None], gb[m])[0]
            j = int(np.argmax(ious)); gj = np.where(m)[0][j]
            if ious[j] >= thr and not used[gj]:
                used[gj] = True
                conf.append(ps[k]); correct.append(1.0)
            else:
                conf.append(ps[k]); correct.append(0.0)
    return np.array(conf), np.array(correct)


def fit_T(conf, correct, grid=np.linspace(0.4, 3.0, 53)):
    if len(conf) < 10:
        return 1.0
    logit = np.log(np.clip(conf, 1e-4, 1 - 1e-4) / (1 - np.clip(conf, 1e-4, 1 - 1e-4)))
    best, bt = 1e9, 1.0
    for t in grid:
        p = 1 / (1 + np.exp(-logit / t))
        loss = -np.mean(correct * np.log(p + 1e-7) + (1 - correct) * np.log(1 - p + 1e-7))
        if loss < best:
            best, bt = loss, float(t)
    return bt


def apply_T(preds, bin_of, T):
    out = []
    for (b, s, c), k in zip(preds, bin_of):
        t = T[k]
        logit = np.log(np.clip(s, 1e-4, 1 - 1e-4) / (1 - np.clip(s, 1e-4, 1 - 1e-4)))
        out.append((b, 1 / (1 + np.exp(-logit / t)), c))
    return out


def reliability(conf, correct, bins=15):
    edges = np.linspace(0, 1, bins + 1)
    xs, ys, ns = [], [], []
    for i in range(bins):
        m = (conf > edges[i]) & (conf <= edges[i + 1])
        if m.sum():
            xs.append(float(conf[m].mean())); ys.append(float(correct[m].mean())); ns.append(int(m.sum()))
    return xs, ys, ns


def main():
    model = load_detector(os.path.join(ROOT, "data", "models", "detector_day_best.pt"))
    select, grid = load_policy()
    def paxp(im):
        if pax.well_exposed(im):
            return im
        return pax.apply_params(im, grid[select(im)])

    with open(os.path.join(DATA, "train", "labels.json")) as f:
        cal = [r for r in json.load(f) if r["illum"] <= 3.0 and r["weather"] == "clear"][:120]
    print("calibration frames", len(cal))
    preds, gts = run(model, cal, paxp)
    bins = sorted(set(r["illum"] for r in cal))
    T = []
    for b in bins:
        idx = [i for i, r in enumerate(cal) if r["illum"] == b]
        conf, corr = matched([preds[i] for i in idx], [gts[i] for i in idx])
        T.append(fit_T(conf, corr))
    print("temperatures", dict(zip(bins, T)))

    with open(os.path.join(OUT, "det_PAXP.pkl"), "rb") as f:
        d = pickle.load(f)
    test_preds = d["preds"]
    with open(os.path.join(DATA, "test", "labels.json")) as f:
        recs = json.load(f)
    idx_of = {r["name"]: i for i, r in enumerate(recs)}
    names = d["names"]
    bin_of = [bins.index(min(bins, key=lambda x: abs(x - recs[idx_of[n]]["illum"]))) for n in names]
    preds_cal = apply_T(test_preds, bin_of, T)

    m0 = evaluate(test_preds, d["gts"])
    m1 = evaluate(preds_cal, d["gts"])
    e0, c0, y0 = ece(test_preds, d["gts"])
    e1, c1, y1 = ece(preds_cal, d["gts"])
    conf0, corr0 = matched(test_preds, d["gts"])
    conf1, corr1 = matched(preds_cal, d["gts"])
    out = dict(bins=bins, T=T,
               AP50_before=m0["AP50"], AP50_after=m1["AP50"],
               mAP_before=m0["mAP"], mAP_after=m1["mAP"],
               ECE_before=e0, ECE_after=e1,
               reliability_before=reliability(conf0, corr0),
               reliability_after=reliability(conf1, corr1))
    with open(os.path.join(OUT, "icc.json"), "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps({k: v for k, v in out.items() if not isinstance(v, list)}, indent=2))


if __name__ == "__main__":
    main()
