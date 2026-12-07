import os
import sys
import json
import pickle
import argparse
import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "code"))
from methods import pax  # noqa: E402
from methods.common import load_rgb  # noqa: E402
from experiments.detector_utils import load_detector, detect  # noqa: E402
from detection.metrics import iou_matrix  # noqa: E402

DATA = os.path.join(ROOT, "data", "nds")


def reward(boxes, scores, classes, gt_boxes, gt_classes, lam=0.5):
    used = np.zeros(len(gt_boxes), bool)
    r = 0.0
    for k in np.argsort(-scores):
        m = gt_classes == classes[k]
        if m.sum() == 0:
            r -= lam * scores[k]
            continue
        ious = iou_matrix(boxes[k][None], gt_boxes[m])[0]
        j = int(np.argmax(ious))
        gj = np.where(m)[0][j]
        if ious[j] >= 0.5 and not used[gj]:
            used[gj] = True
            r += scores[k]
        else:
            r -= lam * scores[k]
    return r / max(len(gt_boxes), 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=os.path.join(ROOT, "data", "models", "detector_best.pt"))
    args = ap.parse_args()
    model = load_detector(args.ckpt)
    with open(os.path.join(DATA, "val", "labels.json")) as f:
        recs = [r for r in json.load(f) if r["illum"] <= 10.0 and r["weather"] == "clear"]
    print("calibration images", len(recs), "params", len(pax.PARAM_GRID))
    X, Y = [], []
    for i, r in enumerate(recs):
        img = load_rgb(os.path.join(DATA, "val", "images", r["name"]))
        X.append(pax.image_features(img) if hasattr(pax, "image_features") else None)
        gt_boxes = np.array([[b["x0"], b["y0"], b["x1"], b["y1"]] for b in r["boxes"]], np.float32)
        gt_classes = np.array([{"car": 0, "pedestrian": 1, "sign": 2}[b["cls"]] for b in r["boxes"]])
        row = []
        for p in pax.PARAM_GRID:
            out = pax.apply_params(img, p)
            b, s, c = detect(model, out)
            row.append(reward(b, s, c, gt_boxes, gt_classes))
        Y.append(row)
        if (i + 1) % 20 == 0:
            print(i + 1, flush=True)
    X = np.stack(X).astype(np.float32)
    Y = np.asarray(Y, np.float32)
    from sklearn.ensemble import GradientBoostingRegressor
    models = []
    for j in range(Y.shape[1]):
        m = GradientBoostingRegressor(n_estimators=250, max_depth=3, learning_rate=0.05,
                                      subsample=0.9, random_state=j)
        m.fit(X, Y[:, j])
        models.append(m)
    out = os.path.join(ROOT, "data", "models", "policy.pkl")
    with open(out, "wb") as f:
        pickle.dump(dict(models=models, grid=pax.PARAM_GRID, feat_mean=X.mean(0)), f)
    pred = np.stack([m.predict(X) for m in models], 1)
    print("train corr", np.corrcoef(pred.ravel(), Y.ravel())[0, 1])
    print("mean reward per param", Y.mean(0).round(3))
    print("argmax counts", np.bincount(pred.argmax(1), minlength=len(models)))


if __name__ == "__main__":
    main()
