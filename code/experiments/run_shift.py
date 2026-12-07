import os, sys, json, pickle
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from methods import pax, baselines
from methods.common import load_rgb
from experiments.detector_utils import load_detector, detect
from detection.metrics import evaluate, ece

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA = os.path.join(ROOT, "data", "nds")
CLS = {"car": 0, "pedestrian": 1, "sign": 2}
model = load_detector(os.path.join(ROOT, "data", "models", "detector_day_best.pt"))
with open(os.path.join(ROOT, "data", "models", "policy.pkl"), "rb") as f:
    d = pickle.load(f)
models, grid = d["models"], d["grid"]


def policy(im):
    if pax.well_exposed(im):
        return im
    f = pax.image_features(im)[None]
    k = int(np.argmax([m.predict(f)[0] for m in models]))
    return pax.apply_params(im, grid[k])


fns = {"Input": lambda x: x, "Gamma": lambda x: baselines.gamma(x, 0.80),
       "CLAHE": lambda x: baselines.clahe(x, 1.5, 8), "PAX": lambda x: pax.enhance(x, 0.2, 1.0, 0.035),
       "PAX-P": policy}
recs = json.load(open(os.path.join(DATA, "shift", "labels.json")))
out = {}
for name, fn in fns.items():
    preds, gts = [], []
    for r in recs:
        img = load_rgb(os.path.join(DATA, "shift", "images", r["name"]))
        b, s, c = detect(model, fn(img))
        preds.append((b, s, c))
        gts.append((np.array([[q["x0"], q["y0"], q["x1"], q["y1"]] for q in r["boxes"]], np.float32),
                    np.array([CLS[q["cls"]] for q in r["boxes"]])))
    m = evaluate(preds, gts); e, _, _ = ece(preds, gts)
    out[name] = dict(AP50=m["AP50"], AP75=m["AP75"], mAP=m["mAP"], ECE=e)
    print(name, {k: round(v, 3) for k, v in out[name].items()})
json.dump(out, open(os.path.join(ROOT, "data", "results", "shift_results.json"), "w"), indent=2)
