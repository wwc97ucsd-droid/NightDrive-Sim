import os
import sys
import json
import csv
import time
import pickle
import argparse
import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "code"))
from methods import baselines, pax  # noqa: E402
from methods.zerodce import DCENet, apply_curves  # noqa: E402
from methods.common import load_rgb, to_u8  # noqa: E402
from experiments.detector_utils import load_detector, detect  # noqa: E402
from detection.metrics import evaluate, ece  # noqa: E402

DATA = os.path.join(ROOT, "data", "nds")
OUT = os.path.join(ROOT, "data", "results")
os.makedirs(OUT, exist_ok=True)
CLS = {"car": 0, "pedestrian": 1, "sign": 2}


def zerodce_fn(model, device="cuda"):
    def f(img):
        x = torch.from_numpy(img.astype(np.float32) / 255.0).permute(2, 0, 1)[None].to(device)
        with torch.no_grad():
            A = model(x)
            y = apply_curves(x, A, 8)
        return to_u8(np.clip(y[0].permute(1, 2, 0).cpu().numpy(), 0, 1))
    return f


def build_methods(policy=None):
    m = {
        "Input": lambda im: im,
        "Gamma": lambda im: baselines.gamma(im, 0.80),
        "CLAHE": lambda im: baselines.clahe(im, 1.5, 8),
        "MSR": lambda im: baselines.msr(im, scale=0.35),
        "LIME": lambda im: baselines.lime(im, scale=0.35),
        "PAX": lambda im: pax.enhance(im, 0.2, 1.0, 0.035),
        "PAX-NoLocal": lambda im: pax.enhance(im, 0.0, 1.0, 0.035),
        "PAX-NoDenoise": lambda im: pax.enhance(im, 0.2, 0.0, 0.035),
    }
    ck = os.path.join(ROOT, "data", "models", "zerodce.pt")
    if os.path.exists(ck):
        net = DCENet().cuda()
        net.load_state_dict(torch.load(ck))
        net.eval()
        m["Zero-DCE"] = zerodce_fn(net)
    if policy is not None:
        def pax_p(im):
            if pax.well_exposed(im):
                return im
            k, _ = policy.select(im)
            return pax.apply_params(im, policy.grid[k])
        m["PAX-P"] = pax_p
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=os.path.join(ROOT, "data", "models", "detector_best.pt"))
    ap.add_argument("--methods", default="")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    model = load_detector(args.ckpt)
    with open(os.path.join(DATA, "test", "labels.json")) as f:
        recs = json.load(f)
    if args.limit:
        recs = recs[:args.limit]

    policy = None
    pck = os.path.join(ROOT, "data", "models", "policy.pkl")
    if os.path.exists(pck):
        with open(pck, "rb") as f:
            d = pickle.load(f)
        policy = type("P", (), {})()
        policy.models = d["models"]
        policy.grid = d["grid"]

        def select(img):
            f = pax.image_features(img)[None]
            s = np.array([m.predict(f)[0] for m in policy.models])
            return int(np.argmax(s)), s
        policy.select = select

    methods = build_methods(policy)
    if args.methods:
        keep = set(args.methods.split(","))
        methods = {k: v for k, v in methods.items() if k in keep}

    all_rows = []
    for name, fn in methods.items():
        print("method", name, flush=True)
        preds, gts, names = [], [], []
        t0 = time.time()
        for i, r in enumerate(recs):
            img = load_rgb(os.path.join(DATA, "test", "images", r["name"]))
            out = fn(img)
            b, s, c = detect(model, out)
            preds.append((b, s, c))
            gb = np.array([[q["x0"], q["y0"], q["x1"], q["y1"]] for q in r["boxes"]], np.float32)
            gc = np.array([CLS[q["cls"]] for q in r["boxes"]])
            gts.append((gb, gc))
            names.append(r["name"])
            if (i + 1) % 100 == 0:
                print(" ", i + 1, flush=True)
        m = evaluate(preds, gts)
        e, _, _ = ece(preds, gts)
        m["ECE"] = e
        m["method"] = name
        m["n"] = len(recs)
        m["time_s"] = time.time() - t0
        print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in m.items()}), flush=True)
        all_rows.append(m)
        with open(os.path.join(OUT, f"det_{name.replace('-', '')}.pkl"), "wb") as f:
            pickle.dump(dict(names=names, preds=preds, gts=gts), f)

        # per-condition
        for key in ("illum", "weather", "glare"):
            vals = sorted(set(r[key] for r in recs))
            for v in vals:
                idx = [j for j, r in enumerate(recs) if r[key] == v]
                sub_p = [preds[j] for j in idx]
                sub_g = [gts[j] for j in idx]
                mm = evaluate(sub_p, sub_g)
                ee, _, _ = ece(sub_p, sub_g)
                mm.update(method=name, condition=f"{key}={v}", ECE=ee, n=len(idx))
                all_rows.append(mm)

    keys = ["method", "n", "AP50", "AP75", "mAP", "APs", "APm", "APl",
            "per_class_AP50", "ECE", "time_s", "condition"]
    with open(os.path.join(OUT, "detection_summary.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        for r in all_rows:
            r = dict(r)
            if isinstance(r.get("per_class_AP50"), list):
                r["per_class_AP50"] = " ".join(f"{x:.4f}" for x in r["per_class_AP50"])
            w.writerow(r)


if __name__ == "__main__":
    main()
