import os, sys, json
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from methods import baselines
from methods.common import load_rgb
from skimage.metrics import peak_signal_noise_ratio as psnr
from skimage.metrics import structural_similarity as ssim

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA = os.path.join(ROOT, "data", "nds")
recs = json.load(open(os.path.join(DATA, "val", "labels.json")))
recs = [r for r in recs if r["weather"] == "clear"]
recs = [r for r in recs if os.path.exists(os.path.join(
    DATA, "val", "refs", f"ref_{r['seed']}_{int(r['illum']*100):04d}.png"))]
recs = recs[:160]
print("tune on", len(recs))


def score(fn):
    p, s = [], []
    for r in recs:
        img = load_rgb(os.path.join(DATA, "val", "images", r["name"]))
        ref = load_rgb(os.path.join(DATA, "val", "refs", f"ref_{r['seed']}_{int(r['illum']*100):04d}.png"))
        o = fn(img)
        p.append(psnr(ref, o, data_range=255))
        s.append(ssim(ref, o, data_range=255, channel_axis=2))
    return float(np.mean(p)), float(np.mean(s))


best = {}
for g in (0.4, 0.5, 0.6, 0.7, 0.8):
    p, s = score(lambda im, g=g: baselines.gamma(im, g))
    print("gamma", g, round(p, 3), round(s, 3))
    best.setdefault("gamma", []).append((p, g))
for c in (1.5, 2.0, 2.5, 3.0, 4.0):
    p, s = score(lambda im, c=c: baselines.clahe(im, c, 8))
    print("clahe", c, round(p, 3), round(s, 3))
    best.setdefault("clahe", []).append((p, c))
for sc in (0.35, 0.5, 0.65, 0.8):
    p, s = score(lambda im, sc=sc: baselines.msr(im, scale=sc))
    print("msr", sc, round(p, 3), round(s, 3))
    best.setdefault("msr", []).append((p, sc))
for sc in (0.25, 0.35, 0.45, 0.55):
    p, s = score(lambda im, sc=sc: baselines.lime(im, scale=sc))
    print("lime", sc, round(p, 3), round(s, 3))
    best.setdefault("lime", []).append((p, sc))
print({k: max(v) for k, v in best.items()})
