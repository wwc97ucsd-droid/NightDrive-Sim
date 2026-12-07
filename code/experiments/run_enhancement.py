import os
import sys
import json
import csv
import time
import argparse
import numpy as np
import cv2
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "code"))
from methods import baselines, pax  # noqa: E402
from methods.zerodce import DCENet, apply_curves  # noqa: E402
from methods.common import load_rgb, to_u8  # noqa: E402
from skimage.metrics import peak_signal_noise_ratio as psnr  # noqa: E402
from skimage.metrics import structural_similarity as ssim  # noqa: E402
from skimage.color import deltaE_ciede2000  # noqa: E402

DATA = os.path.join(ROOT, "data", "nds")
OUT = os.path.join(ROOT, "data", "results")
os.makedirs(OUT, exist_ok=True)


def zerodce_fn(model, device="cuda"):
    def f(img):
        x = torch.from_numpy(img.astype(np.float32) / 255.0).permute(2, 0, 1)[None].to(device)
        with torch.no_grad():
            A = model(x)
            y = apply_curves(x, A, 8)
        y = y[0].permute(1, 2, 0).cpu().numpy()
        return to_u8(np.clip(y, 0, 1))
    return f


def build_methods(use_zerodce=True, pax_beta=0.2, pax_denoise=1.0):
    m = {
        "Input": lambda im: im,
        "Gamma": lambda im: baselines.gamma(im, 0.80),
        "CLAHE": lambda im: baselines.clahe(im, 1.5, 8),
        "MSR": lambda im: baselines.msr(im, scale=0.35),
        "LIME": lambda im: baselines.lime(im, scale=0.35),
        "PAX": lambda im: pax.enhance(im, pax_beta, pax_denoise),
    }
    if use_zerodce:
        ck = os.path.join(ROOT, "data", "models", "zerodce.pt")
        if os.path.exists(ck):
            net = DCENet().cuda()
            net.load_state_dict(torch.load(ck))
            net.eval()
            m["Zero-DCE"] = zerodce_fn(net)
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--beta", type=float, default=0.2)
    ap.add_argument("--denoise", type=float, default=1.0)
    args = ap.parse_args()
    with open(os.path.join(DATA, "test", "labels.json")) as f:
        recs = json.load(f)
    recs = [r for r in recs if r["weather"] == "clear" and abs(r["glare"] - 1.0) < 1e-6]
    methods = build_methods(pax_beta=args.beta, pax_denoise=args.denoise)
    rows = []
    for name, fn in methods.items():
        print("method", name, flush=True)
        for r in recs:
            img = load_rgb(os.path.join(DATA, "test", "images", r["name"]))
            ref = load_rgb(os.path.join(DATA, "test", "refs", f"ref_{r['seed']}_{int(r['illum']*100):04d}.png"))
            t0 = time.perf_counter()
            out = fn(img)
            dt = (time.perf_counter() - t0) * 1000
            p = psnr(ref, out, data_range=255)
            s = ssim(ref, out, data_range=255, channel_axis=2)
            de = float(deltaE_ciede2000(ref.astype(np.float32) / 255,
                                        out.astype(np.float32) / 255).mean())
            ry = ref.astype(np.float32) @ np.array([0.2126, 0.7152, 0.0722], np.float32)
            dark = ry < 30
            bright = ry > 140
            pd = psnr(ref[dark], out[dark], data_range=255) if dark.sum() > 50 else np.nan
            pb = psnr(ref[bright], out[bright], data_range=255) if bright.sum() > 50 else np.nan
            rows.append(dict(method=name, seed=r["seed"], illum=r["illum"],
                             psnr=p, ssim=s, de=de, psnr_dark=pd, psnr_bright=pb,
                             time_ms=dt, mean_out=float(out.mean())))
    with open(os.path.join(OUT, "enhancement_metrics.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    # summary
    summary = []
    for name in methods:
        sub = [r for r in rows if r["method"] == name]
        summary.append(dict(method=name,
                            psnr=float(np.nanmean([r["psnr"] for r in sub])),
                            ssim=float(np.nanmean([r["ssim"] for r in sub])),
                            de=float(np.nanmean([r["de"] for r in sub])),
                            psnr_dark=float(np.nanmean([r["psnr_dark"] for r in sub])),
                            psnr_bright=float(np.nanmean([r["psnr_bright"] for r in sub])),
                            time_ms=float(np.mean([r["time_ms"] for r in sub]))))
        print(summary[-1], flush=True)
    with open(os.path.join(OUT, "enhancement_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)


if __name__ == "__main__":
    main()
