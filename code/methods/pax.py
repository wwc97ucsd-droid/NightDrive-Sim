"""PAX: perception-aware low-light enhancement.

The pipeline combines (i) a noise-calibrated exposure controller, (ii) a
bounded local exposure field that lifts shadows while protecting highlights,
(iii) a noise-matched edge-preserving denoiser, and (iv) a detection-aware
policy that selects the operating point from image statistics.
"""
import numpy as np
import cv2
from .common import (srgb_to_linear, linear_to_srgb, luminance, guided_filter,
                     estimate_noise_level, image_features)

# beta: local shadow lift, denoise: denoiser strength, target: mid-tone
PARAM_GRID = [dict(identity=True)] + [
    dict(beta=b, denoise=d, target=t)
    for t in (0.035, 0.050)
    for b in (0.0, 0.2, 0.4)
    for d in (0.5, 1.0, 1.5, 2.0)]
DEFAULT = dict(beta=0.2, denoise=1.0)
TARGET = 0.035


def apply_params(img_u8, p):
    if p.get("identity", False):
        return img_u8
    return enhance(img_u8, p["beta"], p["denoise"], p["target"])


def well_exposed(img_u8, thr=0.02):
    """Conservative bypass: frames whose median linear luminance already
    exceeds thr are left untouched, which prevents over-enhancement."""
    L = srgb_to_linear(img_u8.astype(np.float32) / 255.0)
    return float(np.median(luminance(L))) > thr


def enhance(img_u8, beta=0.2, denoise=1.0, target=TARGET, return_meta=False):
    x = img_u8.astype(np.float32) / 255.0
    L = srgb_to_linear(x)
    Y = luminance(L)
    sigma_hat = estimate_noise_level(L)

    I = guided_filter(Y, Y, r=12, eps=5e-3)
    med = float(np.median(I)) + 1e-5
    g0 = target / med
    g = g0 * np.power((I + 1e-4) / med, -beta)
    g = np.clip(g, 0.35 * g0, 3.5 * g0)
    # highlight protection: never push a pixel far beyond the display ceiling
    g = np.minimum(g, 0.98 / (Y + 0.02))

    Lout = np.clip(L * g[..., None], 0, 1)

    out = linear_to_srgb(np.clip(Lout, 0, 1))
    out8 = (out * 255.0 + 0.5).astype(np.uint8)
    if denoise > 0:
        sigma_out = sigma_hat * float(np.median(g))
        sc = float(np.clip(8.0 + 12.0 * denoise * sigma_out / 2.5e-3, 4.0, 55.0))
        out8 = cv2.bilateralFilter(out8, 5, sc, 3)
    if return_meta:
        return out8, dict(sigma_hat=sigma_hat, g0=g0, median_I=med,
                          mean_in=float(np.mean(Y)))
    return out8


class PaxPolicy:
    """Predicts the detection utility of each operating point from image
    statistics and selects the arg-max operating point at test time."""

    def __init__(self):
        self.model = None

    def features(self, img_u8):
        return image_features(img_u8)

    def fit(self, X, Y):
        from sklearn.ensemble import GradientBoostingRegressor
        self.model = GradientBoostingRegressor(n_estimators=300, max_depth=3,
                                               learning_rate=0.05, subsample=0.9,
                                               random_state=0)
        self.model.fit(X, Y)

    def select(self, img_u8):
        f = self.features(img_u8)[None]
        scores = self.model.predict(f)[0]
        return int(np.argmax(scores)), scores
