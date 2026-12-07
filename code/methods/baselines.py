"""Baseline low-light enhancers used in the comparative study."""
import numpy as np
import cv2
from .common import (srgb_to_linear, linear_to_srgb, luminance, guided_filter,
                     to_u8)


def gamma(img_u8, g=0.45):
    x = img_u8.astype(np.float32) / 255.0
    return to_u8(np.power(np.clip(x, 0, 1), g))


def clahe(img_u8, clip=2.5, grid=8):
    lab = cv2.cvtColor(img_u8, cv2.COLOR_RGB2LAB)
    l, a, b = cv2.split(lab)
    cl = cv2.createCLAHE(clipLimit=clip, tileGridSize=(grid, grid))
    l2 = cl.apply(l)
    return cv2.cvtColor(cv2.merge([l2, a, b]), cv2.COLOR_LAB2RGB)


def _ssr_channel(ch, sigma):
    return np.log(np.maximum(ch, 1e-3)) - np.log(np.maximum(
        cv2.GaussianBlur(ch, (0, 0), sigma), 1e-3))


def ssr(img_u8, sigma=40.0, gain=1.0, offset=0.0):
    x = img_u8.astype(np.float32) / 255.0
    out = np.stack([_ssr_channel(x[..., c], sigma) for c in range(3)], -1)
    out = gain * out + offset
    out = np.clip(out, 0, 1)
    return to_u8(out)


def msr(img_u8, sigmas=(15, 60, 200), weights=(0.4, 0.35, 0.25), scale=0.55):
    x = np.maximum(img_u8.astype(np.float32) / 255.0, 1e-3)
    logR = np.zeros_like(x)
    for s, w in zip(sigmas, weights):
        for c in range(3):
            logR[..., c] += w * (np.log(x[..., c]) - np.log(
                np.maximum(cv2.GaussianBlur(x[..., c], (0, 0), s), 1e-3)))
    out = np.exp(np.clip(logR, -12, 12)) * scale
    out = np.clip(out, 0, 1) ** 0.9
    return to_u8(out)


def lime(img_u8, r=16, eps=1e-2, lambda_=0.6, scale=0.45):
    """LIME with guided-filter illumination refinement (Guo et al., 2017
    propose an L1 solver; the guided-filter variant is used here for speed)."""
    x = img_u8.astype(np.float32) / 255.0
    T = np.max(x, axis=2)
    T = guided_filter(T, T, r=r, eps=eps)
    T3 = np.repeat(T[..., None], 3, 2)
    out = x / (T3 + 1e-4)
    out = (out * lambda_ + (1 - lambda_) * x) * scale
    return to_u8(out)


METHODS = {
    "Gamma": lambda im: gamma(im, 0.80),
    "CLAHE": lambda im: clahe(im, 1.5, 8),
    "MSR": lambda im: msr(im, scale=0.35),
    "LIME": lambda im: lime(im, scale=0.35),
}
