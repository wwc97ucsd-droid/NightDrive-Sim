"""Shared image-processing utilities for the enhancement experiments."""
import numpy as np
import cv2


def srgb_to_linear(x):
    x = np.asarray(x, np.float32)
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(x):
    x = np.clip(np.asarray(x, np.float32), 0, 1)
    return np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.power(x, 1 / 2.4) - 0.055)


def to_u8(x):
    return (np.clip(x, 0, 1) * 255.0 + 0.5).astype(np.uint8)


def load_rgb(path):
    img = cv2.imread(path)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def save_rgb(path, img):
    cv2.imwrite(path, cv2.cvtColor(img, cv2.COLOR_RGB2BGR))


def box_filter(x, r):
    return cv2.boxFilter(x, -1, (2 * r + 1, 2 * r + 1), borderType=cv2.BORDER_REFLECT)


def guided_filter(I, p, r=8, eps=1e-2):
    """Single-channel guided filter (He et al., 2010)."""
    I = I.astype(np.float32)
    p = p.astype(np.float32)
    mI = box_filter(I, r)
    mp = box_filter(p, r)
    corrI = box_filter(I * I, r)
    corrIp = box_filter(I * p, r)
    varI = corrI - mI * mI
    covIp = corrIp - mI * mp
    a = covIp / (varI + eps)
    b = mp - a * mI
    return box_filter(a, r) * I + box_filter(b, r)


def guided_filter_rgb(I, p, r=8, eps=1e-2):
    out = np.empty_like(p)
    for c in range(3):
        out[..., c] = guided_filter(I, p[..., c], r, eps)
    return out


def luminance(x):
    return 0.2126 * x[..., 0] + 0.7152 * x[..., 1] + 0.0722 * x[..., 2]


def estimate_noise_level(L):
    """Robust scalar noise estimate from the median absolute Laplacian.

    For white noise the Laplacian of a flat region has variance 20*sigma^2;
    the median absolute value is converted to a standard deviation through the
    MAD constant.  The estimate is deliberately conservative: it targets the
    noise floor rather than texture.
    """
    y = luminance(np.asarray(L, np.float32))
    lap = cv2.Laplacian(y, cv2.CV_32F, ksize=3)
    s = 1.4826 * float(np.median(np.abs(lap))) / np.sqrt(20.0)
    return max(s, 1e-4)


def estimate_noise(L):
    """Estimate the Poisson-Gaussian parameters Var = a*mu + b from one image.

    Intensity-dependent variance is measured on high-pass residuals over 8x8
    blocks and fitted robustly in the linear domain.
    """
    y = luminance(L)
    hp = y - cv2.medianBlur((y * 255).astype(np.uint8), 3).astype(np.float32) / 255.0
    # local mean / residual variance in 8x8 blocks
    mu = cv2.blur(y, (8, 8))
    var = cv2.blur(hp * hp, (8, 8))
    mu = mu[2:-2:2, 2:-2:2].ravel()
    var = var[2:-2:2, 2:-2:2].ravel()
    bins = np.linspace(0, 1, 21)
    xs, ys = [], []
    for i in range(20):
        m = (mu >= bins[i]) & (mu < bins[i + 1])
        if m.sum() > 30:
            xs.append(float(np.median(mu[m])))
            ys.append(float(np.median(var[m])))
    if len(xs) < 3:
        return 0.0, 1e-4
    xs = np.asarray(xs); ys = np.asarray(ys)
    A = np.stack([xs, np.ones_like(xs)], 1)
    coef, *_ = np.linalg.lstsq(A, ys, rcond=None)
    a = float(max(coef[0], 0.0))
    b = float(max(coef[1], 1e-6))
    return a, b


def image_features(img_u8):
    """Compact descriptor used by the detection-aware policy."""
    x = img_u8.astype(np.float32) / 255.0
    L = srgb_to_linear(x)
    y = luminance(L)
    a, b = estimate_noise(L)
    p1, p50, p99 = np.percentile(y, [1, 50, 99])
    gx = cv2.Sobel(y, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(y, cv2.CV_32F, 0, 1, ksize=3)
    gmag = np.sqrt(gx * gx + gy * gy)
    hist = np.histogram(y, bins=16, range=(0, 1))[0].astype(np.float32)
    hist /= hist.sum() + 1e-9
    ent = float(-(hist * np.log(hist + 1e-9)).sum())
    feats = [
        float(np.log1p(np.mean(y) * 50)),
        float(np.log1p(np.sqrt(b) * 500)),
        float(np.log1p(np.sqrt(a * max(p50, 1e-3)) * 500)),
        float(p99 - p1),
        float(np.mean(y > 0.92)),
        float(np.mean(y < 0.03)),
        float(np.log1p(np.mean(gmag) * 100)),
        ent,
        float(np.std(y)),
    ]
    return np.array(feats, np.float32)
