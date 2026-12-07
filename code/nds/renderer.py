"""NightDrive-Sim: a physics-parameterised low-light driving-scene renderer.

The renderer produces a clean scene radiance image at 2x resolution, then applies
camera optics (veiling glare, motion blur, vignetting), a Poisson-Gaussian sensor
model, sRGB encoding and JPEG compression.  Ground-truth boxes and scene metadata
are returned together with the image, which makes the generator suitable for
paired enhancement and detection studies.

Author: Jiajie Li (NightDrive-Sim v1.0)
"""
from __future__ import annotations

import math
from dataclasses import dataclass, asdict
import numpy as np
import cv2

# ----------------------------------------------------------------------------- #
#  Camera and scene constants (metric units)
# ----------------------------------------------------------------------------- #
W, H = 384, 256            # output resolution
SS = 2                     # supersampling factor
W2, H2 = W * SS, H * SS

FOCAL = 600.0              # focal length in pixels at 2x resolution
CX = W2 / 2.0
HORIZON = 200.0            # horizon row at 2x resolution
CAM_H = 1.35               # camera height (m)
FULL_WELL = 12000.0        # full-well capacity (electrons)
READ_NOISE = 3.0           # read noise (electrons r.m.s.)
KAPPA = 8000.0             # electrons per unit normalised radiance

LANE_W = 3.5
LANES = [-LANE_W, 0.0, LANE_W]
ROAD_HALF = 5.25
SHOULDER = 8.4

CLASSES = ("car", "pedestrian", "sign")
CLS_ID = {c: i for i, c in enumerate(CLASSES)}


def project(x, y, z):
    """Project world points (x lateral, y height, z depth) to 2x image coords."""
    z = np.maximum(z, 1e-3)
    u = CX + FOCAL * np.asarray(x) / z
    v = HORIZON + FOCAL * (CAM_H - np.asarray(y)) / z
    return u, v


def _poly(pts, color):
    return np.asarray(pts, dtype=np.int32).reshape(-1, 1, 2), tuple(float(c) for c in color)


def _fill(img, pts, color, alpha=1.0):
    p, c = _poly(pts, color)
    if alpha >= 0.999:
        cv2.fillPoly(img, [p], c, lineType=cv2.LINE_AA)
    else:
        layer = img.copy()
        cv2.fillPoly(layer, [p], c, lineType=cv2.LINE_AA)
        cv2.addWeighted(layer, alpha, img, 1 - alpha, 0, dst=img)


def _shadow(img, cu, cv, rx, ry, strength=0.55):
    """Soft contact shadow used to anchor objects on the road."""
    mask = np.zeros(img.shape[:2], np.uint8)
    cv2.ellipse(mask, (int(cu), int(cv)), (max(2, int(rx)), max(1, int(ry))),
                0, 0, 360, 255, -1, cv2.LINE_AA)
    soft = cv2.GaussianBlur(mask.astype(np.float32) / 255.0, (0, 0), 3.0)[..., None]
    img *= (1.0 - strength * soft)


@dataclass
class SceneMeta:
    seed: int
    illuminance: float
    weather: str
    glare: float
    daytime: bool
    n_objects: int
    mean_depth: float


class Scene:
    """A single procedurally generated road segment, re-rendered under different
    illumination / weather / glare settings."""

    def __init__(self, seed: int):
        self.rng = np.random.default_rng(seed)
        self.seed = seed
        self._build_layout()

    # ------------------------------------------------------------------ #
    def _build_layout(self):
        rng = self.rng
        # objects -------------------------------------------------------
        self.cars, self.peds, self.signs = [], [], []
        self.crosswalk = None
        lanes = [-LANE_W, 0.0, LANE_W]

        # a leading vehicle in the ego lane is always present
        z0 = float(rng.uniform(11, 21))
        self.cars.append(dict(
            x=0.0, z=z0, w=float(rng.uniform(1.72, 1.92)),
            l=float(rng.uniform(4.2, 4.8)), h=float(rng.uniform(1.38, 1.60)),
            color=self._car_color(), oncoming=False, yaw=0.0))

        for _ in range(int(rng.integers(2, 5))):
            lane = float(lanes[int(rng.integers(0, 3))])
            zc = float(rng.uniform(14, 58))
            if any(abs(zc - c["z"]) < 5.5 and abs(lane - c["x"]) < 1.6 for c in self.cars):
                continue
            self.cars.append(dict(
                x=lane, z=zc, w=float(rng.uniform(1.70, 1.95)),
                l=float(rng.uniform(4.2, 4.9)), h=float(rng.uniform(1.35, 1.62)),
                color=self._car_color(), oncoming=False, yaw=0.0))

        if rng.random() < 0.55:
            zc = float(rng.uniform(24, 56))
            self.cars.append(dict(
                x=-LANE_W, z=zc, w=float(rng.uniform(1.70, 1.95)),
                l=float(rng.uniform(4.2, 4.9)), h=float(rng.uniform(1.35, 1.62)),
                color=self._car_color(), oncoming=True, yaw=math.pi))

        n_ped = int(rng.integers(1, 4))
        for k in range(n_ped):
            if k == 0 and rng.random() < 0.55:
                # crossing pedestrian on a marked crosswalk
                zc = float(rng.uniform(13.0, 17.0))
                xc = float(rng.uniform(-3.5, 3.5))
                self.crosswalk = 15.0
            else:
                side = 1 if rng.random() < 0.5 else -1
                xc = side * float(rng.uniform(5.7, 7.4))
                zc = float(rng.uniform(10, 36))
            self.peds.append(dict(x=xc, z=zc, h=float(rng.uniform(1.62, 1.85)),
                                  w=float(rng.uniform(0.44, 0.56)),
                                  coat=self._ped_color()))

        n_sign = int(rng.integers(0, 3))
        for _ in range(n_sign):
            side = 1 if rng.random() < 0.5 else -1
            self.signs.append(dict(x=side * float(rng.uniform(6.2, 7.2)),
                                   z=float(rng.uniform(10, 38)),
                                   r=float(rng.uniform(0.32, 0.40)),
                                   kind=int(rng.integers(0, 2))))
        # street lamps --------------------------------------------------
        self.lamps = []
        for z in (17.0, 31.0, 45.0, 59.0):
            self.lamps.append(dict(x=-8.6, z=z, h=8.0, p=1.0))
            self.lamps.append(dict(x=8.6, z=z + 7.0, h=8.0, p=1.0))
        # skyline -------------------------------------------------------
        self.buildings = []
        x = -40.0
        while x < 40.0:
            w = float(rng.uniform(2.5, 6.5))
            h = float(rng.uniform(3.0, 16.0))
            self.buildings.append((x, w, h, int(rng.integers(0, 12))))
            x += w + float(rng.uniform(0.4, 1.6))
        self.windows = []
        for (bx, bw, bh, nwin) in self.buildings:
            for _ in range(nwin):
                self.windows.append((bx + float(rng.uniform(0.2, bw - 0.2)),
                                     float(rng.uniform(0.15, bh - 0.3)),
                                     float(rng.uniform(0.12, 0.22)),
                                     float(rng.uniform(0.18, 0.32))))
        # road texture --------------------------------------------------
        tex = rng.normal(0, 1, (H2 // 4, W2 // 4)).astype(np.float32)
        tex = cv2.GaussianBlur(tex, (0, 0), 1.2)
        tex = cv2.resize(tex, (W2, H2), interpolation=cv2.INTER_CUBIC)
        tex = (tex - tex.min()) / (np.ptp(tex) + 1e-6)
        self.road_tex = tex.astype(np.float32)

    def _car_color(self):
        palette = [(0.32, 0.04, 0.05), (0.05, 0.08, 0.30), (0.06, 0.06, 0.07),
                   (0.55, 0.55, 0.56), (0.10, 0.12, 0.14), (0.42, 0.10, 0.06),
                   (0.20, 0.22, 0.25)]
        return palette[int(self.rng.integers(0, len(palette)))]

    def _ped_color(self):
        palette = [(0.035, 0.035, 0.045), (0.10, 0.07, 0.05), (0.05, 0.06, 0.08),
                   (0.14, 0.10, 0.08)]
        return palette[int(self.rng.integers(0, len(palette)))]

    # ------------------------------------------------------------------ #
    def _illumination(self, illum: float, day: bool):
        """Return a callable E(x, z) giving RGB scene illuminance (lux) at a
        ground point, plus the scalar ambient level."""
        amb = 300.0 if day else 0.09 * illum
        lamps = [] if day else [(l["x"], l["z"], l["h"], 13.0 * illum / 10.0 * l["p"]) for l in self.lamps]
        amb_tint = np.array([1.0, 1.0, 1.0], np.float32) if day else np.array([0.62, 0.74, 1.00], np.float32)
        lamp_tint = np.array([1.00, 0.80, 0.58], np.float32)
        head_tint = np.array([1.00, 0.96, 0.90], np.float32)

        def E(x, z):
            x = np.asarray(x, dtype=np.float32)
            z = np.asarray(z, dtype=np.float32)
            lamp = 0.0 * x
            for lx, lz, lh, p in lamps:
                d2 = (x - lx) ** 2 + (z - lz) ** 2 + lh ** 2
                lamp = lamp + p * lh * lh / (d2 + 1e-3)
            beam = 0.0 * x
            for sx in (-0.78, 0.78):
                beam = beam + np.exp(-((x - sx) / (1.6 + 0.30 * np.maximum(z, 1.0))) ** 2)
            head = 0.0 if day else 8.0 * illum / 10.0 * np.exp(-(z / 45.0) ** 2) / (1.0 + z / 25.0) ** 2
            head = head * beam + (0.0 if day else 1.5 * illum / 10.0 * np.exp(-z / 16.0))
            out = np.stack([amb * amb_tint[0] + lamp * lamp_tint[0] + head * head_tint[0],
                            amb * amb_tint[1] + lamp * lamp_tint[1] + head * head_tint[1],
                            amb * amb_tint[2] + lamp * lamp_tint[2] + head * head_tint[2]], axis=-1)
            return np.asarray(out, np.float32)
        return E, amb

    # ------------------------------------------------------------------ #
    def render(self, illuminance: float = 1.0, weather: str = "clear",
               glare: float = 1.0, daytime: bool = False, clean: bool = False):
        rng = np.random.default_rng(self.seed * 7919 + int(illuminance * 100))
        E, amb = self._illumination(illuminance, daytime)

        img = np.zeros((H2, W2, 3), np.float32)
        depth = np.full((H2, W2), 1e4, np.float32)

        # ---------------- sky ----------------
        v = np.arange(H2, dtype=np.float32)[:, None]
        if daytime:
            sky_top = np.array([10.0, 14.0, 22.0], np.float32)
            sky_hor = np.array([20.0, 23.0, 26.0], np.float32)
        else:
            sky_top = np.array([0.0025, 0.0035, 0.0080], np.float32)
            sky_hor = np.array([0.0095, 0.0105, 0.0140], np.float32)
        t = np.clip(v / HORIZON, 0, 1)
        sky = sky_hor[None, None, :] * (1 - t)[..., None] + sky_top[None, None, :] * t[..., None]
        sky = np.repeat(sky, W2, axis=1)
        if not daytime:
            sky = sky * (0.55 + 0.45 * min(1.0, illuminance / 10.0))
            glow = np.exp(-((v - HORIZON) / 26.0) ** 2) * (illuminance / 10.0)
            sky = sky + glow[..., None] * np.array([0.020, 0.012, 0.006], np.float32)
        img[:] = sky

        # ---------------- buildings ----------------
        for (bx, bw, bh, _) in self.buildings:
            x0, x1 = bx, bx + bw
            z = 90.0
            u0, v0 = project(x0, 0, z)
            u1, v1 = project(x1, bh, z)
            uu0, uu1 = int(np.clip(u0, -50, W2 + 50)), int(np.clip(u1, -50, W2 + 50))
            vv0, vv1 = int(np.clip(v1, 0, HORIZON + 4)), int(np.clip(v0, 0, H2))
            if uu1 <= uu0:
                continue
            if daytime:
                base = np.array([0.9, 0.9, 1.0], np.float32)
            else:
                base = np.array([0.045, 0.045, 0.052], np.float32) * (0.4 + 0.6 * amb / 10.0)
            cv2.rectangle(img, (uu0, vv0), (uu1, vv1), tuple(float(c) for c in base), -1)
        for (wx, wy, ww, wh) in self.windows:
            z = 90.0
            u0, v0 = project(wx, wy, z)
            u1, v1 = project(wx + ww, wy + wh, z)
            c = np.array([0.65, 0.52, 0.30], np.float32) * (0.22 if not daytime else 0.10)
            cv2.rectangle(img, (int(u0), int(v1)), (int(u1), int(v0)), tuple(float(x) for x in c), -1)

        # ---------------- road ----------------
        ys, xs = np.mgrid[0:H2, 0:W2].astype(np.float32)
        road = ys > HORIZON + 1.0
        zmap = np.where(road, FOCAL * CAM_H / np.maximum(ys - HORIZON, 1e-2), 1e4)
        xmap = (xs - CX) * zmap / FOCAL
        road = road & (np.abs(xmap) < SHOULDER) & (zmap < 160)
        shade = 0.070 + 0.030 * self.road_tex
        if daytime:
            shade = 0.10 + 0.03 * self.road_tex
        Eroad = E(xmap, zmap) / 10.0
        road_rgb = shade[..., None] * Eroad * np.array([1.0, 0.98, 0.95], np.float32)
        img[road] = road_rgb[road]

        # lane markings
        def paint_line(xl, dashed, width=0.065, albedo=0.62):
            m = road & (np.abs(np.abs(xmap) - abs(xl)) < width)
            if dashed:
                m &= (np.mod(zmap, 9.0) < 3.0)
            c = albedo * Eroad * np.array([1.0, 0.97, 0.88], np.float32)
            img[m] = c[m]
        for xl in (-5.15, 5.15):
            paint_line(xl, False, 0.07, 0.55)
        for xl in (-1.75, 1.75):
            paint_line(xl, True, 0.06, 0.60)

        # crosswalk
        if self.crosswalk is not None:
            zc0 = self.crosswalk
            m = road & (zmap > zc0 - 1.6) & (zmap < zc0 + 1.6) & (np.mod(xmap, 1.25) < 0.62)
            c = 0.50 * Eroad * np.array([1.0, 0.97, 0.90], np.float32)
            img[m] = c[m]

        # road distance buffer
        depth[road] = zmap[road]

        # ---------------- street lamps ----------------
        for l in self.lamps:
            u0, v0 = project(l["x"], 0, l["z"])
            u1, v1 = project(l["x"] + (1.4 if l["x"] > 0 else -1.4), l["h"], l["z"])
            cv2.line(img, (int(u0), int(v0)), (int(u1), int(v1)), (0.02, 0.02, 0.025), 3, cv2.LINE_AA)
            head_c = np.array([1.0, 0.92, 0.72], np.float32) * (2.6 * illuminance / 10.0 + 0.05)
            cv2.circle(img, (int(u1), int(v1)), 5, tuple(float(c) for c in head_c), -1, cv2.LINE_AA)
            depth[int(v0) - 2:int(v1) + 2, int(min(u0, u1)) - 1:int(max(u0, u1)) + 2] = l["z"]

        # ---------------- objects ----------------
        objs = []
        for c in self.cars:
            objs.append(("car", c["z"], c))
        for p in self.peds:
            objs.append(("pedestrian", p["z"], p))
        for s in self.signs:
            objs.append(("sign", s["z"], s))
        objs.sort(key=lambda o: -o[1])

        boxes, depths, vis = [], [], []
        for kind, zc, o in objs:
            if kind == "car":
                box = self._draw_car(img, o, E, amb, depth)
            elif kind == "pedestrian":
                box = self._draw_ped(img, o, E, amb, depth)
            else:
                box = self._draw_sign(img, o, E, amb, depth)
            if box is not None:
                boxes.append(box)
                depths.append(zc)

        # ---------------- atmospheric haze ----------------
        if not daytime:
            f = np.clip(1.0 - np.exp(-(np.maximum(depth, 0.0) - 5.0) / 95.0), 0.0, 0.85)
            f = np.where(depth > 1000.0, 0.0, f).astype(np.float32)
            hz = np.array([0.010, 0.010, 0.012], np.float32) * (0.5 + 0.5 * min(1.0, illuminance / 10.0))
            img = img * (1.0 - f[..., None]) + hz * f[..., None]

        # ---------------- optics ----------------
        # motion blur (zoom blur around vanishing point)
        mblur = 0.0 if (daytime or clean) else 0.012
        if mblur > 0:
            acc = img.copy()
            for k, s in enumerate((1.0 + mblur, 1.0 + 0.5 * mblur)):
                M = cv2.getRotationMatrix2D((CX, HORIZON), 0, s)
                acc = acc + cv2.warpAffine(img, M, (W2, H2), flags=cv2.INTER_LINEAR)
            img = acc / 3.0

        # vignetting
        yy, xx = np.mgrid[0:H2, 0:W2].astype(np.float32)
        r2 = ((xx - CX) / (W2 / 2)) ** 2 + ((yy - H2 / 2) / (H2 / 2)) ** 2
        img *= (1.0 - 0.22 * r2)[..., None]

        # downsample
        img = cv2.resize(img, (W, H), interpolation=cv2.INTER_AREA)

        # ---------------- sensor ----------------
        m_gain = float(np.clip(10.0 / max(illuminance, 1e-3), 0.0125, 2.5))
        e_img = KAPPA * img * m_gain
        e_img = np.clip(e_img, 0, FULL_WELL * 1.2)
        if not clean:
            e_img = np.random.default_rng(rng.integers(1 << 30)).poisson(e_img).astype(np.float32)
            e_img += np.random.default_rng(rng.integers(1 << 30)).normal(0, READ_NOISE, e_img.shape).astype(np.float32)
        lin = np.clip(e_img / FULL_WELL, 0, 1.0)
        lin = np.round(lin * 4095.0) / 4095.0
        srgb = np.where(lin <= 0.0031308, 12.92 * lin, 1.055 * np.power(np.maximum(lin, 0), 1 / 2.4) - 0.055)
        srgb = np.clip(srgb, 0, 1)

        # ---------------- veiling glare / bloom ----------------
        lum = srgb @ np.array([0.2126, 0.7152, 0.0722], np.float32)
        bright = np.clip(lum - 0.62, 0, None)[..., None] * srgb
        b1 = cv2.GaussianBlur(bright, (0, 0), 3.0)
        b2 = cv2.GaussianBlur(bright, (0, 0), 11.0)
        gscale = 0.35 if clean else 1.0
        srgb = np.clip(srgb + glare * gscale * (0.55 * b1 + 0.30 * b2), 0, 1)

        # ---------------- weather ----------------
        if weather == "rain":
            Hh, Ww = srgb.shape[:2]
            layer = srgb.copy()
            n = 260
            x0 = np.random.default_rng(rng.integers(1 << 30)).integers(0, Ww, n)
            y0 = np.random.default_rng(rng.integers(1 << 30)).integers(0, Hh, n)
            ln = np.random.default_rng(rng.integers(1 << 30)).integers(4, 12, n)
            for a, b, L in zip(x0, y0, ln):
                cv2.line(layer, (int(a), int(b)), (int(a - 1), int(b + L)), (0.72, 0.76, 0.82), 1, cv2.LINE_AA)
            srgb = cv2.addWeighted(layer, 0.22, srgb, 0.78, 0)
            srgb = np.clip(srgb * 0.92 + 0.035, 0, 1)

        # ---------------- compression ----------------
        u8 = (np.clip(srgb, 0, 1) * 255.0 + 0.5).astype(np.uint8)
        if not clean:
            ok, enc = cv2.imencode(".jpg", u8, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
            if ok:
                u8 = cv2.imdecode(enc, cv2.IMREAD_COLOR)
        img8 = u8

        # ---------------- GT boxes ----------------
        out_boxes = []
        for (cls, x0, y0, x1, y1), z in zip(boxes, depths):
            raw_area = max((x1 - x0) * (y1 - y0), 1.0)
            x0 = float(np.clip(x0 / SS, 0, W - 1)); x1 = float(np.clip(x1 / SS, 0, W - 1))
            y0 = float(np.clip(y0 / SS, 0, H - 1)); y1 = float(np.clip(y1 / SS, 0, H - 1))
            if x1 - x0 < 10 or y1 - y0 < 10:
                continue
            if z > 58:
                continue
            if ((x1 - x0) * (y1 - y0) * SS * SS) / raw_area < 0.60:
                continue
            out_boxes.append(dict(cls=cls, x0=x0, y0=y0, x1=x1, y1=y1, depth=z))
        # crude occlusion suppression: drop boxes largely covered by nearer boxes
        keep = []
        for i, b in enumerate(out_boxes):
            area = (b["x1"] - b["x0"]) * (b["y1"] - b["y0"])
            occ = 0.0
            for j, c in enumerate(out_boxes):
                if i == j or c["depth"] >= b["depth"]:
                    continue
                iw = max(0.0, min(b["x1"], c["x1"]) - max(b["x0"], c["x0"]))
                ih = max(0.0, min(b["y1"], c["y1"]) - max(b["y0"], c["y0"]))
                occ += iw * ih / max(area, 1.0)
            if occ < 0.55:
                keep.append(b)
        out_boxes = keep
        if len(out_boxes) < 2:
            return None

        meta = SceneMeta(self.seed, float(illuminance), weather, float(glare),
                         bool(daytime), len(out_boxes),
                         float(np.mean([b["depth"] for b in out_boxes])))
        return img8, out_boxes, meta

    # ------------------------------------------------------------------ #
    def render_reference(self, illuminance: float, weather: str = "clear"):
        """Noise-free, well-exposed counterpart of the same scene, used as the
        full-reference target for enhancement evaluation."""
        return self.render(illuminance * 20.0, weather, glare=0.4, clean=True)

    # ------------------------------------------------------------------ #
    def _light_at(self, E, x, z):
        return np.asarray(E(x, z), np.float32) / 10.0

    def _draw_car(self, img, o, E, amb, depth):
        xc, zc, w, l, h = o["x"], o["z"], o["w"], o["l"], o["h"]
        zn, zf = zc - l / 2, zc + l / 2
        x0, x1 = xc - w / 2, xc + w / 2
        El = self._light_at(E, xc, zc) * 0.85 + np.array([0.55, 0.68, 1.0], np.float32) * (amb / 10.0) * 0.15
        col = np.array(o["color"], np.float32) * El
        _shadow(img, project(xc, 0, zn)[0], project(xc, 0, zn)[1] + 2,
                FOCAL * w * 0.60 / zn, FOCAL * 0.05 / zn)
        # rear / front face
        p_nb_l = project(x0, 0, zn); p_nb_r = project(x1, 0, zn)
        p_nt_l = project(x0, h, zn); p_nt_r = project(x1, h, zn)
        face = [(p_nb_l[0], p_nb_l[1]), (p_nb_r[0], p_nb_r[1]),
                (p_nt_r[0], p_nt_r[1]), (p_nt_l[0], p_nt_l[1])]
        _fill(img, face, col * 1.0)
        # top face (visible when camera is above the roof)
        if CAM_H > h:
            p_fb_l = project(x0, 0, zf); p_fb_r = project(x1, 0, zf)
            p_ft_l = project(x0, h, zf); p_ft_r = project(x1, h, zf)
            top = [(p_nt_l[0], p_nt_l[1]), (p_nt_r[0], p_nt_r[1]),
                   (p_ft_r[0], p_ft_r[1]), (p_ft_l[0], p_ft_l[1])]
            _fill(img, top, col * 1.18)
        # visible side face
        sx = x0 if xc > 0 else x1
        pb = project(sx, 0, zn); pt = project(sx, h, zn)
        fb = project(sx, 0, zf); ft = project(sx, h, zf)
        side = [(pb[0], pb[1]), (fb[0], fb[1]), (ft[0], ft[1]), (pt[0], pt[1])]
        _fill(img, side, col * 0.80)

        # window / lights on the facing plane
        def uv(xx, yy):
            return float(project(xx, yy, zn)[0]), float(project(xx, yy, zn)[1])
        # rear window
        wl0 = uv(x0 + 0.22 * w, h * 0.92); wl1 = uv(x1 - 0.22 * w, h * 0.58)
        cv2.rectangle(img, (int(wl0[0]), int(wl0[1])), (int(wl1[0]), int(wl1[1])),
                      tuple(float(c) for c in np.array([0.008, 0.010, 0.014])), -1)
        if not o["oncoming"]:
            # tail lights (emissive)
            for s in (-1, 1):
                lx = xc + s * (w / 2 - 0.24)
                a = uv(lx - 0.13, h * 0.62); b = uv(lx + 0.13, h * 0.50)
                cv2.rectangle(img, (int(a[0]), int(a[1])), (int(b[0]), int(b[1])),
                              (0.75, 0.05, 0.03), -1, cv2.LINE_AA)
            # license plate
            a = uv(xc - 0.22, h * 0.40); b = uv(xc + 0.22, h * 0.30)
            cv2.rectangle(img, (int(a[0]), int(a[1])), (int(b[0]), int(b[1])),
                          (0.45, 0.44, 0.40), -1)
        else:
            for s in (-1, 1):
                lx = xc + s * (w / 2 - 0.26)
                a = uv(lx - 0.15, h * 0.60); b = uv(lx + 0.15, h * 0.48)
                cv2.rectangle(img, (int(a[0]), int(a[1])), (int(b[0]), int(b[1])),
                              (2.4, 2.2, 1.7), -1, cv2.LINE_AA)

        yb = project(xc, 0, zn)[1]
        yt = project(xc, h, zn)[1]
        xl = project(x0, 0, zn)[0]; xr = project(x1, 0, zn)[0]
        depth[int(yb):int(max(yt, 0)), int(xl):int(xr)] = zc
        return ("car", xl, yt, xr, yb)

    def _draw_ped(self, img, o, E, amb, depth):
        xc, zc, h, w = o["x"], o["z"], o["h"], o["w"]
        yb = project(xc, 0, zc)[1]
        yt = project(xc, h, zc)[1]
        u = project(xc, 0, zc)[0]
        half = FOCAL * w / 2 / zc
        # illumination at the pedestrian: headlight is the dominant source
        Eh = self._light_at(E, xc, zc)
        base = np.array(o["coat"], np.float32) * (Eh * 0.55 + np.array([0.55, 0.68, 1.0], np.float32) * (amb / 10.0) * 0.20)
        _shadow(img, u, yb + 1, half * 1.25, max(1.0, FOCAL * 0.04 / zc), 0.45)
        cv2.rectangle(img, (int(u - half), int(yt)), (int(u + half), int(yb)),
                      tuple(float(c) for c in base), -1, cv2.LINE_AA)
        # head
        hr = max(2.0, FOCAL * 0.105 / zc)
        cv2.circle(img, (int(u), int(yt + hr * 0.9)), int(hr),
                   tuple(float(c) for c in base * 0.8), -1, cv2.LINE_AA)
        # retro-reflective vest panel
        retro = np.array([0.52, 0.58, 0.16], np.float32) * (0.30 + 7.0 * float(Eh.mean()))
        v0 = project(xc, h * 0.62, zc)[1]
        v1 = project(xc, h * 0.42, zc)[1]
        cv2.rectangle(img, (int(u - half * 0.92), int(v0)), (int(u + half * 0.92), int(v1)),
                      tuple(float(c) for c in np.clip(retro, 0, 2.0)), -1, cv2.LINE_AA)
        for yy in (0.46, 0.56):
            vv = project(xc, h * yy, zc)[1]
            cv2.line(img, (int(u - half * 0.95), int(vv)), (int(u + half * 0.95), int(vv)),
                     (0.85, 0.88, 0.72), max(1, int(0.035 * FOCAL / zc)), cv2.LINE_AA)
        # ankle band
        vv = project(xc, h * 0.10, zc)[1]
        cv2.line(img, (int(u - half * 0.8), int(vv)), (int(u + half * 0.8), int(vv)),
                 tuple(float(c) for c in np.clip(retro * 0.7, 0, 2.0)), max(1, int(0.03 * FOCAL / zc)),
                 cv2.LINE_AA)
        depth[int(yt):int(yb), int(u - half):int(u + half)] = zc
        return ("pedestrian", u - half, yt, u + half, yb)

    def _draw_sign(self, img, o, E, amb, depth):
        xc, zc, r = o["x"], o["z"], o["r"]
        # pole
        pb = project(xc, 0, zc); pt = project(xc, 2.05, zc)
        cv2.line(img, (int(pb[0]), int(pb[1])), (int(pt[0]), int(pt[1])),
                 (0.03, 0.03, 0.035), 3, cv2.LINE_AA)
        Eh = float(self._light_at(E, xc, zc).mean())
        gain = 0.30 + 10.0 * Eh
        c = np.array([0.90, 0.90, 0.86], np.float32) * min(gain, 1.6)
        cu = project(xc, 2.35, zc)[0]; cvv = project(xc, 2.35, zc)[1]
        rr = max(2.0, FOCAL * r / zc)
        cv2.circle(img, (int(cu), int(cvv)), int(rr), (0.65, 0.05, 0.05), -1, cv2.LINE_AA)
        cv2.circle(img, (int(cu), int(cvv)), int(rr * 0.72), tuple(float(x) for x in c), -1, cv2.LINE_AA)
        if o["kind"] == 0:
            cv2.rectangle(img, (int(cu - rr * 0.36), int(cvv - rr * 0.16)),
                          (int(cu + rr * 0.36), int(cvv + rr * 0.16)),
                          (0.10, 0.10, 0.10), -1)
        else:
            pts = np.array([[cu, cvv - rr * 0.42], [cu - rr * 0.42, cvv + rr * 0.35],
                            [cu + rr * 0.42, cvv + rr * 0.35]], np.int32)
            cv2.fillPoly(img, [pts], (0.10, 0.10, 0.10), cv2.LINE_AA)
        depth[int(cvv - rr):int(cvv + rr), int(cu - rr):int(cu + rr)] = zc
        return ("sign", cu - rr, cvv - rr, cu + rr, cvv + rr)


def render_sample(seed: int, illum: float, weather="clear", glare=1.0, day=False):
    for s in range(seed, seed + 40):
        out = Scene(s).render(illum, weather, glare, day)
        if out is not None:
            return out
    raise RuntimeError("no valid scene")
