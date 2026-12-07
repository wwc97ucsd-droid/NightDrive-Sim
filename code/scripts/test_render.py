import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import cv2
from nds.renderer import render_sample

out = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "data", "samples")
os.makedirs(out, exist_ok=True)

for name, kw in [
    ("day", dict(illum=300.0, day=True)),
    ("lux10", dict(illum=10.0)),
    ("lux3", dict(illum=3.0)),
    ("lux1", dict(illum=1.0)),
    ("lux03", dict(illum=0.3)),
    ("rain1", dict(illum=1.0, weather="rain")),
]:
    img, boxes, meta = render_sample(7, **kw)
    cv2.imwrite(os.path.join(out, f"{name}.png"), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
    vis = img.copy()
    for b in boxes:
        cv2.rectangle(vis, (int(b["x0"]), int(b["y0"])), (int(b["x1"]), int(b["y1"])), (0, 255, 0), 1)
    cv2.imwrite(os.path.join(out, f"{name}_box.png"), cv2.cvtColor(vis, cv2.COLOR_RGB2BGR))
    print(name, meta, len(boxes), np.round(img.mean(axis=(0, 1)), 1))
