import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, cv2
from nds.renderer import render_sample

out = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "data", "samples")
tiles = []
for seed in range(101, 110):
    img, boxes, meta = render_sample(seed, illum=1.0)
    vis = img.copy()
    for b in boxes:
        cv2.rectangle(vis, (int(b["x0"]), int(b["y0"])), (int(b["x1"]), int(b["y1"])), (0, 255, 0), 1)
    tiles.append(vis)
row1 = np.concatenate(tiles[:3], 1); row2 = np.concatenate(tiles[3:6], 1); row3 = np.concatenate(tiles[6:], 1)
cv2.imwrite(os.path.join(out, "montage.png"), cv2.cvtColor(np.concatenate([row1, row2, row3], 0), cv2.COLOR_RGB2BGR))
print("ok")
