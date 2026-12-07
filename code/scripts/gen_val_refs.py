import os, sys
from multiprocessing import Pool
import cv2
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "code"))
from nds.renderer import Scene

OUT = os.path.join(ROOT, "data", "nds", "val", "refs")
os.makedirs(OUT, exist_ok=True)


def task(a):
    seed, illum = a
    out = Scene(seed).render_reference(illum, "clear")
    if out is None:
        return None
    img = out[0]
    cv2.imwrite(os.path.join(OUT, f"ref_{seed}_{int(illum*100):04d}.png"),
                cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
    return 1


if __name__ == "__main__":
    tasks = [(s, i) for s in range(20000, 20060) for i in (10.0, 3.0, 1.0, 0.3)]
    with Pool(6) as p:
        print(sum(x for x in p.map(task, tasks) if x))
