"""Generate the NightDrive-Sim benchmark.

Splits
------
train  : 2400 scenes (40% daytime, 60% night at 10/3/1/0.3 lx, 15% rain)
val    : 240 scenes with the same mixture
test   : 40 scene seeds x 4 illuminance x {clear,rain} x {glare 1x,2x} = 640
ref    : 160 noise-free, well-exposed counterparts of the clear test scenes
shift  : 80 night scenes passed through an unseen camera pipeline
"""
import os
import sys
import json
import argparse
import numpy as np
import cv2
from multiprocessing import Pool

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "code"))

from nds.renderer import Scene  # noqa: E402

DATA = os.path.join(ROOT, "data", "nds")


def _task(t):
    kind, split, seed, illum, weather, glare, day = t
    sc = Scene(seed)
    if kind == "ref":
        out = sc.render_reference(illum, weather)
    else:
        out = sc.render(illum, weather, glare, day)
    if out is None:
        return None
    img, boxes, meta = out
    if kind == "ref":
        name = f"ref_{seed}_{int(illum*100):04d}.png"
        path = os.path.join(DATA, "test", "refs", name)
        cv2.imwrite(path, cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
        return dict(kind="ref", name=name, seed=seed, illum=illum)
    name = f"{split}_{seed}_{int(illum*100):04d}_{weather}_g{int(glare*10):02d}.png"
    if kind == "shift":
        rng = np.random.default_rng(seed)
        x = img.astype(np.float32) / 255.0
        x = np.power(x, 0.92)
        x = np.clip(x * np.array([1.02, 0.99, 0.96], np.float32), 0, 1)
        x = x + rng.normal(0, 2.5 / 255.0, x.shape).astype(np.float32)
        u8 = (np.clip(x, 0, 1) * 255 + 0.5).astype(np.uint8)
        ok, enc = cv2.imencode(".jpg", u8, [int(cv2.IMWRITE_JPEG_QUALITY), 70])
        img = cv2.imdecode(enc, cv2.IMREAD_COLOR) if ok else u8
    cv2.imwrite(os.path.join(DATA, split, "images", name), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
    return dict(kind=kind, split=split, name=name, seed=seed, illum=illum,
                weather=weather, glare=glare, day=bool(day),
                width=img.shape[1], height=img.shape[0], boxes=boxes)


def build_tasks():
    tasks = []
    rng = np.random.default_rng(2026)
    for split, n, seed0 in (("train", 2400, 10000), ("val", 240, 20000)):
        for i in range(n):
            seed = seed0 + i
            day = bool(rng.random() < 0.40)
            illum = 300.0 if day else float(rng.choice([10.0, 3.0, 1.0, 0.3]))
            weather = "rain" if rng.random() < 0.15 else "clear"
            tasks.append(("img", split, seed, illum, weather, 1.0, day))
    for seed in range(30000, 30040):
        for illum in (10.0, 3.0, 1.0, 0.3):
            for weather in ("clear", "rain"):
                for glare in (1.0, 2.0):
                    tasks.append(("img", "test", seed, illum, weather, glare, False))
            tasks.append(("ref", "test", seed, illum, "clear", 1.0, False))
    for seed in range(40000, 40080):
        tasks.append(("shift", "shift", seed, 1.0, "clear", 1.0, False))
    return tasks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    for sub in ("train", "val", "test", "shift"):
        os.makedirs(os.path.join(DATA, sub, "images"), exist_ok=True)
    os.makedirs(os.path.join(DATA, "test", "refs"), exist_ok=True)

    tasks = build_tasks()
    print(f"{len(tasks)} render tasks")
    records = {"train": [], "val": [], "test": [], "shift": [], "ref": []}
    with Pool(args.workers) as pool:
        for i, r in enumerate(pool.imap_unordered(_task, tasks, chunksize=8)):
            if r is None:
                continue
            records[r["kind"] if r["kind"] != "img" else r["split"]].append(r)
            if (i + 1) % 200 == 0:
                print(f"  {i+1}/{len(tasks)}", flush=True)

    for split in ("train", "val", "test", "shift"):
        recs = [r for r in records[split] if r.get("kind") != "ref"]
        recs.sort(key=lambda r: r["name"])
        with open(os.path.join(DATA, split, "labels.json"), "w") as f:
            json.dump(recs, f)
        print(split, len(recs))

    # dataset statistics
    stats = {}
    for split in ("train", "val", "test", "shift"):
        recs = [r for r in records[split] if r.get("kind") != "ref"]
        cls_count = {}
        areas = []
        for r in recs:
            for b in r["boxes"]:
                cls_count[b["cls"]] = cls_count.get(b["cls"], 0) + 1
                areas.append((b["x1"] - b["x0"]) * (b["y1"] - b["y0"]))
        stats[split] = dict(images=len(recs), instances=len(areas),
                            cls=cls_count,
                            area_median=float(np.median(areas)) if areas else 0,
                            area_p10=float(np.percentile(areas, 10)) if areas else 0,
                            area_p90=float(np.percentile(areas, 90)) if areas else 0,
                            inst_per_img=float(len(areas) / max(len(recs), 1)))
    with open(os.path.join(ROOT, "data", "metadata", "dataset_stats.json"), "w") as f:
        json.dump(stats, f, indent=2)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
