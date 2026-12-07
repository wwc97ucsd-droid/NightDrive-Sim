import os, sys, pickle
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from detection.metrics import average_precision

RES = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "data", "results")
for method in ["Input", "Gamma", "CLAHE", "PAX", "PAXP"]:
    d = pickle.load(open(os.path.join(RES, f"det_{method}.pkl"), "rb"))
    names = d["names"]
    idx = [i for i, n in enumerate(names) if "_0030_" in n]
    p = [d["preds"][i] for i in idx]
    g = [d["gts"][i] for i in idx]
    ap = average_precision(p, g, 0.5, 3)
    print(method, "0.3lx per-class AP50", [round(float(x), 3) for x in ap], "n", len(idx))
