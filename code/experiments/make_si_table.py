import os, sys, json, pickle
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "code"))
from detection.metrics import evaluate

RES = os.path.join(ROOT, "data", "results")
DATA = os.path.join(ROOT, "data", "nds")
OUT = os.path.join(ROOT, "supplementary", "tables")
os.makedirs(OUT, exist_ok=True)
methods = ["Input", "CLAHE", "PAX", "PAXP"]
labels = {"Input": "Input", "CLAHE": "CLAHE", "PAX": "PAX", "PAXP": "PAX-P"}
data = {m: pickle.load(open(os.path.join(RES, f"det_{m}.pkl"), "rb")) for m in methods}
recs = {r["name"]: r for r in json.load(open(os.path.join(DATA, "test", "labels.json")))}
names = data["Input"]["names"]
rows = []
for il in [0.3, 1.0, 3.0, 10.0]:
    for w in ["clear", "rain"]:
        for g in [1.0, 2.0]:
            idx = [i for i, n in enumerate(names)
                   if abs(recs[n]["illum"] - il) < 1e-6 and recs[n]["weather"] == w and abs(recs[n]["glare"] - g) < 1e-6]
            vals = []
            for m in methods:
                p = [data[m]["preds"][i] for i in idx]
                gt = [data[m]["gts"][i] for i in idx]
                vals.append(evaluate(p, gt)["mAP"])
            rows.append((il, w, g, vals, len(idx)))

lines = []
for il, w, g, vals, n in rows:
    lines.append(f"{il:g} & {w} & {g:g} & {n} & " + " & ".join(f"{v:.3f}" for v in vals) + r" \\")

tex = r"""\begin{table}[t]
\centering
\caption{Detection mAP for every cell of the test grid. Each row aggregates the 39--40 scene layouts rendered under the stated illuminance, weather, and glare level.}
\label{tab:si_cond}
\begin{tabular}{cccccccc}
\toprule
Illum. (lx) & Weather & Glare & $n$ & Input & CLAHE & PAX & PAX-P \\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular}
\end{table}
"""
open(os.path.join(OUT, "tab_conditions.tex"), "w").write(tex)
print("ok")
for r in rows:
    print(r[0], r[1], r[2], r[4], [round(v, 3) for v in r[3]])
