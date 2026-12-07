import os, sys, json
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RES = os.path.join(ROOT, "data", "results")
OUT = os.path.join(ROOT, "manuscript", "tables")
os.makedirs(OUT, exist_ok=True)

enh = pd.read_csv(os.path.join(RES, "enhancement_metrics.csv"))
det = pd.read_csv(os.path.join(RES, "detection_summary.csv"))
main = det[det["condition"].isna()].set_index("method")
cond = det[det["condition"].astype(str).str.startswith("illum=")]
shift = json.load(open(os.path.join(RES, "shift_results.json")))
icc = json.load(open(os.path.join(RES, "icc.json")))


def bold(vals, best="max", fmt="{:.3f}"):
    arr = np.array([float(v) for v in vals])
    idx = int(np.argmax(arr) if best == "max" else np.argmin(arr))
    return [("\\textbf{" + fmt.format(v) + "}") if i == idx else fmt.format(v) for i, v in enumerate(vals)]


# siunitx numeric columns.  These use the native S[table-format=...] syntax;
# the alignment is centred by the S column itself.
S3 = "S[table-format=1.3]"
S2 = "S[table-format=1.2]"
S1 = "S[table-format=1.1]"


def table_enhancement():
    order = ["Input", "Gamma", "CLAHE", "MSR", "LIME", "Zero-DCE", "PAX"]
    rows = []
    for m in order:
        s = enh[enh["method"] == m]
        rows.append([m, s["psnr"].mean(), s["ssim"].mean(), s["de"].mean(),
                     s["psnr_dark"].mean(), s["psnr_bright"].mean(), s["time_ms"].mean()])
    cols = list(zip(*[r[1:] for r in rows]))
    fm = [bold(c, "max", "{:.2f}") for c in cols[:1]] + [bold(cols[1], "max", "{:.3f}")] + \
         [bold(cols[2], "min", "{:.3f}")] + [bold(c, "max", "{:.2f}") for c in cols[3:5]] + \
         [bold(cols[5], "min", "{:.1f}")]
    lines = []
    for i, r in enumerate(rows):
        t = "n/a" if r[0] == "Input" else fm[5][i]
        lines.append(f"{r[0]} & {fm[0][i]} & {fm[1][i]} & {fm[2][i]} & {fm[3][i]} & {fm[4][i]} & {t} \\\\")
    tex = r"""\begin{table}[t]
\centering
\caption{Enhancement quality against the paired noise-free reference, measured on the clear, glare-free subset of the test split (39 scenes per illuminance, 156 frames in total). The detection results in Tables~\ref{tab:detection}--\ref{tab:robust} are computed on the complete 624-frame test grid and are therefore not directly comparable with this table. PSNR$_{\mathrm{dark}}$ and PSNR$_{\mathrm{bright}}$ restrict the average to reference pixels below 30 and above 140 (8-bit). Runtimes are measured at $384\times256$ on an RTX 3080 Laptop GPU.}
\label{tab:enhancement}
\begin{tabular}{l S[table-format=1.3] S[table-format=1.3] S[table-format=1.3] S[table-format=1.2] S[table-format=1.2] S[table-format=1.1]}
\toprule
Method & {PSNR (dB) $\uparrow$} & {SSIM $\uparrow$} & {$\Delta E$ $\downarrow$} & {PSNR$_{\mathrm{dark}}$ $\uparrow$} & {PSNR$_{\mathrm{bright}}$ $\uparrow$} & {Time (ms) $\downarrow$} \\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular}
\end{table}
"""
    open(os.path.join(OUT, "tab_enhancement.tex"), "w").write(tex)


def table_detection():
    order = ["Input", "Gamma", "CLAHE", "MSR", "LIME", "Zero-DCE", "PAX", "PAX-P"]
    fields = ["AP50", "AP75", "mAP", "APs", "APm", "ECE"]
    rows = [[m] + [float(main.loc[m, f]) for f in fields] for m in order]
    cols = list(zip(*[r[1:] for r in rows]))
    bolds = [bold(c, "min" if i == 5 else "max", "{:.3f}") for i, c in enumerate(cols)]
    lines = [f"{r[0]} & " + " & ".join(bolds[j][i] for j in range(6)) + r" \\" for i, r in enumerate(rows)]
    tex = r"""\begin{table}[t]
\centering
\caption{Detection results on the full test grid (624 images: four illuminance levels, clear and rain, two glare levels) with the detector trained on well-lit data. AP is reported at IoU thresholds 0.50 and 0.75, together with COCO-style mAP, small- and medium-object AP, and expected calibration error (ECE, 15 bins). Best value per column in bold.}
\label{tab:detection}
\begin{tabular}{l S[table-format=1.3] S[table-format=1.3] S[table-format=1.3] S[table-format=1.3] S[table-format=1.3] S[table-format=1.3]}
\toprule
Method & \multicolumn{1}{c}{AP$_{50}$ $\uparrow$} & \multicolumn{1}{c}{AP$_{75}$ $\uparrow$} & \multicolumn{1}{c}{mAP $\uparrow$} & \multicolumn{1}{c}{AP$_s$ $\uparrow$} & \multicolumn{1}{c}{AP$_m$ $\uparrow$} & \multicolumn{1}{c}{ECE $\downarrow$} \\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular}
\end{table}
"""
    open(os.path.join(OUT, "tab_detection.tex"), "w").write(tex)


def table_illum():
    order = ["Input", "Gamma", "CLAHE", "MSR", "LIME", "Zero-DCE", "PAX", "PAX-P"]
    levels = [0.3, 1.0, 3.0, 10.0]
    rows = []
    for m in order:
        vals = []
        for l in levels:
            r = cond[(cond["condition"] == f"illum={l}") & (cond["method"] == m)].iloc[0]
            vals += [float(r["mAP"]), float(r["AP75"])]
        rows.append([m] + vals)
    cols = list(zip(*[r[1:] for r in rows]))
    bolds = [bold(c, "max", "{:.3f}") for c in cols]
    lines = [f"{r[0]} & " + " & ".join(bolds[j][i] for j in range(8)) + r" \\" for i, r in enumerate(rows)]
    tex = r"""\begin{table*}[t]
\centering
\caption{Detection accuracy as a function of illuminance. Each cell pair reports mAP / AP$_{75}$; the best value in each column is shown in bold.}
\label{tab:illum}
\begin{tabular}{l S[table-format=1.3] S[table-format=1.3] S[table-format=1.3] S[table-format=1.3] S[table-format=1.3] S[table-format=1.3] S[table-format=1.3] S[table-format=1.3]}
\toprule
\multirow{2}{*}{Method} & \multicolumn{2}{c}{0.3 lx} & \multicolumn{2}{c}{1 lx} & \multicolumn{2}{c}{3 lx} & \multicolumn{2}{c}{10 lx} \\
\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}\cmidrule(lr){8-9}
 & \multicolumn{1}{c}{mAP} & \multicolumn{1}{c}{AP$_{75}$} & \multicolumn{1}{c}{mAP} & \multicolumn{1}{c}{AP$_{75}$} & \multicolumn{1}{c}{mAP} & \multicolumn{1}{c}{AP$_{75}$} & \multicolumn{1}{c}{mAP} & \multicolumn{1}{c}{AP$_{75}$} \\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular}
\end{table*}
"""
    open(os.path.join(OUT, "tab_illum.tex"), "w").write(tex)


def table_class():
    """Per-class AP50 at 0.3 lx, read from the authoritative results CSV."""
    order = ["Input", "Gamma", "CLAHE", "PAX", "PAX-P"]
    rows = []
    for m in order:
        r = cond[(cond["condition"] == "illum=0.3") & (cond["method"] == m)].iloc[0]
        vals = [float(x) for x in str(r["per_class_AP50"]).split()]
        rows.append([m] + vals)
    cols = list(zip(*[r[1:] for r in rows]))
    bolds = [bold(c, "max", "{:.3f}") for c in cols]
    lines = [f"{r[0]} & " + " & ".join(bolds[j][i] for j in range(3)) + r" \\" for i, r in enumerate(rows)]
    tex = r"""\begin{table}[t]
\centering
\caption{Per-class AP$_{50}$ at 0.3 lx (39 test frames). Enhancement is most beneficial for pedestrians and cars, whereas strong processing slightly reduces the accuracy of the already bright traffic signs.}
\label{tab:class}
\begin{tabular}{l S[table-format=1.3] S[table-format=1.3] S[table-format=1.3]}
\toprule
Method & \multicolumn{1}{c}{Car} & \multicolumn{1}{c}{Pedestrian} & \multicolumn{1}{c}{Sign} \\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular}
\end{table}
"""
    open(os.path.join(OUT, "tab_class.tex"), "w").write(tex)


def table_ablation():
    order = ["Input", "PAX-NoLocal", "PAX-NoDenoise", "PAX", "PAX-P"]
    fields = ["AP50", "AP75", "mAP", "ECE"]
    rows = [[m] + [float(main.loc[m, f]) for f in fields] for m in order]
    cols = list(zip(*[r[1:] for r in rows]))
    bolds = [bold(c, "min" if i == 3 else "max", "{:.3f}") for i, c in enumerate(cols)]
    lines = [f"{r[0]} & " + " & ".join(bolds[j][i] for j in range(4)) + r" \\" for i, r in enumerate(rows)]
    tex = r"""\begin{table}[t]
\centering
\caption{Ablation of the proposed pipeline. ``No local'' disables the illumination-dependent gain ($\beta=0$); ``No denoise'' disables the bilateral stage; ``PAX'' uses a fixed operating point and ``PAX-P'' the learned policy. ECE is computed with 15 bins. Best value per column in bold.}
\label{tab:ablation}
\begin{tabular}{l S[table-format=1.3] S[table-format=1.3] S[table-format=1.3] S[table-format=1.3]}
\toprule
Method & \multicolumn{1}{c}{AP$_{50}$} & \multicolumn{1}{c}{AP$_{75}$} & \multicolumn{1}{c}{mAP} & \multicolumn{1}{c}{ECE $\downarrow$} \\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular}
\end{table}
"""
    open(os.path.join(OUT, "tab_ablation.tex"), "w").write(tex)


def table_robustness():
    order = ["Input", "Gamma", "CLAHE", "PAX", "PAX-P"]
    rows = []
    for m in order:
        vals = []
        for key, val in [("weather=rain", None), ("glare=2.0", None)]:
            r = det[(det["method"] == m) & (det["condition"] == key)]
            vals.append(float(r["mAP"].values[0]))
        vals.append(float(shift[m]["mAP"]))
        vals.append(float(shift[m]["ECE"]))
        rows.append([m] + vals)
    cols = list(zip(*[r[1:] for r in rows]))
    bolds = [bold(c, "min" if i == 3 else "max", "{:.3f}") for i, c in enumerate(cols)]
    lines = [f"{r[0]} & " + " & ".join(bolds[j][i] for j in range(4)) + r" \\" for i, r in enumerate(rows)]
    tex = r"""\begin{table}[t]
\centering
\caption{Robustness under rain, strong glare, and an unseen camera response. mAP is reported for the first three conditions; ECE is reported for the 77-frame unseen-camera (shift) set. Best value per column in bold.}
\label{tab:robust}
\begin{tabular}{l S[table-format=1.3] S[table-format=1.3] S[table-format=1.3] S[table-format=1.3]}
\toprule
Method & \multicolumn{1}{c}{Rain} & \multicolumn{1}{c}{Glare $2\times$} & \multicolumn{1}{c}{Unseen camera} & \multicolumn{1}{c}{ECE (shift) $\downarrow$} \\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular}
\end{table}
"""
    open(os.path.join(OUT, "tab_robustness.tex"), "w").write(tex)


if __name__ == "__main__":
    table_enhancement(); table_detection(); table_illum(); table_class(); table_ablation(); table_robustness()
    print("tables written")
