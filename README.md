# Perception-oriented low-light imaging (NightDrive-Sim + Pax)

Reference implementation and manuscript for *"Perception-oriented low-light image
enhancement with a physics-grounded benchmark and a learned detection-utility policy
for nighttime object detection"* (submitted to *Neurocomputing*).

> **Perception-oriented low-light image enhancement with a physics-grounded benchmark and a learned detection-utility policy for nighttime object detection**

Jiajie Li, School of Mathematics and Information Sciences, South China Agricultural University.

## Contents

```
manuscript/        Main manuscript (LaTeX source, compiled PDF, figures, tables, references)
supplementary/     Supplementary material (LaTeX source and compiled PDF)
cover_letter/      Cover letter (LaTeX source and compiled PDF)
author/            Author information, highlights, graphical abstract
data/
  results/         Enhancement metrics, detection summaries, calibration data, shift results
  metadata/        Dataset statistics
  samples/         Small set of illustrative frames
  nds/             Rendered benchmark (train / val / test / shift) -- see release assets
  models/          Trained detector, Zero-DCE baseline, operating-point policy -- see release assets
code/
  nds/             NightDrive-Sim renderer and sensor model
  methods/         Baselines (gamma, CLAHE, MSR, LIME, Zero-DCE) and PAX
  detection/       CenterNet-style detector, training loop, metrics
  experiments/     Evaluation, policy training, calibration, figures, tables
  scripts/         Dataset generation and utility scripts
```

## Getting the data and the trained weights

The rendered benchmark and the trained weights are **not** stored in the Git
history; they are published as release assets so that the repository stays
lightweight and the artefacts stay verifiable. Download them from the
[releases page](https://github.com/wwc97ucsd-droid/NightDrive-Sim/releases/tag/v1.0.0) of this repository:

| Asset | Content |
|---|---|
| `nds_dataset.zip` | The complete rendered benchmark: 2,295 training, 230 validation, 624 test and 77 unseen-camera frames, with JSON annotations and the paired noise-free references of the test split. |
| `trained_models.zip` | The trained well-lit detector (`detector_day_best.pt`), the Zero-DCE baseline (`zerodce.pt`) and the fitted operating-point policy (`policy.pkl`). |

Extract both archives at the root of the repository so that `data/nds/` and
`data/models/` exist before running any evaluation script.

Everything needed to regenerate the benchmark from scratch is included in
`code/`; see the reproduction commands below.

## Requirements

Python 3.14, PyTorch 2.11 (CUDA), OpenCV 5.0, scikit-image, scikit-learn, pandas,
matplotlib. Install with

```bash
pip install -r code/requirements.txt
```

## Reproducing the results

```bash
# 1. Render the benchmark (about 3 minutes on 8 cores)
python code/scripts/generate_data.py --workers 8

# 2. Train the well-lit detector (about 10 minutes on an RTX 3080 Laptop)
python code/detection/train.py --epochs 25 --min-illum 10 --tag detector_day

# 3. Fit the operating-point policy
python code/experiments/train_policy.py

# 4. Enhancement metrics
python code/experiments/run_enhancement.py

# 5. Detection evaluation for all methods
python code/experiments/run_detection.py

# 6. Illumination-conditioned calibration
python code/experiments/run_icc.py

# 7. Figures and tables
python code/experiments/make_fig1.py       # framework (main Fig. 2)
python code/experiments/make_fig2.py       # benchmark scenes (main Fig. 1)
python code/experiments/make_fig3.py       # sensor noise (main Fig. 3)
python code/experiments/make_fig4.py       # exposure stage (main Fig. 4)
python code/experiments/make_fig5.py       # qualitative enhancement (main Fig. 5)
python code/experiments/make_fig6.py       # enhancement metrics (main Fig. 6)
python code/experiments/make_results_figures.py   # detection, calibration, ablation (main Figs. 7-10)
python code/experiments/make_si_figs.py    # supplementary figures
python code/experiments/make_si_table.py   # supplementary tables
python code/experiments/make_tables.py     # main tables
```

The manuscript is compiled with `pdflatex` + `bibtex`:

```bash
cd manuscript
pdflatex manuscript && bibtex manuscript && pdflatex manuscript && pdflatex manuscript
```

## Result files

| File | Content |
|---|---|
| `data/results/detection_summary.csv` | authoritative detection results (overall, per illuminance, per weather, per glare) |
| `data/results/enhancement_summary.json` | full-reference enhancement metrics and isolated runtimes |
| `data/results/enhancement_metrics.csv` | per-scene enhancement metrics (39 scenes x 4 illuminances x 7 methods) |
| `data/results/icc.json` | fitted temperatures, reliability diagrams, and the AP/ECE effect of calibration |
| `data/results/shift_results.json` | unseen-camera (shift) results |

`data/results/detection_summary_main.csv` was an intermediate file produced before the operating-point
policy was finalised. It is superseded by `detection_summary.csv` and has been removed from this
package; its PAX-P row (mAP 0.573) does not correspond to the reported results.

## Benchmark

`data/nds` contains 2,295 training, 230 validation, 624 test, and 77 unseen-camera images
(3,226 rendered frames in total)
at 384 x 256, together with JSON annotations. Each test layout has a noise-free,
well-exposed reference under `data/nds/test/refs`. Illuminance levels are 0.3, 1, 3,
and 10 lx at night; the well-lit reference is 300 lx. Weather is clear or rain, and the
glare scale is 0.5, 1, or 2.

## Trained models

- `data/models/detector_day_best.pt`: detector used in all reported experiments.
- `data/models/zerodce.pt`: Zero-DCE baseline.
- `data/models/policy.pkl`: 25 gradient-boosted regressors and the action grid.

## Notes

- `data/results/detection_summary.csv` is the **authoritative** detection result file; every number
  reported in the main tables is computed from it by `code/experiments/make_tables.py`.
- `data/results/icc.json` contains the fitted temperatures and reliability data.
- `data/results/shift_results.json` contains the unseen-camera results.
- Figures are provided as PDF (vector) and PNG (600 dpi).
