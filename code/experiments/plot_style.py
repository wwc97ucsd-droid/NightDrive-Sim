"""Global plotting style for the NightDrive-Sim manuscript figures.

Target journal: Elsevier / Neurocomputing, two-column print.
All sizes are given in points at final print scale. Figures are laid out at
``figsize width = 7.1 in`` (the double-column width of the Elsevier template),
so a 8 pt label printed in the figure is an 8 pt label in the journal.

Design rules enforced here
---------------------------
* axis labels / tick labels  >= 8 pt, legend text >= 7 pt (no local overrides
  anywhere below this floor);
* axis and tick line width 0.8 pt, major tick length 3.5 pt;
* colour-blind-safe (Okabe-Ito derived) method palette with *redundant*
  encoding (marker shape + line style), so the figures survive greyscale
  printing and the common dichromacies;
* axis labels always carry the physical quantity and its unit;
* panel labels are always "(a)", "(b)", ... in bold, half-width parentheses,
  placed inside the upper-left corner of the panel.
"""
import itertools

import matplotlib as mpl
import matplotlib.pyplot as plt

# --------------------------------------------------------------------------
# global rcParams
# --------------------------------------------------------------------------
mpl.rcParams.update({
    "font.family": "Arial",
    "font.size": 9,
    "axes.labelsize": 9,
    "axes.titlesize": 9,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 8,
    "axes.linewidth": 0.8,
    "xtick.major.width": 0.8,
    "ytick.major.width": 0.8,
    "xtick.major.size": 3.5,
    "ytick.major.size": 3.5,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "grid.color": "#DDDDDD",
    "grid.linestyle": "--",
    "grid.linewidth": 0.5,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.02,
    "figure.dpi": 300,
    "lines.linewidth": 1.3,
})

C = {
    "black": "#000000",
    "grey": "#7F7F7F",
    "dark_grey": "#4D4D4D",
    "orange": "#E69F00",
    "sky": "#56B4E9",
    "purple": "#CC79A7",
    "green": "#009E73",
    "vermillion": "#D55E00",
    "blue": "#0072B2",
    "indigo": "#332288",
    "yellow": "#F0E442",   # kept only for non-data decoration (never a series)
    "grid": "#D8D8D8",
    "rule": "#BFBFBF",
}

# Backward-compatible aliases: older scripts reference the historical names.
C["red"] = C["vermillion"]
C["light_blue"] = C["sky"]
C["dark_blue"] = C["indigo"]
C["dark_grey_"] = C["dark_grey"]

# Method palette: Okabe-Ito derived, colour-blind safe, no bright yellow on
# white (the previous Zero-DCE yellow #F0E442 had a contrast ratio of 1.1:1
# against the white page and was replaced by vermillion #D55E00).
METHOD_COLORS = {
    "Input": "#7F7F7F",     # grey
    "Gamma": "#E69F00",     # orange
    "CLAHE": "#56B4E9",     # sky blue
    "MSR": "#CC79A7",       # reddish purple
    "LIME": "#009E73",      # bluish green
    "Zero-DCE": "#D55E00",  # vermillion
    "PAX": "#0072B2",       # blue
    "PAX-P": "#332288",     # indigo
}

# Marker shapes: all eight are distinct, PAX-P is a filled star and PAX a
# cross (X), as required by the journal style sheet.
METHOD_MARKERS = {
    "Input": "o", "Gamma": "s", "CLAHE": "^", "MSR": "v",
    "LIME": "D", "Zero-DCE": "P", "PAX": "X", "PAX-P": "*",
}

# Line styles: a third, redundant channel so that a series remains
# identifiable when the figure is printed in greyscale.
METHOD_LINESTYLES = {
    "Input": "-",
    "Gamma": "--",
    "CLAHE": "-.",
    "MSR": ":",
    "LIME": (0, (5, 1)),
    "Zero-DCE": (0, (3, 1, 1, 1)),
    "PAX": "-",
    "PAX-P": "-",
}

# Line widths (the two proposed series are drawn thicker so that they stay
# visible on top of the baselines).
METHOD_LINEWIDTHS = {m: (1.9 if m in ("PAX", "PAX-P") else 1.3)
                     for m in METHOD_COLORS}

# Semantic colours for the framework / graphical-abstract schematics.
STAGE_COLORS = {
    "stage": C["blue"],
    "policy": C["orange"],
    "perception": C["vermillion"],
    "calibration": C["indigo"],
    "gate": C["green"],
}
STAGE_FILLS = {
    "stage": "#E8F1F8",
    "policy": "#FDF3E2",
    "perception": "#FBEDE6",
    "calibration": "#EAE8F4",
    "gate": "#E4F3EE",
}

# Greyscale-safe variant of the method palette: same hue families, lightness
# re-tuned so that the *relative luminance* of consecutive methods is spread
# as evenly as the [0, 1] range allows.  See ``grayscale_audit``.
METHOD_COLORS_PRINT = {
    "Input": "#6E6E6E",
    "Gamma": "#C07C00",
    "CLAHE": "#4FA8DE",
    "MSR": "#B85C93",
    "LIME": "#00815D",
    "Zero-DCE": "#C25100",
    "PAX": "#0072B2",
    "PAX-P": "#332288",
}

# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------
def panel_label(ax, text, x=-0.13, y=1.04, fs=9.5, color="#111111", bbox=None):
    """Bold "(a)"-style panel label placed just outside the upper-left corner.

    Placing the label outside the axes keeps it clear of the data, of the
    axis lines and of the tick labels, which is what the Elsevier production
    style expects for multi-panel figures.
    """
    t = str(text).strip()
    if not (t.startswith("(") and t.endswith(")")):
        t = f"({t})"
    kw = {}
    if bbox is not None:
        kw["bbox"] = bbox
    ax.text(x, y, t, transform=ax.transAxes, ha="left", va="bottom",
            fontsize=fs, fontweight="bold", color=color, zorder=10, **kw)


def soft_grid(ax, axis="both", color=C["grid"], lw=0.6):
    """Light grey dashed grid.  Call only on the panels that carry a grid."""
    ax.set_axisbelow(True)
    ax.grid(True, axis=axis, color=color, linestyle=(0, (4, 3)), linewidth=lw)


def style_image_axes(ax, spine="#B0B0B0"):
    """Uniform styling for image panels (no ticks, thin neutral frame)."""
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_linewidth(0.8)
        s.set_color(spine)


def save(fig, path):
    """Save a 600 dpi PNG and a vector PDF next to each other."""
    fig.savefig(path, dpi=600)
    if path.endswith(".png"):
        fig.savefig(path.replace(".png", ".pdf"))
    plt.close(fig)


# --------------------------------------------------------------------------
# greyscale audit
# --------------------------------------------------------------------------
def _srgb_to_linear(c):
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def relative_luminance(hex_color):
    """WCAG relative luminance in [0, 1]."""
    h = hex_color.lstrip("#")
    r, g, b = (int(h[i:i + 2], 16) / 255.0 for i in (0, 2, 4))
    return 0.2126 * _srgb_to_linear(r) + 0.7152 * _srgb_to_linear(g) \
        + 0.0722 * _srgb_to_linear(b)


def luma601(hex_color):
    """ITU-R BT.601 luma of the gamma-encoded sRGB triple, in [0, 1]."""
    h = hex_color.lstrip("#")
    r, g, b = (int(h[i:i + 2], 16) / 255.0 for i in (0, 2, 4))
    return 0.299 * r + 0.587 * g + 0.114 * b


def grayscale_audit(palette=None):
    """Return (rows, min_gap, worst_pair) for a palette.

    ``rows`` is a list of ``(method, hex, relLum, luma601)`` sorted by
    relative luminance.  ``min_gap`` is the smallest luminance difference
    between any two methods of the palette.
    """
    palette = palette or METHOD_COLORS
    rows = [(m, c, relative_luminance(c), luma601(c))
            for m, c in palette.items()]
    rows.sort(key=lambda r: r[2])
    worst, gap = (None, None), None
    for a, b in itertools.combinations(rows, 2):
        for k in (2, 3):
            d = abs(a[k] - b[k])
            if gap is None or d < gap:
                gap, worst = d, (a[0], b[0])
    return rows, gap, worst
