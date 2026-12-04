"""Shared plotting style for every report and poster figure (milestone look).

Transformer = blue circles, CNN = orange squares, ignore-bounces reference = dashed grey,
chance = dotted. Colors are never the only cue: each model also has its own marker.
Each figure is saved twice: report size into figs/, poster size into figs/poster/, as PDF and 300-dpi PNG.
"""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

COLORS = {"transformer": "#2a78d6", "cnn": "#eb6834", "reference": "#52514e", "chance": "#9a9893"}
MARKERS = {"transformer": "o", "cnn": "s"}
LABELS = {"transformer": "Transformer (walls)", "cnn": "CNN (pixels)", "reference": "Ignore bounces"}
BOUNCE_COLORS = ["#2e7d32", "#6a3d9a", "#b8860b", "#c2185b", "#00838f"]   # path with 0,1,2,... bounces
BOUNCE_STYLES = ["-", "--", "-.", ":", (0, (5, 1, 1, 1))]

SIZES = {   # name: (width in inches, font size, line width, marker size, output dir)
    "report": (5.5, 7, 1.2, 4, "figs"),
    "poster": (12.0, 16, 2.6, 9, os.path.join("figs", "poster")),
}


def setup(size):
    w, fs, lw, ms, _ = SIZES[size]
    plt.rcParams.update({
        "font.size": fs, "axes.titlesize": fs, "axes.labelsize": fs, "xtick.labelsize": fs * 0.9,
        "ytick.labelsize": fs * 0.9, "legend.fontsize": fs * 0.9, "lines.linewidth": lw,
        "lines.markersize": ms, "axes.spines.top": False, "axes.spines.right": False,
        "axes.linewidth": 0.8 if size == "report" else 1.5, "pdf.fonttype": 42, "savefig.bbox": "tight",
    })
    return w, fs, lw, ms


def save(fig, name, size):
    out = SIZES[size][4]
    os.makedirs(out, exist_ok=True)
    for ext in ["pdf", "png"]:
        fig.savefig(os.path.join(out, f"{name}.{ext}"), dpi=300)
    plt.close(fig)
    print("saved", os.path.join(out, name) + ".{pdf,png}")
