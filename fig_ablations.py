"""Figure 3 -- ablations: balanced accuracy on test / more_bounces / new_angles for each variant,
one panel per model (from results/summary.json). Split into two figures so neither is crowded:
  fig_ablations_data  : what we trained on      -- baseline, A (B<=4), B (mixed walls)
  fig_ablations_model : what we gave the model  -- baseline, D, E, D+E, C1, C1b, C2
Error bars = +/-1 sample std when n > 1;
single-seed variants are drawn without error bars and marked "n=1" in the legend.
Variants missing from the summary (not run yet) are skipped.

Usage: python fig_ablations.py -> figs/fig_ablations_{data,model}.{pdf,png} (+ figs/poster/)
"""
import json
import numpy as np
import matplotlib.pyplot as plt
from figstyle import COLORS, save, setup

SPLITS = [("test", "Test\n(grid, B≤2)"), ("more_bounces", "More bounces\n(B=3,4)"),
          ("new_angles", "New wall\nangles")]
# (tag, legend label, hatch); order = baseline, what we trained on, what we gave the model
VARIANTS = [("", "Baseline", ""),
            ("b4", "A: train on B≤4", "//"),
            ("mixed", "B: mixed wall types", "\\\\"),
            ("auxpts", "D: + path supervision", "xx"),
            ("fourier", "E: + Fourier features", ".."),
            ("auxpts_fourier", "D+E", "oo"),
            ("long", "C1: 40 epochs", "--"),
            ("long_lr3e4", "C1b: 40 ep, lr 3e-4", "++"),
            ("big_lr3e4", "C2: bigger, lr 3e-4", "||")]
FIGS = {"fig_ablations_data": ["", "b4", "mixed"],
        "fig_ablations_model": ["", "auxpts", "fourier", "auxpts_fourier", "long", "long_lr3e4", "big_lr3e4"]}
SHADES = [1.0, 0.75, 0.58, 0.46, 0.38, 0.32, 0.27]   # lighter for later variants within a figure


def shade(hex_color, f):
    """Blend the model color toward white: f=1 keeps the color, smaller f is lighter."""
    c = np.array([int(hex_color[i:i + 2], 16) for i in (1, 3, 5)]) / 255
    return tuple(1 - (1 - c) * f)


def main():
    S = json.load(open("results/summary.json", encoding="utf-8"))
    for fname, tags in FIGS.items():
        for size in ["report", "poster"]:
            draw(S, fname, tags, size)


def draw(S, fname, tags, size):
    w, fs, lw, ms = setup(size)
    models = [m for m in ["cnn", "transformer"] if m in S]
    fig, axes = plt.subplots(len(models), 1, figsize=(w, w * 0.36 * len(models)), sharey=True, squeeze=False)
    for ax, mdl in zip(axes[:, 0], models):
        vs = [(t, lab, h) for (t, lab, h) in VARIANTS
              if t in tags and (mdl + (f"_{t}" if t else "")) in S]
        width = 0.8 / len(vs)
        for j, (tag, lab, hatch) in enumerate(vs):
            g = S[mdl + (f"_{tag}" if tag else "")]["metrics"]
            mu = [g[f"{s}.balanced_acc"]["mean"] for s, _ in SPLITS]
            sd = [g[f"{s}.balanced_acc"]["std"] for s, _ in SPLITS]
            n = g[f"test.balanced_acc"]["n"]
            x = np.arange(len(SPLITS)) - 0.4 + width * (j + 0.5)
            ax.bar(x, mu, width * 0.92, color=shade(COLORS[mdl], SHADES[j]), hatch=hatch,
                   edgecolor=COLORS[mdl], lw=0.6 if size == "report" else 1.2,
                   yerr=[s if s is not None else 0 for s in sd] if n > 1 else None,
                   error_kw={"lw": lw * 0.7, "capsize": 1.5 if size == "report" else 4},
                   label=f"{lab} (n={n})")
        if "reference" in S:
            for k, (s, _) in enumerate(SPLITS):
                ref = S["reference"]["metrics"][f"{s}.balanced_acc"]["mean"]
                ax.hlines(ref, k - 0.42, k + 0.42, color=COLORS["reference"], ls="--", lw=lw * 0.8,
                          label="Ignore bounces" if k == 0 else None, zorder=5)
        ax.axhline(0.5, ls=":", color=COLORS["chance"], lw=lw * 0.8)
        ax.set_xticks(range(len(SPLITS))); ax.set_xticklabels([lab for _, lab in SPLITS])
        ax.set_ylim(0.5, 1.0); ax.set_ylabel("Balanced accuracy")
        ax.set_title({"cnn": "CNN (pixels)", "transformer": "Transformer (walls)"}[mdl])
        ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), frameon=False)
    fig.tight_layout()
    save(fig, fname, size)


if __name__ == "__main__":
    main()
