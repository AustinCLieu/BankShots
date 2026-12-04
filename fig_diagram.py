"""Figure 7 -- model schematic: the two input representations (pixels vs. wall coordinates) and the
shared output heads. Parameter counts are read from the baseline result JSONs when present.

Usage: python fig_diagram.py -> figs/fig_diagram.{pdf,png}, figs/poster/fig_diagram.{pdf,png}
"""
import json, os
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from figstyle import COLORS, save, setup


def params(model):
    f = os.path.join("results", f"{model}_seed0.json")
    if not os.path.exists(f):
        f = os.path.join("results", "milestone", f"{model}_seed0.json")
    return json.load(open(f, encoding="utf-8"))["params"] if os.path.exists(f) else None


def box(ax, x, y, w, h, text, color, fs, dashed=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.008,rounding_size=0.015",
                                fc=color + "22", ec=color, lw=1.0 if fs < 10 else 2.0,
                                ls="--" if dashed else "-"))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs)


def arrow(ax, x0, y0, x1, y1, lw):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=6 + 2 * lw,
                                 color="#52514e", lw=lw * 0.7))


def main():
    pc, pt = params("cnn"), params("transformer")
    for size in ["report", "poster"]:
        w, fs, lw, ms = setup(size)
        fig, ax = plt.subplots(figsize=(w, w * 0.5))
        ax.set_xlim(-0.01, 1.01); ax.set_ylim(0, 1); ax.axis("off")
        c, t, g = COLORS["cnn"], COLORS["transformer"], "#52514e"
        f = fs * 0.72
        # CNN row
        box(ax, 0.00, 0.62, 0.19, 0.30, "64×64 image,\n4 channels:\nwalls, shooter,\nenemy, firing ray", c, f)
        box(ax, 0.24, 0.62, 0.19, 0.30, "4 × [3×3 conv,\nbatch norm, ReLU,\nmax pool]\n32/64/64/128", c, f)
        box(ax, 0.48, 0.62, 0.19, 0.30, "flatten (keeps\nposition); dense 256;\nconcat cos θ, sin θ,\nB/4; dense 256-128", c, f)
        ax.text(0.35, 0.96, f"CNN (pixels)" + (f", {pc:,} params" if pc else ""), ha="center", color=c,
                fontsize=fs, fontweight="bold")
        # Transformer row
        box(ax, 0.00, 0.08, 0.19, 0.30, "wall tokens\n(x1, y1, x2, y2), ≤ 32;\nquery token: shooter,\nenemy, cos θ, sin θ, B/4", t, f)
        box(ax, 0.24, 0.08, 0.19, 0.30, "embed to 64;\n4 encoder layers,\n4 heads; no position\nencoding; pad mask", t, f)
        box(ax, 0.48, 0.08, 0.19, 0.30, "query token\noutput;\ndense 128", t, f)
        ax.text(0.35, 0.42, f"Transformer (wall coordinates)" + (f", {pt:,} params" if pt else ""), ha="center",
                color=t, fontsize=fs, fontweight="bold")
        for y in (0.77, 0.23):
            arrow(ax, 0.19, y, 0.24, y, lw); arrow(ax, 0.43, y, 0.48, y, lw)
        # shared heads
        box(ax, 0.80, 0.66, 0.20, 0.16, "hit logit\n(BCE)", g, f)
        box(ax, 0.80, 0.42, 0.20, 0.16, "bounce class:\n0–4 or miss\n(CE, weight 0.5)", g, f)
        box(ax, 0.80, 0.18, 0.20, 0.16, "path vertices 5×2\n(Ablation D only)", g, f, dashed=True)
        ax.text(0.90, 0.88, "shared output heads", ha="center", fontsize=fs, fontweight="bold", color=g)
        hx, hy = 0.725, 0.5                                   # shared feature vector h
        ax.plot(hx, hy, "o", color=g, ms=ms * 1.2)
        ax.text(hx, hy + 0.05, "h", ha="center", fontsize=fs, color=g, style="italic")
        ax.text(hx, hy - 0.08, "(per model)", ha="center", fontsize=f * 0.9, color=g)
        for y0 in (0.77, 0.23):
            arrow(ax, 0.67, y0, hx - 0.005, hy + (0.01 if y0 > hy else -0.01), lw * 0.7)
        for y1 in (0.74, 0.50, 0.26):
            arrow(ax, hx + 0.005, hy, 0.80, y1, lw * 0.7)
        save(fig, "fig_diagram", size)


if __name__ == "__main__":
    main()
