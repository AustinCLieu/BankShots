"""Figure 2 -- main result: balanced accuracy vs. bounce limit B, mean line with a +/-1 std band
over seeds (from results/summary.json).
  Left : grid mazes. B = 0-2 from `test`, B = 3-4 from `more_bounces`; the trained range is shaded.
  Right: random-angle arenas (`new_angles`), B = 0-2.
Reference = ignore-bounces (dashed grey), chance = 0.5 (dotted).

Usage: python fig_main.py [--groups cnn transformer]
       -> figs/fig_main.{pdf,png}, figs/poster/fig_main.{pdf,png}
"""
import json, sys
import numpy as np
import matplotlib.pyplot as plt
from figstyle import COLORS, LABELS, MARKERS, save, setup


def series(S, group, panel):
    m = S[group]["metrics"]
    pts = [("test", b) for b in (0, 1, 2)] + [("more_bounces", b) for b in (3, 4)] if panel == "grid" \
        else [("new_angles", b) for b in (0, 1, 2)]
    xs, mu, sd = [], [], []
    for split, b in pts:
        k = f"{split}.by_B.{b}"
        if k in m:
            xs.append(b); mu.append(m[k]["mean"]); sd.append(m[k]["std"] or 0.0)
    return np.array(xs), np.array(mu), np.array(sd), m.get(f"test.by_B.0", {}).get("n", 1)


def main():
    S = json.load(open("results/summary.json", encoding="utf-8"))
    groups = ["cnn", "transformer"]
    if "--groups" in sys.argv:
        groups = sys.argv[sys.argv.index("--groups") + 1:]
    for size in ["report", "poster"]:
        w, fs, lw, ms = setup(size)
        fig, axes = plt.subplots(1, 2, figsize=(w, w * 0.42), sharey=True,
                                 gridspec_kw={"width_ratios": [5, 3]})
        for ax, panel, title in [(axes[0], "grid", "Grid mazes (training walls)"),
                                 (axes[1], "angles", "Walls at new angles (held out)")]:
            if panel == "grid":
                ax.axvspan(-0.4, 2.5, color="#ecebe8", zorder=0, lw=0)
                ax.text(1.0, 0.43, "trained B", ha="center", color="#52514e")
                ax.text(3.5, 0.43, "more bounces", ha="center", color="#52514e")
            if "reference" in S:
                xs, mu, _, _ = series(S, "reference", panel)
                ax.plot(xs, mu, ls="--", color=COLORS["reference"], label=LABELS["reference"], zorder=2)
            ax.axhline(0.5, ls=":", color=COLORS["chance"], lw=lw * 0.8, label="Chance", zorder=1)
            for g in groups:
                if g not in S:
                    continue
                mdl = S[g]["model"]
                xs, mu, sd, n = series(S, g, panel)
                ax.fill_between(xs, mu - sd, mu + sd, color=COLORS[mdl], alpha=0.18, lw=0, zorder=3)
                ax.plot(xs, mu, marker=MARKERS[mdl], color=COLORS[mdl], zorder=4,
                        label=f"{LABELS[mdl]} (n={n})")
            ax.set_xticks(range(5) if panel == "grid" else range(3))
            ax.set_xlim(-0.4, 4.4 if panel == "grid" else 2.4)
            ax.set_xlabel("Bounce limit B")
            ax.set_title(title)
        axes[0].set_ylabel("Balanced accuracy")
        axes[0].set_ylim(0.4, 1.02)
        h, l = axes[0].get_legend_handles_labels()
        fig.legend(h, l, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.08))
        fig.tight_layout(rect=(0, 0.08, 1, 1))
        save(fig, "fig_main", size)


if __name__ == "__main__":
    main()
