"""Figure 4 -- where the hits are missed: share of true hits each model catches, grouped by how many
bounces the hit actually took (mean +/- 1 std over seeds, from results/summary.json).
Left: test (grid, B<=2). Right: more_bounces (grid, B=3,4). Optional --groups adds variants
(e.g. --groups cnn transformer cnn_b4 transformer_b4); variants are drawn dashed.

Usage: python fig_hitrecall.py [--groups ...] -> figs/fig_hitrecall.{pdf,png}, figs/poster/...
"""
import json, sys
import numpy as np
import matplotlib.pyplot as plt
from figstyle import COLORS, LABELS, MARKERS, save, setup


def main():
    S = json.load(open("results/summary.json", encoding="utf-8"))
    groups = ["cnn", "transformer"]
    if "--groups" in sys.argv:
        groups = sys.argv[sys.argv.index("--groups") + 1:]
    for size in ["report", "poster"]:
        w, fs, lw, ms = setup(size)
        fig, axes = plt.subplots(1, 2, figsize=(w, w * 0.38), sharey=True)
        for ax, split, title in [(axes[0], "test", "Test (grid, B≤2)"),
                                 (axes[1], "more_bounces", "More bounces (B=3,4)")]:
            for g in groups:
                if g not in S:
                    continue
                m, mdl = S[g]["metrics"], S[g]["model"]
                ks = sorted(int(k.rsplit(".", 1)[1]) for k in m if k.startswith(f"{split}.hit_recall_by_hit_bounce."))
                mu = np.array([m[f"{split}.hit_recall_by_hit_bounce.{k}"]["mean"] for k in ks])
                sd = np.array([m[f"{split}.hit_recall_by_hit_bounce.{k}"]["std"] or 0 for k in ks])
                n = m[f"{split}.hit_recall_by_hit_bounce.{ks[0]}"]["n"]
                variant = g != mdl
                lab = LABELS[mdl] + (f" [{S[g]['tag']}]" if variant else "") + f" (n={n})"
                ax.fill_between(ks, mu - sd, mu + sd, color=COLORS[mdl], alpha=0.15, lw=0)
                ax.plot(ks, mu, marker=MARKERS[mdl], color=COLORS[mdl], ls="--" if variant else "-",
                        mfc="white" if variant else COLORS[mdl], label=lab)
            ax.set_xticks(range(5)); ax.set_xlim(-0.3, 4.3)
            ax.set_xlabel("Bounces the hit actually took")
            ax.set_title(title)
        axes[0].set_ylabel("Share of true hits caught")
        axes[0].set_ylim(0.3, 1.02)
        h, l = axes[0].get_legend_handles_labels()
        fig.legend(h, l, loc="lower center", ncol=min(len(h), 4), frameon=False, bbox_to_anchor=(0.5, -0.06))
        fig.tight_layout(rect=(0, 0.08, 1, 1))
        save(fig, "fig_hitrecall", size)


if __name__ == "__main__":
    main()
