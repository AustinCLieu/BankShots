"""Figure 5 -- training curves: validation balanced accuracy (left) and training loss (right) per
epoch for the baseline transformer (each seed), C1 (40 epochs), C1b (40 epochs, lr 3e-4), and
C2 (bigger, lr 3e-4). Read from the raw result JSONs (per-epoch history). Missing runs are skipped.

Usage: python fig_curves.py -> figs/fig_curves.{pdf,png}, figs/poster/fig_curves.{pdf,png}
"""
import glob, json, os
import matplotlib.pyplot as plt
from figstyle import COLORS, save, setup

RUNS = [  # (file glob, label, color, linestyle)
    ("transformer_seed*.json", "Baseline (15 ep, lr 1e-3)", COLORS["transformer"], "-"),
    ("transformer_long_seed*.json", "C1: 40 ep, lr 1e-3", "#0d3b75", "--"),
    ("transformer_long_lr3e4_seed*.json", "C1b: 40 ep, lr 3e-4", "#6a3d9a", "-."),
    ("transformer_big_lr3e4_seed*.json", "C2: dim 128, 6 layers, lr 3e-4", "#2e7d32", ":"),
]


def main():
    for size in ["report", "poster"]:
        w, fs, lw, ms = setup(size)
        fig, (a1, a2) = plt.subplots(1, 2, figsize=(w, w * 0.38))
        for pat, lab, col, ls in RUNS:
            files = sorted(glob.glob(os.path.join("results", pat)))
            for i, f in enumerate(files):
                h = json.load(open(f, encoding="utf-8"))["history"]
                ep = [r["epoch"] for r in h]
                kw = dict(color=col, ls=ls, alpha=1.0 if i == 0 else 0.45,
                          label=(lab + (f" ({len(files)} seeds)" if len(files) > 1 else "")) if i == 0 else None)
                a1.plot(ep, [r["val_balanced_acc"] for r in h], **kw)
                a2.plot(ep, [r["train_loss"] for r in h], **kw)
        a1.set_xlabel("Epoch"); a1.set_ylabel("Validation balanced accuracy")
        a2.set_xlabel("Epoch"); a2.set_ylabel("Training loss")
        h, l = a1.get_legend_handles_labels()
        fig.legend(h, l, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, -0.1))
        fig.tight_layout(rect=(0, 0.12, 1, 1))
        save(fig, "fig_curves", size)


if __name__ == "__main__":
    main()
