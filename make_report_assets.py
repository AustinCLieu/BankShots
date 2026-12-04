"""Build the milestone figure and results table directly from results/*.json."""
import json, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

os.makedirs("figs", exist_ok=True)
R = {m: json.load(open(f"results/milestone/{m}_seed0.json")) for m in ["cnn", "transformer"]}
REF = json.load(open("results/reference_line_of_sight.json"))
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e6e5e0"
SERIES = [("transformer", "Transformer (wall coordinates)", "#2a78d6", "o"),
          ("cnn", "CNN baseline (pixels)", "#eb6834", "s")]


def acc_by_B(res, split_pairs):
    """Collect (bounce limit, accuracy) points across one or more splits."""
    xs, ys = [], []
    for split, Bs in split_pairs:
        for b in Bs:
            v = res[split]["by_B"].get(str(b), res[split]["by_B"].get(b))
            xs.append(b); ys.append(v)
    return xs, ys


plt.rcParams.update({"font.size": 7, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED})
fig, axes = plt.subplots(1, 2, figsize=(5.5, 2.2), sharey=True)
panels = [("Grid mazes (training arena type)", [("test", [0, 1, 2]), ("more_bounces", [3, 4])]),
          ("Random-angle walls (held-out arenas)", [("new_angles", [0, 1, 2])])]
for ax, (title, pairs) in zip(axes, panels):
    if len(pairs) > 1:   # left panel: shade the bounce limits seen in training
        ax.axvspan(-0.4, 2.4, color="#f0efec", zorder=0)
        ax.text(1.0, 0.415, "bounce limits seen in training", ha="center", color=MUTED, fontsize=6.2)
        ax.text(3.5, 0.415, "held out", ha="center", color=MUTED, fontsize=6.2)
    xs, ys = acc_by_B(REF, pairs)
    ax.plot(xs, ys, "--", color=MUTED, lw=1.5, zorder=2)
    ax.text(xs[-1] + 0.12, ys[-1], "ignore bounces\n(line of sight)", color=MUTED, fontsize=6.2, va="center")
    for key, label, col, mk in SERIES:
        xs, ys = acc_by_B(R[key], pairs)
        ax.plot(xs, ys, "-", color=col, lw=2, marker=mk, ms=5, zorder=3,
                markeredgecolor="#fcfcfb", markeredgewidth=1.2, label=label)
    ax.axhline(0.5, color=MUTED, lw=0.8, ls=":", zorder=1)          # chance
    ax.set_title(title, fontsize=7.5, color=INK)
    ax.set_xlabel("bullet bounce limit $B$")
    ax.set_xlim(-0.4, 5.6 if len(pairs) > 1 else 3.3)
    ax.set_xticks(range(5) if len(pairs) > 1 else range(3))
    ax.set_ylim(0.4, 1.02); ax.grid(axis="y", color=GRID, lw=0.6); ax.set_axisbelow(True)
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
axes[0].set_ylabel("balanced accuracy (hit vs. miss)")
fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=2, frameon=False,
           fontsize=7, bbox_to_anchor=(0.5, 1.0))
plt.tight_layout(rect=[0, 0, 1, 0.9])
plt.savefig("figs/acc_vs_bounces.pdf"); plt.savefig("figs/acc_vs_bounces.png", dpi=170)

# LaTeX results table
def f(x): return f"{x:.3f}"
rows = [("Ignore bounces (line of sight)", REF)] + [(lab, R[k]) for k, lab, _, _ in SERIES[::-1]]
lines = [r"\begin{tabular}{lccc}", r"\toprule",
         r"Model & Test (grid, $B{\le}2$) & More bounces ($B{=}3,4$) & New wall angles \\", r"\midrule"]
for lab, r in rows:
    lines.append(f"{lab} & {f(r['test']['balanced_acc'])} & {f(r['more_bounces']['balanced_acc'])} & "
                 f"{f(r['new_angles']['balanced_acc'])} \\\\")
lines += [r"\bottomrule", r"\end{tabular}"]
open("figs/results_table.tex", "w").write("\n".join(lines) + "\n")
print("\n".join(lines))