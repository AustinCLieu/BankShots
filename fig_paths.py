"""Single-panel figure of traced paths in a grid maze for the milestone."""
import os
import numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from sim import grid_arena, sample_free_point, trace

os.makedirs("figs", exist_ok=True)
rng = np.random.default_rng(0)                     # seed 0 gives a maze with 0-, 1- and 2-bounce hits
w = grid_arena(rng); s = sample_free_point(rng, w); e = sample_free_point(rng, w, avoid=s)
angs = np.linspace(0, 2 * np.pi, 1440, endpoint=False)   # fire every quarter degree
hit, hb, pts, npts = trace(w, s, angs, e, max_bounces=2)
fig, ax = plt.subplots(figsize=(1.6, 1.6))
for x in w: ax.plot([x[0], x[2]], [x[1], x[3]], color="#0b0b0b", lw=2, solid_capstyle="round")
cols = {0: "#2a78d6", 1: "#eb6834", 2: "#1baf7a"}
for k in [0, 1, 2]:                                # draw one example hit for each bounce count
    idx = np.where(hb == k)[0]
    if len(idx):
        i = idx[len(idx) // 2]
        ax.plot(pts[i, :npts[i], 0], pts[i, :npts[i], 1], color=cols[k], lw=1.4,
                label=f"hit after {k} bounce{'s' if k != 1 else ''}")
ax.plot(*s, "o", color="#2a78d6", ms=6, markeredgecolor="white")   # shooter
ax.add_patch(plt.Circle(e, 0.04, color="#e34948"))                  # enemy
ax.legend(loc="lower left", bbox_to_anchor=(0.03, 0.03), fontsize=5.5, frameon=False, handlelength=1.4)
ax.set_aspect("equal"); ax.set_xlim(-0.02, 1.02); ax.set_ylim(-0.02, 1.02); ax.axis("off")
plt.tight_layout(pad=0.1); plt.savefig("figs/sample_paths_left.png", dpi=220)
print({k: int((hb == k).sum()) for k in [0, 1, 2]})