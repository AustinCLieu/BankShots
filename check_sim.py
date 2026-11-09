"""Sanity checks for the simulator: hand-verifiable cases + a picture of traced paths."""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")                     # draw to a file, no pop-up window
import matplotlib.pyplot as plt
from sim import BOUNDARY, grid_arena, random_angle_arena, sample_free_point, trace

# 1) Empty box, enemy straight ahead: direct hit with 0 bounces.
o, en = np.array([0.2, 0.5]), np.array([0.8, 0.5])
h, hb, _, _ = trace(BOUNDARY, o, np.array([0.0]), en, max_bounces=0)
assert h[0] and hb[0] == 0

# 2) Fire away from the enemy: needs exactly 1 bounce off the left wall.
h, hb, pts, _ = trace(BOUNDARY, o, np.array([np.pi]), en, max_bounces=0)
assert not h[0]
h, hb, pts, _ = trace(BOUNDARY, o, np.array([np.pi]), en, max_bounces=1)
assert h[0] and hb[0] == 1 and np.allclose(pts[0, 1], [0.0, 0.5])

# 3) Angle in = angle out: 45 degrees into the bottom wall comes out at 45 degrees.
o2, en2 = np.array([0.1, 0.3]), np.array([0.7, 0.3])   # path: (0.1,.3) -> (0.4,0) -> (0.7,.3)
h, hb, pts, _ = trace(BOUNDARY, o2, np.array([-np.pi / 4]), en2, max_bounces=1)
assert h[0] and hb[0] == 1 and np.allclose(pts[0, 1], [0.4, 0.0], atol=1e-6)

# 4) A wall between shooter and enemy blocks the direct shot.
wall = np.concatenate([BOUNDARY, [[0.5, 0.3, 0.5, 0.7]]])
h, _, _, _ = trace(wall, o, np.array([0.0]), en, max_bounces=0)
assert not h[0]
print("all simulator checks passed")

# Picture: a few traced paths in a grid maze and a random-angle arena.
os.makedirs("figs", exist_ok=True)
rng = np.random.default_rng(3)
fig, axes = plt.subplots(1, 2, figsize=(8, 4))
for ax, walls, title in [(axes[0], grid_arena(rng), "Grid maze (training arenas)"),
                         (axes[1], random_angle_arena(rng, 8), "Random-angle walls (held out)")]:
    s = sample_free_point(rng, walls); e = sample_free_point(rng, walls, avoid=s)
    angs = np.linspace(0, 2 * np.pi, 720, endpoint=False)       # fire every half degree
    hit, hb, pts, npts = trace(walls, s, angs, e, max_bounces=3)
    for w in walls:
        ax.plot([w[0], w[2]], [w[1], w[3]], "k-", lw=2)          # draw walls
    for i in np.where(hit)[0][::max(1, hit.sum() // 4)][:4]:    # draw up to 4 hitting shots
        ax.plot(pts[i, :npts[i], 0], pts[i, :npts[i], 1], "-", lw=1.2, alpha=.9,
                label=f"{hb[i]} bounce{'s' if hb[i] != 1 else ''}")
    ax.plot(*s, "o", color="tab:blue", ms=8)                    # shooter
    ax.add_patch(plt.Circle(e, 0.04, color="tab:red"))          # enemy
    ax.set_title(title, fontsize=10); ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
    ax.legend(fontsize=7, loc="lower right")
plt.tight_layout(); plt.savefig("figs/sample_paths.png", dpi=150)
print("saved figs/sample_paths.png")