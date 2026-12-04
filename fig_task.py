"""Figure 1 -- task and data: a training-style grid maze next to a held-out random-angle arena,
each with traced shots that hit the enemy after 0, 1, and 2 bounces (exact ray tracer).

Usage: python fig_task.py   ->  figs/fig_task.{pdf,png}, figs/poster/fig_task.{pdf,png}
"""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
from sim import BOUNDARY, point_segment_dist, grid_arena, random_angle_arena, sample_free_point, trace, ENEMY_RADIUS
from figstyle import BOUNCE_COLORS, BOUNCE_STYLES, save, setup

N_ANGLES = 4096
CLEARANCE = 0.05   # shown paths stay this far from every wall endpoint, so no shot looks like it grazes a wall


def clear_of_endpoints(path, walls):
    ends = np.concatenate([walls[:, :2], walls[:, 2:]])
    for a, b in zip(path[:-1], path[1:]):
        ab = b - a
        t = np.clip(((ends - a) @ ab) / max(ab @ ab, 1e-12), 0, 1)
        if np.linalg.norm(ends - (a + t[:, None] * ab), axis=1).min() < CLEARANCE:
            return False
    return True


def find_scene(kind, seed):
    """First scene (from `seed`) that has hits after exactly 0, 1 and 2 bounces at B = 2."""
    rng = np.random.default_rng(seed)
    angles = np.linspace(0, 2 * np.pi, N_ANGLES, endpoint=False)
    while True:
        walls = grid_arena(rng) if kind == "grid" else random_angle_arena(rng, int(rng.integers(6, 9)))
        s = sample_free_point(rng, walls); e = sample_free_point(rng, walls, avoid=s, min_sep=0.35)
        if s is None or e is None:
            continue
        hit, hb, pts, npts = trace(walls, s, angles, e, 2)
        picks = []
        for k in range(3):
            idx = np.where(hit & (hb == k))[0]
            if len(idx) == 0:
                break
            # centre of each contiguous run of hitting angles (never a grazing shot at a run's edge);
            # among those, the longest path, so the three paths stand apart
            runs = np.split(idx, np.where(np.diff(idx) > 1)[0] + 1)
            cands = [r[len(r) // 2] for r in runs if len(r) >= 3]
            cands = [i for i in cands if clear_of_endpoints(pts[i, :npts[i]], walls)]
            if not cands:
                break
            lens = [np.linalg.norm(np.diff(pts[i, :npts[i]], axis=0), axis=1).sum() for i in cands]
            picks.append(cands[int(np.argmax(lens))])
        # held-out panel: at least one shown bounce must be off an angled (internal) wall
        if len(picks) == 3 and kind == "random":
            inner = walls[len(BOUNDARY):]
            contacts = [pts[i, j] for i in picks[1:] for j in range(1, npts[i] - 1)]
            if not any(point_segment_dist(c, inner).min() < 1e-6 for c in contacts):
                continue
        if len(picks) == 3:
            return walls, s, e, [(pts[i, :npts[i]], k) for k, i in enumerate(picks)]


def draw(ax, walls, s, e, paths, title, ms):
    for w in walls:
        ax.plot([w[0], w[2]], [w[1], w[3]], color="#2b2b2b", lw=plt.rcParams["lines.linewidth"] * 1.4,
                solid_capstyle="round")
    for p, k in paths:
        ax.plot(p[:, 0], p[:, 1], color=BOUNCE_COLORS[k], ls=BOUNCE_STYLES[k],
                label=f"hit after {k} bounce{'s' if k != 1 else ''}")
        if len(p) > 2:
            ax.plot(p[1:-1, 0], p[1:-1, 1], "x", color=BOUNCE_COLORS[k], ms=ms * 0.9)
    ax.add_patch(Circle(e, ENEMY_RADIUS, color="#c62828", zorder=5))
    ax.plot(*s, "o", color="#1a1a1a", ms=ms * 1.2, zorder=6)
    ax.annotate("shooter", s, xytext=(4, 4), textcoords="offset points")
    ax.annotate("enemy", e, xytext=(5, -9), textcoords="offset points")
    ax.set_xlim(-0.02, 1.02); ax.set_ylim(-0.02, 1.02); ax.set_aspect("equal")
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_title(title)


def main():
    grid = find_scene("grid", 7)
    rand = find_scene("random", 7)
    for size in ["report", "poster"]:
        w, fs, lw, ms = setup(size)
        fig, axes = plt.subplots(1, 2, figsize=(w, w * 0.56))
        draw(axes[0], *grid, "Training: axis-aligned grid maze", ms)
        draw(axes[1], *rand, "Held-out: walls at new angles", ms)
        h, l = axes[0].get_legend_handles_labels()
        fig.legend(h, l, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.04))
        fig.tight_layout(rect=(0, 0.06, 1, 1))
        save(fig, "fig_task", size)


if __name__ == "__main__":
    main()
