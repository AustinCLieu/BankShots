"""Bouncing-bullet simulator for the Bank Shots project."""
import numpy as np

ENEMY_RADIUS = 0.04   # enemy tank radius (arena units)
MIN_CLEARANCE = 0.06  # tanks are placed at least this far from any wall
EPS = 1e-9

# The 4 outer walls of the unit square. Each wall is [x1, y1, x2, y2].
BOUNDARY = np.array([[0, 0, 1, 0], [1, 0, 1, 1], [1, 1, 0, 1], [0, 1, 0, 0]], dtype=np.float64)


def grid_arena(rng, n=4, p=0.35):
    """Maze-like arena: an n x n grid of cells; each internal cell edge is a wall with prob p.
    All walls are axis-aligned (horizontal or vertical)."""
    walls = [BOUNDARY]
    segs = []
    for i in range(1, n):          # internal horizontal lines y = i/n
        for j in range(n):
            if rng.random() < p:
                segs.append([j / n, i / n, (j + 1) / n, i / n])
    for i in range(1, n):          # internal vertical lines x = i/n
        for j in range(n):
            if rng.random() < p:
                segs.append([i / n, j / n, i / n, (j + 1) / n])
    if segs:
        walls.append(np.array(segs, dtype=np.float64))
    return np.concatenate(walls, axis=0)


def random_angle_arena(rng, n_walls, length=0.25, min_axis_gap_deg=10.0):
    """Arena whose internal walls have random positions and random orientations, excluding
    angles within min_axis_gap_deg of horizontal/vertical, so no internal wall is grid-like."""
    segs = []
    while len(segs) < n_walls:
        theta = rng.uniform(0, np.pi)
        deg = np.degrees(theta) % 90.0
        if deg < min_axis_gap_deg or deg > 90.0 - min_axis_gap_deg:
            continue
        c = rng.uniform(0.15, 0.85, size=2)
        h = 0.5 * length * np.array([np.cos(theta), np.sin(theta)])
        a, b = np.clip(c - h, 0.01, 0.99), np.clip(c + h, 0.01, 0.99)
        segs.append([a[0], a[1], b[0], b[1]])
    return np.concatenate([BOUNDARY, np.array(segs, dtype=np.float64)], axis=0)


def point_segment_dist(p, walls):
    """Distance from point p (2,) to each wall segment (W,4)."""
    a, b = walls[:, :2], walls[:, 2:]
    ab = b - a
    t = np.clip(((p - a) * ab).sum(1) / np.maximum((ab * ab).sum(1), EPS), 0, 1)
    proj = a + t[:, None] * ab
    return np.linalg.norm(p - proj, axis=1)


def sample_free_point(rng, walls, avoid=None, min_sep=0.2, tries=1000):
    """Random point that is not too close to any wall (and, optionally, far from `avoid`)."""
    for _ in range(tries):
        p = rng.uniform(0.05, 0.95, size=2)
        if point_segment_dist(p, walls).min() < MIN_CLEARANCE:
            continue
        if avoid is not None and np.linalg.norm(p - avoid) < min_sep:
            continue
        return p
    return None