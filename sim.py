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

def _cross(a, b):
    """2D cross product (a scalar): a.x*b.y - a.y*b.x. Works on whole arrays at once."""
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def trace(walls, origin, angles, enemy, max_bounces, radius=ENEMY_RADIUS):
    """Trace bullets fired from `origin` at each angle in `angles` (N,).

    Returns
      hit        (N,) bool   -- whether the bullet hits the enemy before dying
      hit_bounce (N,) int    -- number of bounces before the hit (-1 if miss)
      points     (N, max_bounces+2, 2) -- path vertices: origin, bounce points, end point
      n_points   (N,) int    -- number of valid vertices in `points`
    """
    N = len(angles)
    p = np.repeat(origin[None, :].astype(np.float64), N, axis=0)   # current position of each bullet
    d = np.stack([np.cos(angles), np.sin(angles)], axis=1)          # current direction (unit vector)
    a, e = walls[:, :2], walls[:, 2:] - walls[:, :2]                # wall start point, wall vector
    normals = np.stack([-e[:, 1], e[:, 0]], 1)                      # perpendicular to each wall
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)

    hit = np.zeros(N, bool)
    hit_bounce = -np.ones(N, int)
    alive = np.ones(N, bool)
    points = np.zeros((N, max_bounces + 2, 2))
    points[:, 0] = p
    n_points = np.ones(N, int)

    for k in range(max_bounces + 1):
        # 1) nearest wall along each bullet's current direction
        ap = a[None, :, :] - p[:, None, :]                          # (N,W,2)
        denom = _cross(d[:, None, :], e[None, :, :])                # (N,W)
        safe = np.where(np.abs(denom) < 1e-12, np.nan, denom)       # parallel -> no hit
        t = _cross(ap, e[None, :, :]) / safe                        # distance along bullet
        s = _cross(ap, d[:, None, :]) / safe                        # position along wall (0..1)
        valid = (t > 1e-7) & (s >= -1e-9) & (s <= 1 + 1e-9)
        t = np.where(valid, t, np.inf)
        widx = np.argmin(t, axis=1)                                 # which wall is hit first
        tw = t[np.arange(N), widx]                                  # how far away it is

        # 2) does this straight segment pass through the enemy circle before reaching that wall?
        oc = p - enemy[None, :]
        bq = (oc * d).sum(1)
        cq = (oc * oc).sum(1) - radius ** 2
        disc = bq ** 2 - cq
        tc = -bq - np.sqrt(np.maximum(disc, 0))
        tc = np.where(cq < 0, 0.0, tc)                              # started inside circle
        enemy_hit = alive & (disc >= 0) & (tc >= 0) & (tc < tw)

        hit[enemy_hit] = True
        hit_bounce[enemy_hit] = k
        end = p + np.where(enemy_hit[:, None], tc[:, None], tw[:, None]) * d
        idx = np.where(alive)[0]
        points[idx, n_points[idx]] = end[idx]
        n_points[idx] += 1
        alive &= ~enemy_hit
        if k == max_bounces:
            break

        # 3) reflect surviving bullets off the wall: d' = d - 2 (d.n) n
        n = normals[widx]
        d_new = d - 2 * (d * n).sum(1, keepdims=True) * n
        p = np.where(alive[:, None], p + tw[:, None] * d + 1e-7 * d_new, p)
        d = np.where(alive[:, None], d_new, d)
    return hit, hit_bounce, points, n_points