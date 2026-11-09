"""Generate the shot-prediction dataset.

Each SCENE is an arena + shooter position + enemy position + bounce limit B. From each scene we
trace 256 evenly spaced firing angles and keep up to 4 hits and the same number of misses, so every
split is exactly balanced between hits and misses.

Splits (each with its own random seed, so no scene is shared between splits):
  train / val / test : grid mazes, bounce limit B in {0, 1, 2}
  more_bounces       : grid mazes, bounce limit B in {3, 4}       (never seen in training)
  new_angles         : random-angle walls, B in {0, 1, 2}         (wall angles never seen)
"""
import os
import sys
import numpy as np
from sim import grid_arena, random_angle_arena, sample_free_point, trace, ENEMY_RADIUS

RES, WMAX, PER_CLASS, N_ANGLES = 64, 32, 4, 256


def render(walls, shooter, enemy):
    """Draw the scene as a 64x64 image with 3 channels: walls, shooter, enemy (for the CNN)."""
    img = np.zeros((RES, RES, 3), np.uint8)
    for w in walls:                                   # channel 0: walls (sampled densely)
        n = int(np.ceil(np.hypot(w[2] - w[0], w[3] - w[1]) * RES * 3)) + 2
        xs = np.linspace(w[0], w[2], n); ys = np.linspace(w[1], w[3], n)
        ix = np.clip((xs * RES).astype(int), 0, RES - 1); iy = np.clip((ys * RES).astype(int), 0, RES - 1)
        img[iy, ix, 0] = 255
    yy, xx = (np.mgrid[0:RES, 0:RES] + 0.5) / RES
    img[..., 1] = 255 * (np.hypot(xx - shooter[0], yy - shooter[1]) < 1.5 / RES)  # shooter dot
    img[..., 2] = 255 * (np.hypot(xx - enemy[0], yy - enemy[1]) < ENEMY_RADIUS)   # enemy disk
    return img


def make_split(n_scenes, seed, arena, bounce_set):
    rng = np.random.default_rng(seed)
    S = {k: [] for k in ["img", "walls", "wmask", "shooter", "enemy", "B"]}   # one entry per scene
    E = {k: [] for k in ["scene", "angle", "hit", "hit_bounce"]}               # one entry per shot
    angles = np.linspace(0, 2 * np.pi, N_ANGLES, endpoint=False)
    while len(S["B"]) < n_scenes:
        walls = grid_arena(rng) if arena == "grid" else random_angle_arena(rng, int(rng.integers(4, 11)))
        s = sample_free_point(rng, walls); e = sample_free_point(rng, walls, avoid=s)
        if s is None or e is None:
            continue
        B = int(rng.choice(bounce_set))
        jitter = angles + rng.uniform(0, 2 * np.pi / N_ANGLES)
        hit, hb, _, _ = trace(walls, s, jitter, e, B)
        hits, misses = np.where(hit)[0], np.where(~hit)[0]
        k = min(PER_CLASS, len(hits), len(misses))
        if k == 0:
            continue
        pick = np.concatenate([rng.choice(hits, k, replace=False), rng.choice(misses, k, replace=False)])
        sid = len(S["B"])
        wpad = np.zeros((WMAX, 4)); wpad[:len(walls)] = walls
        m = np.zeros(WMAX, bool); m[:len(walls)] = True
        for key, val in [("img", render(walls, s, e)), ("walls", wpad), ("wmask", m),
                         ("shooter", s), ("enemy", e), ("B", B)]:
            S[key].append(val)
        E["scene"] += [sid] * len(pick); E["angle"] += list(jitter[pick])
        E["hit"] += list(hit[pick].astype(np.int8)); E["hit_bounce"] += list(hb[pick])
    out = {k: np.array(v) for k, v in {**S, **E}.items()}
    out["walls"] = out["walls"].astype(np.float32)
    return out


SPLITS = {  # name: (scenes, seed, arena, bounce limits)
    "train": (10000, 1, "grid", [0, 1, 2]),
    "val": (1000, 2, "grid", [0, 1, 2]),
    "test": (1500, 3, "grid", [0, 1, 2]),
    "more_bounces": (1500, 4, "grid", [3, 4]),
    "new_angles": (1500, 5, "random", [0, 1, 2]),
}

if __name__ == "__main__":
    os.makedirs("data", exist_ok=True)
    for name, (n, seed, arena, bs) in SPLITS.items():
        d = make_split(n, seed, arena, bs)
        np.savez_compressed(f"data/{name}.npz", **d)
        print(f"{name:13s} scenes={len(d['B']):6d} examples={len(d['hit']):6d} "
              f"hit_rate={d['hit'].mean():.2f} B={sorted(set(d['B'].tolist()))}")
        sys.stdout.flush()