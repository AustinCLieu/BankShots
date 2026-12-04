"""Figure 6 -- qualitative: fire every quarter degree (1440 shots) in one scene and color each shot by
outcome for both models: true positive (hit predicted and real), missed hit (real hit the model
missed), false alarm (model predicted a hit that does not happen). Correctly rejected misses are not
drawn. Hits are drawn along their true (ray-traced) path; false alarms as a short spoke from the shooter.

Rows: a SUCCESS scene (grid maze from `test`, B >= 1, where the worse of the two models does best) and a
FAILURE scene (`new_angles`, B >= 1, where the two models' mean accuracy is lowest). Scenes are chosen
automatically by these rules from the first --candidates scenes of each split, not by hand.

Needs saved seed-0 baseline weights: models/cnn_seed0.weights.h5, models/transformer_seed0.weights.h5
(run_all.py base saves them). --seed N uses seed N's weights instead.

Usage: python fig_qualitative.py [--seed 0] [--candidates 60]
       -> figs/fig_qualitative.{pdf,png}, figs/poster/fig_qualitative.{pdf,png}
"""
import argparse, json, os
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Circle
from make_data import render, WMAX
from sim import trace, ENEMY_RADIUS
from train import MISS_CLASS, balanced_acc, build_cnn, build_transformer, load, make_dataset, predict
from figstyle import save, setup

ANGLES = np.deg2rad(np.arange(0, 360, 0.25))
OUT = {"tp": ("#2e7d32", "True positive"), "fn": ("#c62828", "Missed hit"), "fp": ("#b8860b", "False alarm")}


def scene_data(d, sid):
    """All 1440 quarter-degree shots of scene `sid` of split `d`, labelled by the exact tracer."""
    walls = d["walls"][sid][d["wmask"][sid]].astype(np.float64)
    s, e, B = d["shooter"][sid], d["enemy"][sid], int(d["B"][sid])
    hit, hb, pts, npts = trace(walls, s, ANGLES, e, B)
    wpad = np.zeros((1, WMAX, 4), np.float32); wpad[0, :len(walls)] = walls
    m = np.zeros((1, WMAX), bool); m[0, :len(walls)] = True
    one = {"scene": np.zeros(len(ANGLES), np.int32), "angle": ANGLES.astype(np.float32),
           "B": np.array([B]), "img": render(walls, s, e)[None], "shooter": s[None], "enemy": e[None],
           "walls": wpad, "wmask": m, "hit": hit.astype(np.int8),
           "bclass": np.where(hb < 0, MISS_CLASS, hb).astype(np.int32)}
    return one, walls, s, e, B, hit, pts, npts


def scores(models, d, sid):
    one, *_, hit, _, _ = scene_data(d, sid)
    if hit.sum() < 12:                         # need enough real hits for a meaningful picture
        return None
    return {k: balanced_acc(hit, predict(m, make_dataset(one, k))[0]) for k, m in models.items()}


def draw(ax, model, kind, d, sid, lw):
    one, walls, s, e, B, hit, pts, npts = scene_data(d, sid)
    ph = predict(model, make_dataset(one, kind))[0].astype(bool)
    counts = {}
    for key, mask in [("tp", hit & ph), ("fn", hit & ~ph), ("fp", ~hit & ph)]:
        col = OUT[key][0]
        counts[key] = int(mask.sum())
        for i in np.where(mask)[0]:
            if key == "fp":
                p = np.array([s, s + 0.18 * np.array([np.cos(ANGLES[i]), np.sin(ANGLES[i])])])
            else:
                p = pts[i, :npts[i]]
            ax.plot(p[:, 0], p[:, 1], color=col, lw=lw * 0.35, alpha=0.5, zorder=2)
    for w in walls:
        ax.plot([w[0], w[2]], [w[1], w[3]], color="#2b2b2b", lw=lw * 1.3, zorder=3, solid_capstyle="round")
    ax.add_patch(Circle(e, ENEMY_RADIUS, color="#1a1a1a", fill=False, lw=lw, zorder=5))
    ax.plot(*s, "o", color="#1a1a1a", ms=4 if lw < 2 else 9, zorder=6)
    acc = balanced_acc(hit, ph)
    ax.set_xlim(-0.02, 1.02); ax.set_ylim(-0.02, 1.02); ax.set_aspect("equal")
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)
    return acc, counts, B


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--candidates", type=int, default=60)
    args = ap.parse_args()
    models = {"cnn": build_cnn(), "transformer": build_transformer()}
    for k, m in models.items():
        m.load_weights(f"models/{k}_seed{args.seed}.weights.h5")

    picks = {}
    for split, rule in [("test", "success"), ("new_angles", "failure")]:
        d = load(split)
        best = None
        for sid in range(min(args.candidates, len(d["B"]))):
            if d["B"][sid] < 1:
                continue
            sc = scores(models, d, sid)
            if sc is None:
                continue
            key = min(sc.values()) if rule == "success" else -np.mean(list(sc.values()))
            if best is None or key > best[0]:
                best = (key, sid, sc)
        picks[rule] = (split, d, best[1], best[2])
        print(rule, split, "scene", best[1], json.dumps({k: round(v, 3) for k, v in best[2].items()}))

    for size in ["report", "poster"]:
        w, fs, lw, ms = setup(size)
        fig, axes = plt.subplots(2, 2, figsize=(w * 0.8, w * 0.86))
        for r, rule in enumerate(["success", "failure"]):
            split, d, sid, _ = picks[rule]
            for c, kind in enumerate(["cnn", "transformer"]):
                acc, counts, B = draw(axes[r, c], models[kind], kind, d, sid, lw)
                name = {"cnn": "CNN", "transformer": "Transformer"}[kind]
                where = "grid maze" if split == "test" else "new wall angles"
                axes[r, c].set_title(f"{name}, {where}, B={B}\nbalanced acc. {acc:.2f}")
        handles = [Line2D([], [], color=OUT[k][0], lw=lw * 1.2, label=OUT[k][1]) for k in ["tp", "fn", "fp"]]
        fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.01))
        fig.tight_layout(rect=(0, 0.04, 1, 1))
        save(fig, "fig_qualitative", size)


if __name__ == "__main__":
    main()
