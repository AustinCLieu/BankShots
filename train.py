"""Train and evaluate shot-outcome models (TensorFlow / Keras).

Models
  cnn          -- BASELINE. Sees the arena as a 64x64 image (walls, shooter, enemy, plus a 4th
                  channel drawing the first 0.25 units of the firing direction) and the bounce limit B.
  transformer  -- Sees the arena as geometry: one token per wall (its endpoints), and one query
                  token (shooter, enemy, firing direction, B). Self-attention over the tokens.

Both predict, in one shot, (a) hit vs. miss and (b) the bounce count of the hit (classes 0-4,
or 5 = miss). Loss = BCE(hit) + 0.5 * CE(bounce class). Adam, lr 1e-3, batch 256.
Model selection: the epoch with the best validation balanced accuracy.

Final-report options (all off by default; with no flags the models, parameter counts, and output
file are exactly the milestone ones):
  --train-split / --val-split   train on another split (Ablations A, B)
  --dim / --layers / --heads    transformer size (Ablation C)
  --aux-points [--aux-weight]   third head predicting the path vertices (Ablation D)
                                Loss += aux_weight * masked mean squared distance over valid vertices
  --fourier K                   transformer only: Fourier features of the inputs (Ablation E)
  --lr LR                       Adam learning rate (default 1e-3)
  --tag NAME                    output results/{model}_{tag}_seed{seed}.json
  --save-model                  write best weights to models/

Usage: python train.py --model cnn --seed 0
"""
import argparse, json, os, platform, socket, sys, time
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

RES, N_BOUNCE_CLASSES, MISS_CLASS = 64, 6, 5
SPLITS = ["train", "val", "test", "more_bounces", "new_angles"]
EVAL_SPLITS = ["test", "more_bounces", "new_angles"]    # always evaluated, never used for selection
PATH_LEN = 5                                            # path vertices after the origin (enough for B=4)
ANGLE_MULTS = [1, 2, 4, 8, 16]                          # Fourier multiples of the firing angle


def load(name):
    d = dict(np.load(f"data/{name}.npz"))
    # bounce-class label: 0..4 = hit after that many bounces, 5 = miss
    d["bclass"] = np.where(d["hit_bounce"] < 0, MISS_CLASS, d["hit_bounce"]).astype(np.int32)
    return d


# ----------------------------------------------------------------------------- inputs
_yy, _xx = np.mgrid[0:RES, 0:RES]
PIX = tf.constant(np.stack([(_xx + 0.5) / RES, (_yy + 0.5) / RES], -1), tf.float32)  # (64,64,2) xy


def ray_channel(shooter, angle, length=0.25):
    """Rasterize the first `length` of the firing direction as an image channel."""
    d = tf.stack([tf.cos(angle), tf.sin(angle)], -1)                      # (N,2)
    p0 = shooter[:, None, None, :]
    v = PIX[None] - p0
    t = tf.clip_by_value(tf.reduce_sum(v * d[:, None, None, :], -1), 0.0, length)
    dist = tf.norm(v - t[..., None] * d[:, None, None, :], axis=-1)
    return tf.cast(dist < 1.0 / RES, tf.float32)[..., None]


def make_dataset(d, kind, batch=256, shuffle=False, seed=0, aux=False):
    sc = d["scene"].astype(np.int32)
    ang = d["angle"].astype(np.float32)
    B = d["B"][sc].astype(np.float32)
    scal = np.stack([np.cos(ang), np.sin(ang), B / 4.0], 1).astype(np.float32)
    labels = {"hit": d["hit"].astype(np.float32), "bounce": d["bclass"]}
    if aux:   # path target packed as (x, y, valid) per vertex: (N, PATH_LEN, 3)
        labels["path"] = np.concatenate([d["path"], d["path_mask"][..., None]], -1).astype(np.float32)
    if kind == "cnn":
        imgs = tf.constant(d["img"])
        shooter = tf.constant(d["shooter"].astype(np.float32))
        ds = tf.data.Dataset.from_tensor_slices(((sc, ang, scal), labels))
        if shuffle:
            ds = ds.shuffle(len(sc), seed=seed)
        def fmap(x, y):
            s, a, z = x
            img = tf.cast(tf.gather(imgs, s), tf.float32) / 255.0
            img = tf.concat([img, ray_channel(tf.gather(shooter, s), a)], -1)
            return {"img": img, "scal": z}, y
        return ds.batch(batch).map(fmap, num_parallel_calls=tf.data.AUTOTUNE).prefetch(2)
    # transformer: per-example query token + its scene's wall tokens
    q = np.concatenate([d["shooter"][sc], d["enemy"][sc], scal], 1).astype(np.float32)
    walls, wmask = tf.constant(d["walls"]), tf.constant(d["wmask"])
    ds = tf.data.Dataset.from_tensor_slices(((sc, q), labels))
    if shuffle:
        ds = ds.shuffle(len(sc), seed=seed)
    def fmap(x, y):
        s, qq = x
        return {"walls": tf.gather(walls, s), "wmask": tf.gather(wmask, s), "query": qq}, y
    return ds.batch(batch).map(fmap, num_parallel_calls=tf.data.AUTOTUNE).prefetch(2)

# ----------------------------------------------------------------------------- models
def heads(h, aux=False):
    """Two outputs: a hit logit, and 6 bounce-class logits (0-4 bounces, or 5 = miss).
    With aux=True, a third output predicts the PATH_LEN path vertices in [0,1]^2 (Ablation D)."""
    out = {"hit": layers.Dense(1, name="hit")(h),
           "bounce": layers.Dense(N_BOUNCE_CLASSES, name="bounce")(h)}
    if aux:
        out["path"] = layers.Reshape((PATH_LEN, 2), name="path")(
            layers.Dense(2 * PATH_LEN, activation="sigmoid")(h))
    return out


def masked_path_loss(y_true, y_pred):
    """Mean squared distance between predicted and true vertices, over valid vertices only."""
    ops = keras.ops
    xy, m = y_true[..., :2], y_true[..., 2]
    se = ops.sum(ops.square(xy - y_pred), axis=-1)                          # (N, PATH_LEN)
    return ops.sum(se * m, axis=-1) / ops.maximum(ops.sum(m, axis=-1), 1.0)


def fourier_coords(x, K):
    """x (..., F) in [0,1] -> (..., F*(1+2K)): x, sin(2^k pi x), cos(2^k pi x) for k = 0..K-1."""
    ops = keras.ops
    F = x.shape[-1]
    xf = ops.expand_dims(x, -1) * (np.pi * 2.0 ** np.arange(K, dtype=np.float32))  # (..., F, K)
    enc = ops.concatenate([ops.expand_dims(x, -1), ops.sin(xf), ops.cos(xf)], axis=-1)
    return ops.reshape(enc, (-1,) + tuple(x.shape[1:-1]) + (F * (1 + 2 * K),))


def build_cnn(aux=False):
    img = keras.Input((RES, RES, 4), name="img"); scal = keras.Input((3,), name="scal")
    x = img
    for f in [32, 64, 64, 128]:
        x = layers.Conv2D(f, 3, padding="same", use_bias=False)(x)
        x = layers.ReLU()(layers.BatchNormalization()(x))
        x = layers.MaxPool2D()(x)
    x = layers.Flatten()(x)                                   # keeps spatial layout (4x4x128)
    h = layers.Concatenate()([layers.Dense(256, activation="relu")(x), scal])
    h = layers.Dense(256, activation="relu")(h)
    h = layers.Dense(128, activation="relu")(h)
    return keras.Model({"img": img, "scal": scal}, heads(h, aux), name="cnn")


def build_transformer(dim=64, n_layers=4, n_heads=4, aux=False, fourier=0):
    walls = keras.Input((32, 4), name="walls"); wmask = keras.Input((32,), dtype="bool", name="wmask")
    query = keras.Input((7,), name="query")      # shooter xy, enemy xy, cos, sin, B/4
    ops = keras.ops
    wi, qi = walls, query
    if fourier:   # Ablation E: finer encoding of the same numbers; no new information
        theta = ops.expand_dims(ops.arctan2(query[:, 5], query[:, 4]), -1)
        mt = theta * np.array(ANGLE_MULTS, np.float32)
        wi = fourier_coords(walls, fourier)
        qi = ops.concatenate([fourier_coords(query[:, :4], fourier), ops.sin(mt), ops.cos(mt),
                              query[:, 6:7]], axis=-1)
    w = layers.Dense(dim)(wi)
    qt = ops.expand_dims(layers.Dense(dim)(qi), 1)
    x = ops.concatenate([qt, w], axis=1)                                      # (N,33,dim)
    mask = ops.concatenate([ops.ones_like(wmask[:, :1]), wmask], axis=1)      # query token always valid
    attn_mask = ops.expand_dims(mask, 1)
    for _ in range(n_layers):
        a = layers.MultiHeadAttention(n_heads, dim // n_heads)(x, x, attention_mask=attn_mask)
        x = layers.LayerNormalization()(x + a)
        f = layers.Dense(dim)(layers.Dense(2 * dim, activation="relu")(x))
        x = layers.LayerNormalization()(x + f)
    h = layers.Dense(128, activation="relu")(x[:, 0])
    return keras.Model({"walls": walls, "wmask": wmask, "query": query}, heads(h, aux), name="transformer")

# ----------------------------------------------------------------------------- eval
def predict(model, ds, with_path=False):
    """Run the model over a dataset; return hit predictions (0/1) and bounce-class predictions
    (and, with_path, the predicted path vertices)."""
    out = model.predict(ds, verbose=0)
    ph, pb = (out["hit"][:, 0] > 0).astype(int), out["bounce"].argmax(1)
    return (ph, pb, out["path"]) if with_path else (ph, pb)


def path_error(d, pp):
    """Mean Euclidean distance (arena units) between predicted and true vertices, valid ones only."""
    m = d["path_mask"]
    dist = np.linalg.norm(pp - d["path"], axis=-1)
    r = {"mean": float(dist[m].mean()), "by_vertex": {}, "hits": float(dist[m & (d["hit"][:, None] == 1)].mean())}
    for i in range(PATH_LEN):
        if m[:, i].any():
            r["by_vertex"][i + 1] = float(dist[m[:, i], i].mean())
    return r


def balanced_acc(y, p):
    """Average of hit recall and miss recall. 0.5 = chance, 1.0 = perfect."""
    y, p = np.asarray(y), np.asarray(p)
    return 0.5 * ((p[y == 1] == 1).mean() + (p[y == 0] == 0).mean())


def evaluate(d, ph, pb):
    B = d["B"][d["scene"]]
    r = {"balanced_acc": balanced_acc(d["hit"], ph), "n": int(len(ph)),
         "bounce_class_acc_on_hits": float((pb[d["hit"] == 1] == d["bclass"][d["hit"] == 1]).mean()),
         "by_B": {}, "hit_recall_by_hit_bounce": {}}
    for b in sorted(set(B.tolist())):                      # accuracy for each bounce limit
        m = B == b
        r["by_B"][int(b)] = balanced_acc(d["hit"][m], ph[m])
    for k in sorted(set(d["hit_bounce"][d["hit"] == 1].tolist())):   # % of k-bounce hits caught
        m = d["hit_bounce"] == k
        r["hit_recall_by_hit_bounce"][int(k)] = float((ph[m] == 1).mean())
    return r


def env_info():
    import keras as _k
    return {"hostname": socket.gethostname(), "os": platform.platform(), "python": platform.python_version(),
            "tensorflow": tf.__version__, "keras": _k.__version__, "numpy": np.__version__}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["cnn", "transformer"], required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--train-split", default="train")
    ap.add_argument("--val-split", default="val")
    ap.add_argument("--tag", default="")
    ap.add_argument("--dim", type=int, default=64, help="transformer only")
    ap.add_argument("--layers", type=int, default=4, help="transformer only")
    ap.add_argument("--heads", type=int, default=4, help="transformer only")
    ap.add_argument("--aux-points", action="store_true", help="add path-vertex head (Ablation D)")
    ap.add_argument("--aux-weight", type=float, default=5.0)
    ap.add_argument("--fourier", type=int, default=0, help="transformer only: K frequencies (Ablation E)")
    ap.add_argument("--lr", type=float, default=1e-3, help="Adam learning rate")
    ap.add_argument("--save-model", action="store_true")
    args = ap.parse_args()
    if args.model == "cnn" and (args.fourier or (args.dim, args.layers, args.heads) != (64, 4, 4)):
        sys.exit("--fourier/--dim/--layers/--heads apply to the transformer only")
    name = f"{args.model}_{args.tag}_seed{args.seed}" if args.tag else f"{args.model}_seed{args.seed}"
    os.makedirs("results", exist_ok=True)
    keras.utils.set_random_seed(args.seed)

    eval_splits = list(dict.fromkeys([args.train_split, args.val_split] + EVAL_SPLITS))
    data = {s: load(s) for s in eval_splits}
    if args.aux_points and any("path" not in data[s] for s in eval_splits):
        sys.exit("data/*.npz has no path targets; rebuild with: python make_data.py --force")
    aux = args.aux_points
    if args.model == "cnn":
        model = build_cnn(aux=aux)
    else:
        model = build_transformer(args.dim, args.layers, args.heads, aux=aux, fourier=args.fourier)
    losses = {"hit": keras.losses.BinaryCrossentropy(from_logits=True),
              "bounce": keras.losses.SparseCategoricalCrossentropy(from_logits=True)}
    weights = {"hit": 1.0, "bounce": 0.5}
    if aux:
        losses["path"], weights["path"] = masked_path_loss, args.aux_weight
    model.compile(optimizer=keras.optimizers.Adam(args.lr), loss=losses, loss_weights=weights)
    print(model.name, "params:", model.count_params(), "| run:", name, flush=True)
    tr = make_dataset(data[args.train_split], args.model, shuffle=True, seed=args.seed, aux=aux)
    val = make_dataset(data[args.val_split], args.model)
    best, best_w, best_ep, hist = -1, None, 0, []
    t_start = time.time()
    for ep in range(args.epochs):
        t0 = time.time()
        h = model.fit(tr, epochs=1, verbose=0)
        ph, _ = predict(model, val)
        va = balanced_acc(data[args.val_split]["hit"], ph)
        rec = {"epoch": ep + 1, "train_loss": float(h.history["loss"][0]), "val_balanced_acc": va,
               "seconds": round(time.time() - t0, 1)}
        if aux:   # per-term losses, to check the path term neither swamps nor vanishes
            for k in ["hit", "bounce", "path"]:
                if f"{k}_loss" in h.history:
                    rec[f"{k}_loss"] = float(h.history[f"{k}_loss"][0])
        hist.append(rec)
        extra = "".join(f" {k} {rec[k]:.4f}" for k in ["hit_loss", "bounce_loss", "path_loss"] if k in rec)
        print(f"epoch {ep+1:2d} loss {rec['train_loss']:.4f}{extra} val_bal_acc {va:.4f} ({rec['seconds']:.0f}s)",
              flush=True)
        if va > best:
            best, best_w, best_ep = va, model.get_weights(), ep + 1
    train_seconds = time.time() - t_start
    model.set_weights(best_w)
    if args.save_model:
        os.makedirs("models", exist_ok=True)
        model.save_weights(f"models/{name}.weights.h5")
    results = {"model": args.model, "seed": args.seed, "tag": args.tag, "params": int(model.count_params()),
               "train_split": args.train_split, "val_split": args.val_split, "epochs": args.epochs, "lr": args.lr,
               "best_epoch": best_ep, "train_seconds": round(train_seconds, 1),
               "arch": ({"dim": args.dim, "layers": args.layers, "heads": args.heads, "fourier": args.fourier}
                        if args.model == "transformer" else {}),
               "aux_points": aux, "aux_weight": args.aux_weight if aux else None,
               "env": env_info(), "history": hist}
    for s in eval_splits:
        out = predict(model, make_dataset(data[s], args.model), with_path=aux)
        results[s] = evaluate(data[s], out[0], out[1])
        if aux:
            results[s]["path_vertex_err"] = path_error(data[s], out[2])
        print(s, json.dumps({k: results[s][k] for k in ["balanced_acc", "by_B"]}), flush=True)
    with open(f"results/{name}.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=1)
    print("saved", f"results/{name}.json")
