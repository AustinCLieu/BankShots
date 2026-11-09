"""Train and evaluate shot-outcome models (TensorFlow / Keras).

Models
  cnn          -- BASELINE. Sees the arena as a 64x64 image (walls, shooter, enemy, plus a 4th
                  channel drawing the first 0.25 units of the firing direction) and the bounce limit B.
  transformer  -- Sees the arena as geometry: one token per wall (its endpoints), and one query
                  token (shooter, enemy, firing direction, B). Self-attention over the tokens.

Both predict, in one shot, (a) hit vs. miss and (b) the bounce count of the hit (classes 0-4,
or 5 = miss). Loss = BCE(hit) + 0.5 * CE(bounce class). Adam, lr 1e-3, batch 256.
Model selection: the epoch with the best validation balanced accuracy.

Usage: python train.py --model cnn --seed 0
"""
import argparse, json, os, time
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

RES, N_BOUNCE_CLASSES, MISS_CLASS = 64, 6, 5
SPLITS = ["train", "val", "test", "more_bounces", "new_angles"]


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


def make_dataset(d, kind, batch=256, shuffle=False, seed=0):
    sc = d["scene"].astype(np.int32)
    ang = d["angle"].astype(np.float32)
    B = d["B"][sc].astype(np.float32)
    scal = np.stack([np.cos(ang), np.sin(ang), B / 4.0], 1).astype(np.float32)
    labels = {"hit": d["hit"].astype(np.float32), "bounce": d["bclass"]}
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
def heads(h):
    """Two outputs: a hit logit, and 6 bounce-class logits (0-4 bounces, or 5 = miss)."""
    return {"hit": layers.Dense(1, name="hit")(h),
            "bounce": layers.Dense(N_BOUNCE_CLASSES, name="bounce")(h)}


def build_cnn():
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
    return keras.Model({"img": img, "scal": scal}, heads(h), name="cnn")


def build_transformer(dim=64, n_layers=4, n_heads=4):
    walls = keras.Input((32, 4), name="walls"); wmask = keras.Input((32,), dtype="bool", name="wmask")
    query = keras.Input((7,), name="query")
    ops = keras.ops
    w = layers.Dense(dim)(walls)
    qt = ops.expand_dims(layers.Dense(dim)(query), 1)
    x = ops.concatenate([qt, w], axis=1)                                      # (N,33,dim)
    mask = ops.concatenate([ops.ones_like(wmask[:, :1]), wmask], axis=1)      # query token always valid
    attn_mask = ops.expand_dims(mask, 1)
    for _ in range(n_layers):
        a = layers.MultiHeadAttention(n_heads, dim // n_heads)(x, x, attention_mask=attn_mask)
        x = layers.LayerNormalization()(x + a)
        f = layers.Dense(dim)(layers.Dense(2 * dim, activation="relu")(x))
        x = layers.LayerNormalization()(x + f)
    h = layers.Dense(128, activation="relu")(x[:, 0])
    return keras.Model({"walls": walls, "wmask": wmask, "query": query}, heads(h), name="transformer")

# ----------------------------------------------------------------------------- eval
def predict(model, ds):
    """Run the model over a dataset; return hit predictions (0/1) and bounce-class predictions."""
    out = model.predict(ds, verbose=0)
    return (out["hit"][:, 0] > 0).astype(int), out["bounce"].argmax(1)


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


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["cnn", "transformer"], required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=12)
    args = ap.parse_args()
    os.makedirs("results", exist_ok=True)
    keras.utils.set_random_seed(args.seed)
    data = {s: load(s) for s in SPLITS}
    model = build_cnn() if args.model == "cnn" else build_transformer()
    model.compile(optimizer=keras.optimizers.Adam(1e-3),
                  loss={"hit": keras.losses.BinaryCrossentropy(from_logits=True),
                        "bounce": keras.losses.SparseCategoricalCrossentropy(from_logits=True)},
                  loss_weights={"hit": 1.0, "bounce": 0.5})
    print(model.name, "params:", model.count_params())
    tr = make_dataset(data["train"], args.model, shuffle=True, seed=args.seed)
    val = make_dataset(data["val"], args.model)
    best, best_w, hist = -1, None, []
    for ep in range(args.epochs):
        t0 = time.time()
        h = model.fit(tr, epochs=1, verbose=0)
        ph, _ = predict(model, val)
        va = balanced_acc(data["val"]["hit"], ph)
        hist.append({"epoch": ep + 1, "train_loss": float(h.history["loss"][0]), "val_balanced_acc": va})
        print(f"epoch {ep+1:2d} loss {h.history['loss'][0]:.4f} val_bal_acc {va:.4f} ({time.time()-t0:.0f}s)", flush=True)
        if va > best:
            best, best_w = va, model.get_weights()
    model.set_weights(best_w)
    results = {"model": args.model, "seed": args.seed, "params": int(model.count_params()), "history": hist}
    for s in SPLITS:
        ph, pb = predict(model, make_dataset(data[s], args.model))
        results[s] = evaluate(data[s], ph, pb)
        print(s, json.dumps({k: results[s][k] for k in ["balanced_acc", "by_B"]}))
    json.dump(results, open(f"results/{args.model}_seed{args.seed}.json", "w"), indent=1)