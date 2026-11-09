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