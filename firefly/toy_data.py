"""Stage 1, data and task: toy images, normalization and splits.

The toy stands in for a detector: sparse 2D images in which the nominal class and the anomalies
differ in topology rather than only in total charge.
  background  1-4 straight through-going tracks (the role of cosmic rays)
              plus isolated noise hits, which are present in every image
  shower      a cone of scattered hits on top of background tracks (the role of nu_e CC);
              half is used for outlier exposure (OE), half is held out
  vertex      2-4 short, heavily ionizing prongs from one point on top of background tracks
              (the role of a topology that is absent from training); evaluation only

To use your own data, replace make_images() by a loader that returns raw images of shape
(N, H, W) and keep build_dataset() (normalization, splits, file names) as it is.
"""
import json
import os

import numpy as np
from sklearn.model_selection import train_test_split

KINDS = ("background", "shower", "vertex")
SPLITS = ("train", "val", "test", "oe_train", "oe_val", "shower_eval", "vertex_eval")
EVAL_SETS = {"background": "test", "shower": "shower_eval", "vertex": "vertex_eval"}


# ─────────────────────────────────────────────
# GENERATOR
# ─────────────────────────────────────────────
def _deposit(img, r, c, q):
    """Add charges q at fractional positions (r, c), shared between the four nearest pixels."""
    n = img.shape[0]
    r0, c0 = np.floor(r).astype(int), np.floor(c).astype(int)
    fr, fc = r - r0, c - c0
    for dr, dc, w in ((0, 0, (1 - fr) * (1 - fc)), (0, 1, (1 - fr) * fc), (1, 0, fr * (1 - fc)), (1, 1, fr * fc)):
        rr, cc = r0 + dr, c0 + dc
        ok = (rr >= 0) & (rr < n) & (cc >= 0) & (cc < n)
        np.add.at(img, (rr[ok], cc[ok]), (q * w)[ok])


def _segment(img, rng, p0, p1, dedx):
    """Straight ionization track from p0 to p1 with fluctuating charge per unit length."""
    length = float(np.hypot(*(p1 - p0)))
    k = max(2, int(length / 0.5))
    t = np.linspace(0.0, 1.0, k)
    pts = p0[None, :] + t[:, None] * (p1 - p0)[None, :]
    q = dedx * (length / k) * rng.lognormal(0.0, 0.35, k)
    _deposit(img, pts[:, 0], pts[:, 1], q)


def _edge_point(rng, n):
    """Random point on the border of the image, and the index of its side."""
    side, u = rng.integers(4), rng.uniform(0, n - 1)
    return np.array([(0, u), (n - 1, u), (u, 0), (u, n - 1)][side]), side


def add_track(img, rng, dedx=300.0):
    n = img.shape[0]
    p0, s0 = _edge_point(rng, n)
    p1, s1 = _edge_point(rng, n)
    while s1 == s0:
        p1, s1 = _edge_point(rng, n)
    _segment(img, rng, p0, p1, dedx * rng.uniform(0.8, 1.2))
    if rng.random() < 0.3:      # short delta-ray stub leaving the track
        a = p0 + rng.uniform(0.1, 0.9) * (p1 - p0)
        ang = rng.uniform(0, 2 * np.pi)
        _segment(img, rng, a, a + rng.uniform(2, 5) * np.array([np.cos(ang), np.sin(ang)]), dedx)


def add_shower(img, rng):
    n = img.shape[0]
    v = rng.uniform(0.15 * n, 0.85 * n, 2)
    ang = rng.uniform(0, 2 * np.pi)
    u, w = np.array([np.cos(ang), np.sin(ang)]), np.array([-np.sin(ang), np.cos(ang)])
    k = int(rng.integers(8, 80))                      # number of hits, a proxy for the shower energy
    t = rng.gamma(3.0, n / 13.0, k)                    # depth along the shower axis
    s = rng.normal(0.0, 0.6 + 0.12 * t)                # lateral spread grows with depth
    pts = v[None, :] + t[:, None] * u[None, :] + s[:, None] * w[None, :]
    _deposit(img, pts[:, 0], pts[:, 1], 60.0 + rng.exponential(220.0, k))


def add_noise(img, rng):
    """Activity present in every image: isolated hits and, sometimes, a compact cluster of a few hits."""
    n = img.shape[0]
    k = int(rng.poisson(5))
    _deposit(img, rng.uniform(0, n - 1, k), rng.uniform(0, n - 1, k), 60.0 + rng.exponential(150.0, k))
    if rng.random() < 0.25:
        c, k = rng.uniform(0, n - 1, 2), int(rng.integers(3, 9))
        _deposit(img, c[0] + rng.normal(0, 1.2, k), c[1] + rng.normal(0, 1.2, k), 60.0 + rng.exponential(200.0, k))


def add_vertex(img, rng):
    n = img.shape[0]
    v = rng.uniform(0.15 * n, 0.85 * n, 2)
    for _ in range(int(rng.integers(2, 5))):
        ang = rng.uniform(0, 2 * np.pi)
        end = v + rng.uniform(5, 18) * np.array([np.cos(ang), np.sin(ang)])
        _segment(img, rng, v, end, rng.uniform(600.0, 1200.0))


def make_images(kind, n_images, rng, size=64, threshold=50.0, min_hits=20):
    """Raw images of one kind, shape (n_images, size, size), float32, after threshold and activity filter."""
    out = np.zeros((n_images, size, size), np.float32)
    i = 0
    while i < n_images:
        img = np.zeros((size, size), np.float64)
        n_tracks = int(rng.integers(1, 5)) if kind == "background" else int(rng.integers(1, 4))
        for _ in range(n_tracks):
            add_track(img, rng)
        if kind == "shower":
            add_shower(img, rng)
        elif kind == "vertex":
            add_vertex(img, rng)
        add_noise(img, rng)
        img[img < threshold] = 0.0
        if (img > 0).sum() >= min_hits:
            out[i] = img
            i += 1
    return out


# ─────────────────────────────────────────────
# NORMALIZATION, SPLITS, FILES
# ─────────────────────────────────────────────
def normalize(raw, q99):
    """x = min[ln(1 + q) / q99, 1]; q99 is fixed on the background training images."""
    return np.clip(np.log1p(raw) / q99, 0.0, 1.0).astype(np.float32)[..., None]


def denormalize_tf(x, q99):
    import tensorflow as tf
    return tf.math.expm1(x * q99)


def build_dataset(cfg):
    """Generate, split, normalize and save. Writes X_<split>.npy, adc_<split>.npy and norm.json to cfg.dir.data."""
    d, rng, seed = cfg.data, np.random.default_rng(cfg.seed), cfg.seed
    gen = lambda kind, n: make_images(kind, n, rng, d.image_size, d.pixel_threshold, d.min_hits)
    bg, shower, vertex = gen("background", d.n_background), gen("shower", d.n_shower), gen("vertex", d.n_vertex)

    train, test = train_test_split(bg, test_size=d.test_split, random_state=seed)
    train, val = train_test_split(train, test_size=d.val_split, random_state=seed)
    oe, shower_eval = train_test_split(shower, test_size=0.5, random_state=seed)
    oe_train, oe_val = train_test_split(oe, test_size=d.oe_val_split, random_state=seed)
    raw = dict(train=train, val=val, test=test, oe_train=oe_train, oe_val=oe_val,
               shower_eval=shower_eval, vertex_eval=vertex)

    q99 = float(np.percentile(np.log1p(train[train > 0]), 99))
    for name, r in raw.items():
        np.save(os.path.join(cfg.dir.data, f"X_{name}.npy"), normalize(r, q99))
        np.save(os.path.join(cfg.dir.data, f"adc_{name}.npy"), r.sum(axis=(1, 2)).astype(np.float32))
    json.dump({"q99": q99, "counts": {k: int(len(v)) for k, v in raw.items()}},
              open(os.path.join(cfg.dir.data, "norm.json"), "w"), indent=1)
    return {k: len(v) for k, v in raw.items()}, q99


def load_split(cfg, name):
    """Normalized images (N, H, W, 1) and raw charge sums (N,) of one split."""
    return (np.load(os.path.join(cfg.dir.data, f"X_{name}.npy")),
            np.load(os.path.join(cfg.dir.data, f"adc_{name}.npy")))


def load_q99(cfg):
    return float(json.load(open(os.path.join(cfg.dir.data, "norm.json")))["q99"])
