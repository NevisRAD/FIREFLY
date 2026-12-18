"""Stage 3, knowledge distillation: train the Student to reproduce the frozen Teacher.

Recipe (the one used in the paper):
  target       y = ln(1 + y_scale * s_T(x))
  batches      a fixed fraction of outlier-exposure images in every batch, so that the Student
               also learns the Teacher response to anomalous inputs
  augmentation random flips along both axes and, with probability overlay_p, an overlay of a second
               image (sum in raw charge, then renormalize); the Teacher is evaluated on the
               augmented images to give their targets, so the Student learns the Teacher function
               rather than a fixed set of labels
  loss         mean absolute error weighted by (y / <y>)^tail_gamma (more weight on the high-score tail)
  schedule     Adam, cosine decay of the learning rate to 1% over all epochs, no early stopping
  checkpoint   after each epoch, Spearman rank correlation between Student and Teacher on the
               background validation set and on the outlier validation set; the epoch with the
               highest mean of the two is kept (a selection threshold depends only on the ordering)
"""
import time

import numpy as np
import tensorflow as tf
from scipy.stats import spearmanr

from . import teacher as T


def predict(model, X, batch=2048):
    return np.concatenate([np.asarray(model(tf.constant(X[i:i + batch]), training=False)).ravel()
                           for i in range(0, len(X), batch)]).astype(np.float32)


def overlay(x, x2, p, q99):
    """Pile-up augmentation: add the raw charge of a second image, renormalize; applied per image with probability p."""
    q = tf.math.expm1(x * q99) + tf.math.expm1(x2 * q99)
    xo = tf.clip_by_value(tf.math.log1p(q) / q99, 0.0, 1.0)
    m = tf.cast(tf.random.uniform([tf.shape(x)[0], 1, 1, 1]) < p, tf.float32)
    return m * xo + (1 - m) * x


def random_flip(x):
    n = tf.shape(x)[0]
    f1 = tf.cast(tf.random.uniform([n, 1, 1, 1]) < 0.5, tf.float32)
    f2 = tf.cast(tf.random.uniform([n, 1, 1, 1]) < 0.5, tf.float32)
    x = f1 * tf.reverse(x, [1]) + (1 - f1) * x
    return f2 * tf.reverse(x, [2]) + (1 - f2) * x


def train(cfg, student, teacher, X_bg, X_oe, val_sets, q99, save_path, log=print):
    """Distil `teacher` into `student`.

    X_bg, X_oe : background and outlier-exposure training images
    val_sets   : [(X, y), ...] validation images and Teacher targets used to select the checkpoint
    save_path  : file that receives the weights of the selected checkpoint
    Returns the per-epoch history; `student` holds the selected weights on return.
    """
    d = cfg.distill
    tf.keras.utils.set_random_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    n_bg, n_oe = len(X_bg), len(X_oe)
    X = tf.constant(np.concatenate([X_bg, X_oe]))
    k_oe = int(round(d.batch * d.oe_frac))
    k_bg = d.batch - k_oe
    steps = max(1, n_bg // k_bg)
    # Mean target over the training images (unaugmented), for the tail weight
    y_mean = float(np.mean(T.to_target(np.concatenate([T.scores(teacher, X_bg), T.scores(teacher, X_oe)]), d.y_scale)))

    lr = tf.keras.optimizers.schedules.CosineDecay(d.lr, d.epochs * steps, alpha=0.01)
    opt = tf.keras.optimizers.Adam(lr)

    @tf.function
    def step(idx):
        x = tf.gather(X, idx)
        x = overlay(x, tf.random.shuffle(x), d.overlay_p, q99)
        x = random_flip(x)
        y = tf.math.log1p(d.y_scale * T.score_tf(teacher, x))
        w = tf.pow(tf.maximum(y, 1e-3) / y_mean, d.tail_gamma)
        with tf.GradientTape() as tape:
            s = tf.reshape(student(x, training=True), [-1])
            loss = tf.reduce_sum(w * tf.abs(s - y)) / tf.reduce_sum(w)
            total = loss + tf.add_n(student.losses) if student.losses else loss
        grads = tape.gradient(total, student.trainable_variables)
        opt.apply_gradients(zip(grads, student.trainable_variables))
        return loss

    best, hist = -np.inf, []
    for ep in range(1, d.epochs + 1):
        t0, pb, po, losses = time.time(), rng.permutation(n_bg), rng.permutation(n_oe), []
        for i in range(steps):
            ib = pb[i * k_bg:(i + 1) * k_bg]
            io = po[np.arange(i * k_oe, (i + 1) * k_oe) % n_oe] + n_bg
            losses.append(float(step(tf.constant(np.concatenate([ib, io]).astype(np.int32)))))
        # A constant Student output has no rank correlation (nan); count it as the worst value.
        rhos = [float(np.nan_to_num(spearmanr(y, predict(student, Xv))[0], nan=-1.0)) for Xv, y in val_sets]
        sel = float(np.mean(rhos))
        improved = sel > best
        if improved:
            best = sel
            student.save_weights(save_path)
        hist.append(dict(epoch=ep, loss=float(np.mean(losses)), rho_val=rhos[0], rho_oe_val=rhos[1], sel=sel, best=improved))
        if improved or ep % 10 == 0 or ep == d.epochs:
            log(f"epoch {ep:4d}  loss {np.mean(losses):.4f}  rho(val) {rhos[0]:.4f}  rho(OE val) {rhos[1]:.4f} "
                f"{'*' if improved else ' '}  ({time.time() - t0:.1f} s)")
    student.load_weights(save_path)
    return hist
