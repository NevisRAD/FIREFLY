"""Stage 2, large network (Teacher): convolutional autoencoder trained with outlier exposure.

The Teacher runs offline in floating point and is not constrained by the FPGA. Its anomaly score is
the reconstruction error over the non-zero pixels of the input,
    s_T(x) = mean over {p: x_p > 0} of (x_p - xhat_p)^2,
and it is trained to minimize
    <s_T(x)>_background + oe_lambda * <max(0, oe_margin - s_T(x'))>_outliers.

To use another Teacher, keep the interface: a function that maps a batch of images to one score per
image (score_tf) and a transformation of that score into the Student target (to_target).
"""
import os
import time

import numpy as np
import tensorflow as tf
from tensorflow.keras.layers import Activation, AveragePooling2D, Conv2D, Conv2DTranspose, Input
from tensorflow.keras.models import Model


def build_teacher(input_shape=(64, 64, 1)):
    """Encoder: 4 x [Conv 3x3 -> ReLU -> AvgPool 2] (20, 30, 40, 40 filters), bottleneck Conv(4);
    decoder: transposed convolutions (40, 40, 30, 1). 59,375 parameters for a 64x64 input."""
    x = inputs = Input(shape=input_shape, name="teacher_inputs_")
    for i, f in enumerate((20, 30, 40, 40), 1):
        x = Conv2D(f, (3, 3), padding="same", name=f"teacher_conv2d_{i}")(x)
        x = Activation("relu", name=f"teacher_relu_{i}")(x)
        x = AveragePooling2D((2, 2), name=f"teacher_pool_{i}")(x)
    x = Conv2D(4, (3, 3), padding="same", name="teacher_bottleneck")(x)
    x = Activation("relu", name="teacher_bottleneck_relu")(x)
    for i, f in enumerate((40, 40, 30), 1):
        x = Conv2DTranspose(f, (3, 3), strides=2, padding="same", name=f"teacher_deconv_{i}")(x)
        x = Activation("relu", name=f"teacher_relu_{i + 4}")(x)
    outputs = Conv2DTranspose(1, (3, 3), strides=2, activation="relu", padding="same", name="teacher_outputs")(x)
    return Model(inputs, outputs, name="FireflyTeacher")


# ─────────────────────────────────────────────
# SCORE AND TARGET
# ─────────────────────────────────────────────
def score_tf(teacher, x):
    """Teacher anomaly score s_T: reconstruction MSE over the non-zero pixels, one value per image."""
    xhat = teacher(x, training=False)
    mask = tf.cast(x > 0, tf.float32)
    nz = tf.reduce_sum(mask, axis=[1, 2, 3]) + 1e-8
    return tf.reduce_sum(mask * tf.square(x - xhat), axis=[1, 2, 3]) / nz


def scores(teacher, X, batch=1024):
    return np.concatenate([score_tf(teacher, tf.constant(X[i:i + batch])).numpy() for i in range(0, len(X), batch)])


def to_target(s_t, y_scale):
    """Student regression target y = ln(1 + y_scale * s_T): compresses the long tail of the score."""
    return np.log1p(y_scale * s_t).astype(np.float32)


def load_teacher(cfg):
    teacher = tf.keras.models.load_model(os.path.join(cfg.dir.teacher, "teacher.h5"), compile=False)
    teacher.trainable = False
    return teacher


# ─────────────────────────────────────────────
# TRAINING
# ─────────────────────────────────────────────
def train(cfg, X_train, X_val, X_oe, X_oe_val, log=print):
    """Train the Teacher; keeps the weights with the lowest validation loss (same two terms as the training
    loss, on the background and outlier validation sets). Returns (model, history)."""
    t = cfg.teacher
    tf.keras.utils.set_random_seed(cfg.seed)
    model = build_teacher(X_train.shape[1:])
    opt = tf.keras.optimizers.Adam(t.lr)
    Xb, Xo = tf.constant(X_train), tf.constant(X_oe)

    def per_image(x, training):
        mask = tf.cast(x > 0, tf.float32)
        nz = tf.reduce_sum(mask, axis=[1, 2, 3]) + 1e-8
        return tf.reduce_sum(mask * tf.square(x - model(x, training=training)), axis=[1, 2, 3]) / nz

    @tf.function
    def step(ib, io):
        with tf.GradientTape() as tape:
            loss_bg = tf.reduce_mean(per_image(tf.gather(Xb, ib), True))
            loss_oe = tf.reduce_mean(tf.maximum(0.0, t.oe_margin - per_image(tf.gather(Xo, io), True)))
            total = loss_bg + t.oe_lambda * loss_oe
        grads = tape.gradient(total, model.trainable_variables)
        opt.apply_gradients(zip(grads, model.trainable_variables))
        return loss_bg, loss_oe

    def per_image_np(X):
        return np.concatenate([per_image(tf.constant(X[i:i + 1024]), False).numpy() for i in range(0, len(X), 1024)])

    def val_loss():
        v_bg = float(per_image_np(X_val).mean())
        v_oe = float(np.maximum(0.0, t.oe_margin - per_image_np(X_oe_val)).mean())
        return v_bg + t.oe_lambda * v_oe, v_bg, v_oe

    rng = np.random.default_rng(cfg.seed)
    steps = max(1, len(X_train) // t.batch)
    best, best_w, wait, hist = np.inf, model.get_weights(), 0, []
    for ep in range(1, t.epochs + 1):
        t0, pb, lb, lo = time.time(), rng.permutation(len(X_train)), [], []
        for i in range(steps):
            ib = pb[i * t.batch:(i + 1) * t.batch].astype(np.int32)
            io = rng.integers(0, len(X_oe), t.oe_batch).astype(np.int32)
            a, b = step(tf.constant(ib), tf.constant(io))
            lb.append(float(a)); lo.append(float(b))
        v, v_bg, v_oe = val_loss()
        improved = v < best
        if improved:
            best, best_w, wait = v, model.get_weights(), 0
        else:
            wait += 1
        hist.append(dict(epoch=ep, loss_bg=np.mean(lb), loss_oe=np.mean(lo), val=v, val_bg=v_bg, val_oe=v_oe, best=improved))
        log(f"epoch {ep:3d}  bg {np.mean(lb):.5f}  oe {np.mean(lo):.5f}  val {v:.5f} (bg {v_bg:.5f}, oe {v_oe:.5f}) "
            f"{'*' if improved else wait}  ({time.time() - t0:.1f} s)")
        if wait >= t.patience:
            log("early stop")
            break
    model.set_weights(best_w)
    return model, hist
