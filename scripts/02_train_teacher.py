"""Stage 2: train the Teacher autoencoder with outlier exposure and score every split. See docs/02_teacher.md.

Usage:  python scripts/02_train_teacher.py [--config config.yaml] [--quick]
Reads   <out>/data/X_{train,val,oe_train,oe_val}.npy
Writes  <out>/teacher/teacher.h5        full Keras model (Keras 2 HDF5 format)
        <out>/teacher/history.csv       per-epoch losses
        <out>/teacher/s_<split>.npy     Teacher score s_T of every split, (N,) float32
        <out>/teacher/y_<split>.npy     Student target ln(1 + y_scale * s_T), (N,) float32
"""
import _common  # noqa: F401
import os

import numpy as np
import pandas as pd

from firefly import config, metrics, teacher, toy_data


def main():
    cfg = config.from_args(__doc__.splitlines()[0])
    X_train, _ = toy_data.load_split(cfg, "train")
    X_val, _ = toy_data.load_split(cfg, "val")
    X_oe, _ = toy_data.load_split(cfg, "oe_train")
    X_oe_val, _ = toy_data.load_split(cfg, "oe_val")
    model, hist = teacher.train(cfg, X_train, X_val, X_oe, X_oe_val)
    print(f"Teacher parameters: {model.count_params():,}")
    model.save(os.path.join(cfg.dir.teacher, "teacher.h5"))
    pd.DataFrame(hist).to_csv(os.path.join(cfg.dir.teacher, "history.csv"), index=False)

    s = {}
    for name in toy_data.SPLITS:
        X, _ = toy_data.load_split(cfg, name)
        s[name] = teacher.scores(model, X)
        np.save(os.path.join(cfg.dir.teacher, f"s_{name}.npy"), s[name])
        np.save(os.path.join(cfg.dir.teacher, f"y_{name}.npy"), teacher.to_target(s[name], cfg.distill.y_scale))

    # Check: the Teacher must separate the held-out anomalies from the background test set.
    print(f"fraction of OE training images above the margin: {(s['oe_train'] > cfg.teacher.oe_margin).mean():.2f}")
    for kind in ("shower", "vertex"):
        sig = s[toy_data.EVAL_SETS[kind]]
        e, de = metrics.eff_at(s["test"], sig, 0.01)
        print(f"  {kind:7s} ROC AUC {metrics.roc_auc(s['test'], sig):.3f}   "
              f"efficiency at 1% background acceptance {100 * e:.1f} +- {100 * de:.1f}%")
    print(f"wrote {cfg.dir.teacher}")


if __name__ == "__main__":
    main()
