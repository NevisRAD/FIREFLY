"""Stage 1: generate the toy images, normalize and split them. See docs/01_data_and_task.md.

Usage:  python scripts/01_make_data.py [--config config.yaml] [--quick]
Writes  <out>/data/X_<split>.npy    normalized images, (N, H, W, 1) float32 in [0, 1]
        <out>/data/adc_<split>.npy  raw charge sum per image, (N,) float32
        <out>/data/norm.json        normalization constant q99 and image counts
        <out>/data/examples.png     example images of each class
"""
import _common  # noqa: F401
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from firefly import config, toy_data


def main():
    cfg = config.from_args(__doc__.splitlines()[0])
    counts, q99 = toy_data.build_dataset(cfg)
    print(f"q99 = {q99:.4f}")
    for name, n in counts.items():
        X, adc = toy_data.load_split(cfg, name)
        hits = (X[..., 0] > 0).sum(axis=(1, 2))
        print(f"  {name:12s} {n:6d} images   non-zero pixels: median {np.median(hits):5.0f} "
              f"({100 * np.median(hits) / X[0].size:4.1f}%)   raw sum: median {np.median(adc):8.0f}")

    fig, axes = plt.subplots(3, 4, figsize=(8, 6.2))
    for row, (kind, split) in zip(axes, toy_data.EVAL_SETS.items()):
        X, _ = toy_data.load_split(cfg, split)
        for j, ax in enumerate(row):
            ax.imshow(X[j, ..., 0], cmap="viridis", vmin=0, vmax=1, origin="lower")
            ax.set_xticks([]); ax.set_yticks([])
        row[0].set_ylabel(kind)
    fig.tight_layout()
    fig.savefig(os.path.join(cfg.dir.data, "examples.png"), dpi=150)
    print(f"wrote {cfg.dir.data}")


if __name__ == "__main__":
    main()
