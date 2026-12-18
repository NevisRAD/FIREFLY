"""Stages 3 and 4: build the quantized Student and distil the frozen Teacher into it.
See docs/03_distillation.md and docs/04_student.md.

Usage:  python scripts/03_distill.py [--config config.yaml] [--quick]
Reads   <out>/data/X_*.npy, <out>/teacher/teacher.h5, <out>/teacher/y_*.npy
Writes  <out>/student/best_student.h5   weights of the selected checkpoint (weights only)
        <out>/student/history.csv       per-epoch loss and rank correlations
        <out>/student/s_<split>.npy     Student output on the evaluation splits, (N,) float32
        <out>/student/summary.json      parameter count, selected epoch, correlations with the Teacher
"""
import _common  # noqa: F401
import json
import os

import numpy as np
import pandas as pd

from firefly import config, distill, metrics, students, teacher, toy_data


def main():
    cfg = config.from_args(__doc__.splitlines()[0])
    X_bg, _ = toy_data.load_split(cfg, "train")
    X_oe, _ = toy_data.load_split(cfg, "oe_train")
    val_sets = [(toy_data.load_split(cfg, s)[0], np.load(os.path.join(cfg.dir.teacher, f"y_{s}.npy")))
                for s in ("val", "oe_val")]

    tea = teacher.load_teacher(cfg)
    stu = students.build_student(X_bg.shape[1:], cfg.student.width)
    n_params = int(stu.count_params())
    print(f"Student parameters: {n_params:,} (Teacher: {tea.count_params():,}, "
          f"{tea.count_params() / n_params:.0f} times more)")

    save_path = os.path.join(cfg.dir.student, "best_student.h5")
    hist = distill.train(cfg, stu, tea, X_bg, X_oe, val_sets, toy_data.load_q99(cfg), save_path)
    pd.DataFrame(hist).to_csv(os.path.join(cfg.dir.student, "history.csv"), index=False)
    best = max(hist, key=lambda h: h["sel"])

    # Check: the Student must reproduce the Teacher target on images it has not seen.
    summary = dict(n_params=n_params, teacher_params=int(tea.count_params()), best_epoch=best["epoch"],
                   rho_val=best["rho_val"], rho_oe_val=best["rho_oe_val"])
    bg_t = np.load(os.path.join(cfg.dir.teacher, "y_test.npy"))
    s = {}
    for kind, split in toy_data.EVAL_SETS.items():
        X, _ = toy_data.load_split(cfg, split)
        s[kind] = distill.predict(stu, X)
        np.save(os.path.join(cfg.dir.student, f"s_{split}.npy"), s[kind])
        y = np.load(os.path.join(cfg.dir.teacher, f"y_{split}.npy"))
        r, rho = metrics.correlation(y, s[kind])
        summary[f"pearson_{kind}"], summary[f"spearman_{kind}"] = r, rho
        line = f"  {kind:10s} Pearson r {r:.3f}  Spearman rho {rho:.3f}"
        if kind != "background":
            summary[f"overlap1_{kind}"] = metrics.overlap(bg_t, s["background"], y, s[kind], 0.01)
            line += f"  overlap with Teacher selection at 1% {100 * summary[f'overlap1_{kind}']:.1f}%"
        print(line)
    json.dump(summary, open(os.path.join(cfg.dir.student, "summary.json"), "w"), indent=1)
    print(f"selected epoch {best['epoch']}; wrote {cfg.dir.student}")


if __name__ == "__main__":
    main()
