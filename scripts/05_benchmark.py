"""Stage 6: benchmark every stage on the same held-out images. See docs/06_benchmarking.md.

Usage:  python scripts/05_benchmark.py [--config config.yaml] [--quick]
Reads   <out>/data/adc_*.npy, <out>/teacher/y_*.npy, <out>/student/s_*.npy, <out>/student/summary.json,
        <out>/hls/csim.npz
Writes  <out>/benchmark/results.md     the tables below, as markdown
        <out>/benchmark/results.json   the same numbers
        <out>/benchmark/fig_scores.png, fig_roc.png, fig_correlation.png, fig_hls_agreement.png
"""
import _common  # noqa: F401
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from firefly import config, metrics, toy_data

CLASS = {"background": ("Background", "#52514e"), "shower": ("Shower", "#d55181"), "vertex": ("Vertex", "#7b4fc9")}
SCORE = {"sum": ("Pixel sum", "#8a8984", "--"), "teacher": ("Teacher", "#2a78d6", "-"), "student": ("Student (QKeras)", "#199e70", "-")}
SIGNALS = ("shower", "vertex")
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 200})


def load(cfg):
    """scores[name][kind] for the three scores on the full evaluation sets, and the C-simulation subset."""
    s = {k: {} for k in SCORE}
    for kind, split in toy_data.EVAL_SETS.items():
        s["sum"][kind] = np.load(os.path.join(cfg.dir.data, f"adc_{split}.npy"))
        s["teacher"][kind] = np.load(os.path.join(cfg.dir.teacher, f"y_{split}.npy"))
        s["student"][kind] = np.load(os.path.join(cfg.dir.student, f"s_{split}.npy"))
    return s, dict(np.load(os.path.join(cfg.dir.hls, "csim.npz")))


def tables(cfg, s, csim):
    res = {"selection": {}, "distillation": {}, "firmware": {}}
    for sig in SIGNALS:
        for name in SCORE:
            bg, x = s[name]["background"], s[name][sig]
            row = {"auc": metrics.roc_auc(bg, x)}
            for acc, tag in metrics.ACCEPTANCES:
                row[f"eff_{tag}"], row[f"err_{tag}"] = metrics.eff_at(bg, x, acc)
            res["selection"][f"{sig}/{name}"] = row
    for kind in toy_data.EVAL_SETS:
        r, rho = metrics.correlation(s["teacher"][kind], s["student"][kind])
        row = {"pearson": r, "spearman": rho}
        if kind in SIGNALS:
            for acc, tag in metrics.ACCEPTANCES[1:]:
                row[f"overlap_{tag}"] = metrics.overlap(s["teacher"]["background"], s["student"]["background"],
                                                        s["teacher"][kind], s["student"][kind], acc)
        res["distillation"][kind] = row
    # Firmware: C simulation vs QKeras on the first n_csim images of each set; decisions at the 1% threshold
    thr = metrics.threshold_at(s["student"]["background"], 0.01)
    for kind in toy_data.EVAL_SETS:
        yk, yh = csim[f"keras_{kind}"], csim[f"hls_{kind}"]
        res["firmware"][kind] = {"n": int(len(yk)), "max_abs": float(np.abs(yh - yk).max()), "mean_diff": float((yh - yk).mean()),
                                 "decisions_changed": int(((yk > thr) != (yh > thr)).sum())}
    res["sizes"] = json.load(open(os.path.join(cfg.dir.student, "summary.json")))
    return res


def to_markdown(res):
    L = ["# FIREFLY example: benchmark results", "",
         f"Teacher: {res['sizes']['teacher_params']:,} parameters. Student: {res['sizes']['n_params']:,} parameters "
         f"({res['sizes']['teacher_params'] / res['sizes']['n_params']:.0f} times fewer).", "",
         "## Selection performance", "",
         "Signal efficiency at fixed background acceptance (thresholds set on the background test set; binomial uncertainties).", "",
         "| Signal | Score | ROC AUC | Eff. at 10% | Eff. at 1% | Eff. at 0.1% |", "|---|---|---|---|---|---|"]
    for key, r in res["selection"].items():
        sig, name = key.split("/")
        effs = " | ".join(f"{100 * r[f'eff_{t}']:.1f} ± {100 * r[f'err_{t}']:.1f}%" for _, t in metrics.ACCEPTANCES)
        L.append(f"| {CLASS[sig][0]} | {SCORE[name][0]} | {r['auc']:.3f} | {effs} |")
    L += ["", "## Teacher to Student (distillation)", "",
          "Correlation between the Student output and its target, and the fraction of Teacher-selected images that the Student also selects.", "",
          "| Sample | Pearson r | Spearman ρ | Overlap at 1% | Overlap at 0.1% |", "|---|---|---|---|---|"]
    for kind, r in res["distillation"].items():
        ov = " | ".join(f"{100 * r[k]:.1f}%" if k in r else "--" for k in ("overlap_1%", "overlap_0.1%"))
        L.append(f"| {CLASS[kind][0]} | {r['pearson']:.3f} | {r['spearman']:.3f} | {ov} |")
    L += ["", "## Software to firmware (HLS C simulation)", "",
          "Bit-accurate C simulation of the firmware against the QKeras Student on the same images. "
          "\"Decisions changed\" counts images that fall on different sides of the 1% threshold.", "",
          "| Sample | Images | max \\|HLS − QKeras\\| | Mean difference | Decisions changed |", "|---|---|---|---|---|"]
    for kind, r in res["firmware"].items():
        L.append(f"| {CLASS[kind][0]} | {r['n']} | {r['max_abs']:.4f} | {r['mean_diff']:+.5f} | {r['decisions_changed']} |")
    return "\n".join(L) + "\n"


def figures(cfg, s, csim):
    out = cfg.dir.benchmark
    # Score distributions with the 1% thresholds
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.8))
    for ax, name in zip(axes, ("teacher", "student")):
        lo, hi = 0.0, max(np.quantile(s[name][k], 0.999) for k in CLASS)
        for kind, (label, col) in CLASS.items():
            ax.hist(s[name][kind], bins=80, range=(lo, hi), density=True, histtype="step", color=col, lw=1.3,
                    label=f"{label} ({len(s[name][kind]):,})")
        ax.axvline(metrics.threshold_at(s[name]["background"], 0.01), color="#52514e", ls=":", lw=1)
        ax.set_yscale("log"); ax.set_ylabel("Normalized counts")
        ax.set_xlabel(r"Teacher score, $\ln(1 + 100\,s_T)$" if name == "teacher" else "Student output")
    axes[0].legend(frameon=False, fontsize=7)
    fig.tight_layout(); fig.savefig(os.path.join(out, "fig_scores.png")); plt.close(fig)

    # Efficiency versus background acceptance
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 3.0), sharey=True)
    acc = np.logspace(-3, 0, 200)
    for ax, sig in zip(axes, SIGNALS):
        for name, (label, col, ls) in SCORE.items():
            thr = np.quantile(s[name]["background"], 1 - acc)
            ax.plot(acc, [(s[name][sig] > t).mean() for t in thr], color=col, ls=ls, lw=1.4, label=label)
        ax.plot(acc, acc, color="#b8b7b2", ls="-.", lw=0.8, label="Random")
        ax.set_xscale("log"); ax.set_xlabel("Background acceptance"); ax.set_title(CLASS[sig][0], fontsize=8)
        ax.grid(alpha=0.3, lw=0.4)
    axes[0].set_ylabel("Signal efficiency"); axes[0].legend(frameon=False, fontsize=7)
    fig.tight_layout(); fig.savefig(os.path.join(out, "fig_roc.png")); plt.close(fig)

    # Student output versus Teacher target
    fig, axes = plt.subplots(1, 3, figsize=(7.1, 2.6))
    for ax, (kind, (label, col)) in zip(axes, CLASS.items()):
        t, y = s["teacher"][kind], s["student"][kind]
        hi = max(t.max(), y.max()) * 1.02
        ax.scatter(t, y, s=1.5, color=col, alpha=0.25, lw=0, rasterized=True)
        ax.plot([0, hi], [0, hi], color="#52514e", ls="--", lw=0.8)
        ax.set_xlim(0, hi); ax.set_ylim(0, hi); ax.set_xlabel("Teacher target"); ax.set_title(label, fontsize=8)
        ax.text(0.05, 0.92, f"r = {metrics.correlation(t, y)[0]:.3f}", transform=ax.transAxes)
    axes[0].set_ylabel("Student output")
    fig.tight_layout(); fig.savefig(os.path.join(out, "fig_correlation.png")); plt.close(fig)

    # HLS C simulation versus QKeras
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.8))
    for kind, (label, col) in CLASS.items():
        yk, yh = csim[f"keras_{kind}"], csim[f"hls_{kind}"]
        axes[0].scatter(yk, yh, s=3, color=col, alpha=0.5, lw=0, label=label)
        axes[1].hist(yh - yk, bins=60, histtype="step", color=col, lw=1.3)
    hi = max(v.max() for v in csim.values()) * 1.02
    axes[0].plot([0, hi], [0, hi], color="#52514e", ls="--", lw=0.8)
    axes[0].set_xlabel("QKeras Student output"); axes[0].set_ylabel("HLS C-simulation output"); axes[0].legend(frameon=False, fontsize=7)
    axes[1].set_xlabel("HLS − QKeras"); axes[1].set_ylabel("Images")
    fig.tight_layout(); fig.savefig(os.path.join(out, "fig_hls_agreement.png")); plt.close(fig)


def main():
    cfg = config.from_args(__doc__.splitlines()[0])
    s, csim = load(cfg)
    res = tables(cfg, s, csim)
    json.dump(res, open(os.path.join(cfg.dir.benchmark, "results.json"), "w"), indent=1)
    md = to_markdown(res)
    open(os.path.join(cfg.dir.benchmark, "results.md"), "w").write(md)
    figures(cfg, s, csim)
    print(md)
    print(f"wrote {cfg.dir.benchmark}")


if __name__ == "__main__":
    main()
