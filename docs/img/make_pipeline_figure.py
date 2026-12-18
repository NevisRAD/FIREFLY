"""Schematic of the FIREFLY pipeline for this repository (docs/img/pipeline.png). No data inputs.
Upper row: the stages in general form; lower row: the toy example of this repository.

Usage:  python docs/img/make_pipeline_figure.py
"""

import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

OUT_DIR = os.path.dirname(os.path.abspath(__file__))

# ─────────────────────────────────────────────
# STYLE
# ─────────────────────────────────────────────
MM = 1 / 25.4
W, H = 180.0, 70.0                     # figure size in mm; all coordinates below are in mm
plt.rcParams.update({"font.size": 7, "pdf.fonttype": 42, "savefig.dpi": 300})
INK, INK_MUTED = "#1f1f1d", "#52514e"
C1, C2 = "#2a78d6", "#199e70"          # part 1 (application-specific), part 2 (common)
TINT1, TINT2 = "#eaf2fc", "#e8f6f1"

# ─────────────────────────────────────────────
# CONTENT: title, general note, implementation in this work, part
# ─────────────────────────────────────────────
STAGES = [
    ("Data and task",
     "detector images;\nanomaly detection,\nclassification, …",
     "toy images, " r"$64\times64$" ":\ntracks (background),\nshowers (outlier\nexposure), vertices\n(unseen anomaly)", 1),
    ("Large network\n(Teacher)",
     "any architecture:\nCNN, autoencoder,\ntransformer, …",
     "convolutional\nautoencoder,\n59,375 parameters;\nscore: reconstruc-\ntion error", 1),
    ("Knowledge\ndistillation",
     "common\nprocedure,\ntuned settings",
     "regression of\nthe Teacher\nscore, with\naugmentation", 2),
    ("Small network\n(Student)",
     "quantized CNN;\noutput layer set\nby the task",
     "1,613 parameters;\n16-bit fixed point,\nQKeras", 2),
    ("Firmware",
     r"hls4ml $\rightarrow$ HLS code" "\n" r"$\rightarrow$ FPGA bitstream",
     "hls4ml project and\nbit-accurate\nC simulation\n(no FPGA needed)", 2),
    ("Benchmark",
     "task performance,\nresource usage,\nlatency and power",
     "efficiency vs.\nbackground\nacceptance; Teacher,\nStudent, firmware", 2),
]
BOX_W = [25.5, 25.5, 22, 25.5, 25.5, 25.5]
GAP = 4.0
X0 = 6.6
YA0, YA1 = 37.0, 58.0                  # upper row (general pipeline)
YB0, YB1 = 5.0, 29.0                   # lower row (this work)


def box(ax, x, y, w, h, ec, fc="white", lw=0.9, ls="-", r=1.6, z=2):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}",
                                fc=fc, ec=ec, lw=lw, ls=ls, zorder=z))


def arrow(ax, x0, x1, y, color=INK_MUTED):
    ax.add_patch(FancyArrowPatch((x0, y), (x1, y), arrowstyle="-|>", mutation_scale=7,
                                 lw=1.0, color=color, shrinkA=0, shrinkB=0, zorder=3))


def main():
    fig = plt.figure(figsize=(W * MM, H * MM))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")

    xs = [X0]
    for w in BOX_W[:-1]:
        xs.append(xs[-1] + w + GAP)

    # Bands for the two parts of the pipeline
    split = xs[2] - GAP / 2
    bands = [(xs[0] - 2.0, split - 0.6, TINT1, C1, "1", "Application-specific"),
             (split + 0.6, xs[-1] + BOX_W[-1] + 2.0, TINT2, C2, "2", "Largely independent of the application")]
    for bx0, bx1, tint, col, num, label in bands:
        box(ax, bx0, 1.5, bx1 - bx0, H - 3.0, ec="none", fc=tint, r=2.5, z=0)
        ax.add_patch(plt.Circle((bx0 + 4.2, H - 5.6), 1.9, fc=col, ec="none", zorder=3))
        ax.text(bx0 + 4.2, H - 5.7, num, color="white", fontweight="bold", fontsize=7.5,
                ha="center", va="center", zorder=4)
        ax.text(bx0 + 7.4, H - 5.7, label, color=col, fontweight="bold", fontsize=7.5,
                ha="left", va="center", zorder=4)

    # Row labels
    for y0, y1, label in [(YA0, YA1, "Pipeline"), (YB0, YB1, "This example")]:
        ax.text(2.2, (y0 + y1) / 2, label, rotation=90, ha="center", va="center",
                fontsize=7, color=INK_MUTED, fontstyle="italic")

    ya = (YA0 + YA1) / 2
    for i, ((title, note, here, part), x, w) in enumerate(zip(STAGES, xs, BOX_W)):
        col = C1 if part == 1 else C2
        xc = x + w / 2
        is_kd = title.startswith("Knowledge")
        # Upper row: the stage in general form (distillation is drawn as a process, in solid color)
        box(ax, x, YA0, w, YA1 - YA0, ec=col, fc=col if is_kd else "white", r=4.0 if is_kd else 1.6)
        ax.text(xc, YA1 - 2.2, title, ha="center", va="top", fontsize=7.5, fontweight="bold",
                color="white" if is_kd else INK, linespacing=1.15, zorder=4)
        ax.text(xc, YA0 + 2.2, note, ha="center", va="bottom", fontsize=6.0,
                color="white" if is_kd else INK_MUTED, linespacing=1.2, zorder=4)
        if i < len(STAGES) - 1:
            arrow(ax, x + w + 0.5, xs[i + 1] - 0.5, ya)
        # Lower row: implementation in this work
        ax.plot([xc, xc], [YB1, YA0], color=col, lw=0.7, ls=(0, (1, 1.5)), zorder=1)
        box(ax, x, YB0, w, YB1 - YB0, ec=col, lw=0.6, r=1.6)
        ax.text(xc, (YB0 + YB1) / 2, here, ha="center", va="center", fontsize=6.0, color=INK,
                linespacing=1.25, zorder=4)

    fig.savefig(os.path.join(OUT_DIR, "pipeline.png"), dpi=200)
    plt.close(fig)
    print("saved pipeline.png")


if __name__ == "__main__":
    main()
