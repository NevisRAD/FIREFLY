# Stage 6: Benchmarking

Part 2 of the pipeline (independent of the application). In the paper: Appendix A.6; sections
"Performance metrics" and "Hardware benchmarking".

## Purpose

Say what each step of the pipeline costs. The same held-out images are scored at every stage, so
that a loss can be attributed to one step:

    Teacher  →  Student (QKeras)  →  HLS C simulation  →  Student on the FPGA
          distillation      fixed-point firmware      hardware

Three aspects are benchmarked:

| Aspect | Quantities | In this example |
|---|---|---|
| Task performance | efficiency at fixed background acceptance, ROC AUC, agreement between stages | measured (below) |
| Resource usage | DSP slices, look-up tables, flip-flops, block RAM after implementation, relative to the part of the device available | not measured (needs synthesis) |
| Latency and power | kernel latency and initiation interval, end-to-end time per image, board power | not measured (needs synthesis and the card) |

## Definitions

- **Background acceptance** (false-positive rate): fraction of background test images above the
  threshold. It sets how much data a trigger on the score would keep.
- **Efficiency**: fraction of signal images above the same threshold.
- Thresholds are set on the background test set, separately for every score. Uncertainties are
  binomial standard deviations of the efficiency; they do not include the uncertainty of the
  threshold, which matters at 0.1% acceptance (8 background images here).
- **Overlap**: of the images that the Teacher selects at a given background acceptance, the
  fraction that the Student also selects, each with its own threshold.
- **Baseline**: the sum of the raw pixel values of the image, a proxy for the deposited charge.
  A learned score is worth its cost only where it beats this.

## Inputs

`output/data/adc_*.npy`, `output/teacher/y_*.npy`, `output/student/s_*.npy`,
`output/student/summary.json`, `output/hls/csim.npz`.

## Outputs

In `output/benchmark/`: `results.md` (the tables below), `results.json`, and four figures
(`fig_scores.png`, `fig_roc.png`, `fig_correlation.png`, `fig_hls_agreement.png`).

## Run

    python scripts/05_benchmark.py

A few seconds.

## Check

Results of our run. Teacher: 59,375 parameters. Student: 1,613 parameters (37 times fewer).

**Selection performance.** Efficiency at fixed background acceptance.

| Signal | Score | ROC AUC | Eff. at 10% | Eff. at 1% | Eff. at 0.1% |
|---|---|---|---|---|---|
| Shower | Pixel sum | 0.525 | 5.3 ± 0.3% | 0.2 ± 0.1% | 0.0 ± 0.0% |
| Shower | Teacher | 0.987 | 97.3 ± 0.2% | 95.7 ± 0.3% | 89.3 ± 0.4% |
| Shower | Student (QKeras) | 0.989 | 98.0 ± 0.2% | 95.1 ± 0.3% | 89.5 ± 0.4% |
| Vertex | Pixel sum | 0.782 | 37.2 ± 0.7% | 14.3 ± 0.5% | 7.0 ± 0.4% |
| Vertex | Teacher | 0.943 | 85.9 ± 0.5% | 14.8 ± 0.5% | 3.1 ± 0.2% |
| Vertex | Student (QKeras) | 0.754 | 47.3 ± 0.7% | 18.5 ± 0.5% | 4.4 ± 0.3% |

![Efficiency against background acceptance](img/fig_roc.png)

**Teacher to Student.**

| Sample | Pearson r | Spearman ρ | Overlap at 1% | Overlap at 0.1% |
|---|---|---|---|---|
| Background | 0.706 | 0.360 | -- | -- |
| Shower | 0.980 | 0.982 | 98.7% | 98.3% |
| Vertex | 0.729 | 0.327 | 72.5% | 67.5% |

![Student output against Teacher target](img/fig_correlation.png)

**Software to firmware** (first 500 images of each set). "Decisions changed" counts images that
fall on different sides of the 1% threshold in the C simulation and in QKeras.

| Sample | Images | max \|HLS − QKeras\| | Mean difference | Decisions changed |
|---|---|---|---|---|
| Background | 500 | 0.0101 | −0.0005 | 0 |
| Shower | 500 | 0.0168 | −0.0008 | 0 |
| Vertex | 500 | 0.0137 | −0.0006 | 0 |

![Score distributions](img/fig_scores.png)

### How to read these results

- **Showers.** The showers carry almost no extra charge, so the pixel sum does not find them. The
  Teacher selects 96% at 1% background acceptance, the Student 95%, and the two select the same
  images (99% overlap). Distillation into a network with 37 times fewer parameters costs at most
  a point of efficiency here, and the conversion to fixed point changes no decision.
- **Vertices.** This class was never shown in training. Both networks rank it above background on
  average (the Student less well than the pixel sum, AUC 0.75 against 0.78), but at 1% acceptance
  the Teacher does no better than the pixel sum and the Student only slightly, and at 0.1% both do
  worse. The Student agrees with the Teacher on only 73% of the selected images. The pipeline
  reports this as it is: sensitivity to anomalies unlike the outlier sample has to be measured,
  and here it is weak.
- **Variation between runs.** Training is not bit-reproducible on a GPU. In the three full
  distillations run while writing this page (from two Teacher trainings), the shower efficiency of
  the Student at 1% was 93%, 96% and 95%, and its vertex efficiency 32%, 18% and 19%.

Pass criteria for the example: the Teacher and the Student select more than about 90% of showers
at 1% background acceptance, the shower overlap is above about 95%, and no decision changes
between QKeras and the C simulation.

## Resources, latency and power

These need the second half of [Stage 5](05_firmware.md) and are not produced by the example. How
the paper obtained them:

| Quantity | Source |
|---|---|
| Kernel latency, initiation interval (clock cycles) | Vitis HLS synthesis report; multiply by the clock period |
| Resource utilization | implementation reports after linking, as a fraction of one super logic region; HLS estimates are conservative for everything but DSP slices |
| End-to-end time per image | wall-clock time of the host application divided by the number of images, looping over images held in memory to exclude file reading |
| FPGA board power | `xbutil examine --report electrical`, polled before and during the run (`fpga/profile_card.sh`) |
| GPU latency and power | timed inference at batch size 1 and at a large batch; `nvidia-smi` polled during sustained inference |

The platforms differ, so these numbers characterize each deployment. They are not a like-for-like
comparison. The paper's scripts are in
[E2E4RAD `documents/v2/`](https://github.com/seokjuchung/E2E4RAD/tree/main/documents/v2)
(`measure_latency_v2.py`, `measure_power_v2.py`).

For orientation, the paper's Student-S (1,614 parameters, the same topology as here) uses 11% of
the DSP slices and 6% of the look-up tables of one super logic region of an Alveo U250 and
processes one 64 × 64 image every 43.6 µs at a 300 MHz kernel clock. Those numbers are for the
paper's hand-chosen precisions and do not transfer to the configuration of this example.

## Adapt

- Edit `CLASS` and `SIGNALS` at the top of `scripts/05_benchmark.py` for your samples.
- Add the selection your experiment would use without machine learning as a baseline.
- Choose the background acceptances from the data rate you can afford, and make sure the
  background test set is large enough to define the tightest threshold.
- If the anomalies carry more charge than the background, part of the separation is calorimetric.
  Bin the efficiency in the pixel sum to separate that from the response to topology (the paper's
  Figure "Dependence of the selection on deposited charge").

## Pitfalls

- **Evaluating on images used for outlier exposure.** Use the held-out half.
- **Comparing efficiencies at thresholds set on another score.** Set every threshold on the
  background scores of the score it belongs to.
- **Reading the efficiency for the OE class as model independence.** It is not. That is what the
  unseen class is for.
- **Thresholds in deployment.** Calibrate them on the output of the firmware itself, not on the
  software Student.
