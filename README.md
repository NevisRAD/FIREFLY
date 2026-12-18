# FIREFLY: from detector images to an anomaly detector on an FPGA

FIREFLY (Fast Inference for Rare Events based on Features in Liquid-argon ionization imagerY) is
an end-to-end pipeline for real-time anomaly detection on particle-imaging detector data. It goes
from training on detector images to inference on a field-programmable gate array (FPGA), and
benchmarks every step on the way.

This repository is the **guide to the pipeline**: one page per stage, written so that a person or
an AI agent can follow it, and a **small example that runs in minutes** on toy images without any
download or FPGA tools.

- Paper: *FIREFLY: An End-to-End Framework for Benchmarking Real-time Anomaly Detection in Particle
  Imaging Detectors and Example Application on LArTPC Open Data*, S. Chung and G. Karagiorgi
  (reference to be added). The stage pages follow its Appendix A.
- Code and results of the paper (MicroBooNE open data, Alveo U250):
  [seokjuchung/E2E4RAD](https://github.com/seokjuchung/E2E4RAD).

![The FIREFLY pipeline](docs/img/pipeline.png)

## The pipeline

| # | Stage | What it does | Page | Script |
|---|---|---|---|---|
| 1 | Data and task | detector readout → normalized images and splits | [docs/01](docs/01_data_and_task.md) | `scripts/01_make_data.py` |
| 2 | Large network (Teacher) | trains a network that gives one score per image | [docs/02](docs/02_teacher.md) | `scripts/02_train_teacher.py` |
| 3 | Knowledge distillation | trains a small network to reproduce that score | [docs/03](docs/03_distillation.md) | `scripts/03_distill.py` |
| 4 | Small network (Student) | quantized convolutional network for the FPGA | [docs/04](docs/04_student.md) | (built in stage 3) |
| 5 | Firmware | hls4ml project and bit-accurate C simulation; build and run on a card | [docs/05](docs/05_firmware.md), [fpga/](fpga/README.md) | `scripts/04_convert_hls.py` |
| 6 | Benchmark | performance of every stage on the same images | [docs/06](docs/06_benchmarking.md) | `scripts/05_benchmark.py` |

Stages 1 and 2 are specific to a detector and a task. Stages 3 to 6 are meant to be reused. Start
with [docs/00_overview.md](docs/00_overview.md); to apply the pipeline to your own data, follow
[docs/adapting.md](docs/adapting.md). AI agents: read [CLAUDE.md](CLAUDE.md) first.

## Quick start

    git clone git@github.com:seokjuchung/FIREFLY.git
    cd FIREFLY
    conda env create -f environment.yml
    conda activate firefly
    pip install --no-deps -r requirements-pip.txt

    scripts/run_all.sh --quick     # smoke test, under a minute; numbers are meaningless
    scripts/run_all.sh             # the example, about 6 minutes on one GPU

Each stage can also be run on its own, in order:

    python scripts/01_make_data.py
    python scripts/02_train_teacher.py
    python scripts/03_distill.py
    python scripts/04_convert_hls.py
    python scripts/05_benchmark.py

Outputs go to `output/` (set by `output_dir` in `config.yaml`); the results table is
`output/benchmark/results.md`. All settings are in [`config.yaml`](config.yaml).

Requirements: Linux, conda, and `g++` for the C simulation. A GPU is recommended for the full
example and not needed for `--quick`. Tested with Python 3.11, TensorFlow 2.21 with tf-keras,
QKeras 0.9.0 and hls4ml 1.3.1. QKeras needs Keras 2: the scripts set `TF_USE_LEGACY_KERAS=1`.

## What the example shows

Toy images, 64 × 64 pixels: straight tracks as background, "showers" as the anomaly used for
outlier exposure, and "vertices" as an anomaly never shown in training.

![Example images](docs/img/examples.png)

Results of one run (signal efficiency at 1% background acceptance; see
[docs/06](docs/06_benchmarking.md) for the full tables and how they vary between runs):

| Score | Parameters | Shower | Vertex |
|---|---|---|---|
| Pixel sum (baseline) | -- | 0.2% | 14.3% |
| Teacher (autoencoder) | 59,375 | 95.7% | 14.8% |
| Student (quantized) | 1,613 | 95.1% | 18.5% |

- Of the showers selected by the Teacher, the Student also selects 98.7%.
- The bit-accurate C simulation of the firmware differs from the software Student by at most 0.017
  on an output that spans 0 to 9, and changes none of 1,500 selection decisions.
- The response to the unseen class is weak. The example keeps this result because it is the
  typical situation: sensitivity beyond the outlier sample has to be measured, not assumed.

The toy only demonstrates the procedure. It says nothing about a real detector; for that, see the
paper.

## Differences from the paper

| | This repository | Paper ([E2E4RAD](https://github.com/seokjuchung/E2E4RAD)) |
|---|---|---|
| Data | toy images | MicroBooNE open data |
| Teacher training | alone | jointly with an auxiliary Student (co-learning) |
| Student dense block | `QDense` + `BatchNormalization` | `QDenseBatchnorm` (batch normalization folded during training) |
| hls4ml | release 1.3.1, `Vitis` backend, inferred precisions | [NevisRAD/hls4ml](https://github.com/NevisRAD/hls4ml) branch `firefly`, `VitisAccelerator` backend, hand-chosen precisions |
| End point | bit-accurate C simulation | kernel running on an Alveo U250 |

## Repository layout

    README.md, CLAUDE.md (AGENTS.md)   start here; instructions for AI agents
    config.yaml                        all settings
    environment.yml, requirements-pip.txt
    docs/                              one page per stage, overview, adaptation checklist
    firefly/                           the code of each stage (toy_data, teacher, distill, students, hls, metrics)
    scripts/                           one script per stage, run_all.sh
    fpga/                              build and run on an Alveo card (not run for the toy model)

## Questions

Please open an issue in this repository.
