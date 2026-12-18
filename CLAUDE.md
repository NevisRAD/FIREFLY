# Instructions for AI agents (and a checklist for humans)

This repository is a guide to the FIREFLY pipeline with a small runnable example. Read `README.md`
first, then `docs/00_overview.md`. Each stage has one page in `docs/` with the same sections:
Purpose, Inputs, Outputs, Run, Check, Adapt, Pitfalls.

## Rules

1. **Run the stages in order.** Each stage reads the files written by the earlier ones.

   | Stage | Script | Page |
   |---|---|---|
   | 1 Data and task | `scripts/01_make_data.py` | `docs/01_data_and_task.md` |
   | 2 Teacher | `scripts/02_train_teacher.py` | `docs/02_teacher.md` |
   | 3 Distillation, 4 Student | `scripts/03_distill.py` | `docs/03_distillation.md`, `docs/04_student.md` |
   | 5 Firmware (to C simulation) | `scripts/04_convert_hls.py` | `docs/05_firmware.md` |
   | 6 Benchmark | `scripts/05_benchmark.py` | `docs/06_benchmarking.md` |

2. **Do the Check of a stage before starting the next one.** Each page states what to look at and
   what counts as a pass. If a check fails, stop and report the numbers. Do not continue with a
   Teacher that does not separate the anomalies, a Student that does not follow the Teacher, or
   firmware that does not reproduce the Student: the later stages would only hide the problem.

3. **Use `--quick` only to test that the code runs.** It trains for a few epochs on a few thousand
   images and writes to `output/quick/`. Its numbers mean nothing and must not be reported as results.

4. **Set `TF_USE_LEGACY_KERAS=1`.** QKeras needs Keras 2. The `firefly` package sets it on import,
   and so does `scripts/run_all.sh`; set it yourself in any new script before importing TensorFlow.

5. **Keep outputs out of the repository.** Everything is written under `output_dir` of `config.yaml`
   (default `output/`, which is git-ignored). Do not commit images, models or HLS projects.

6. **Change settings in `config.yaml`, not in the code.** Say which values you changed when you
   report results.

7. **Ask before anything that needs Vitis or an FPGA card.** The example stops at the bit-accurate
   C simulation. The scripts in `fpga/` synthesize, link and run on an Alveo U250. They take hours,
   need licensed tools and a card, and have not been run for the toy model.

8. **Report what you measured.** Quote the tables written by `scripts/05_benchmark.py`
   (`output/benchmark/results.md`). The numbers in the docs are from one run on one machine; a new
   run will differ within the ranges given there.

## When adapting the pipeline to new data

Follow `docs/adapting.md`. Replace one stage at a time and repeat its Check before moving on. The
parts that are specific to an application are the data loader (`firefly/toy_data.py`) and the
Teacher (`firefly/teacher.py`). The distillation, the Student template, the hls4ml conversion and
the benchmark are meant to be reused, with the settings in `config.yaml` tuned.

## When to stop and ask the person you are working for

- A Check fails and the cause is not one of the listed Pitfalls.
- A step would need more than the hardware at hand (GPU memory, Vitis, the card).
- The data or the task differ from the example in a way the docs do not cover, for example images
  that are not sparse, several input channels, or a task other than a single anomaly score.
