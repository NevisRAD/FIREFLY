# Overview of the pipeline

FIREFLY takes detector images and a task and ends with a network running on an FPGA, with numbers
for what each step costs. It is organized as six stages in two parts.

![The FIREFLY pipeline](img/pipeline.png)

**Part 1 is specific to the application.** The detector data and the task determine how the images
are prepared and which large network, the **Teacher**, is trained on them. The Teacher runs offline
in floating point, is not limited by the FPGA, and can have any architecture.

**Part 2 is largely independent of the application.** The Teacher is compressed by knowledge
distillation into a small, quantized convolutional network, the **Student**, which is converted to
firmware with [hls4ml](https://fastmachinelearning.org/hls4ml/) and implemented on an FPGA. Every
stage is then benchmarked on the same held-out images.

| # | Stage | Part | Input | Output | Page |
|---|---|---|---|---|---|
| 1 | Data and task | 1 | detector readout | normalized images, split into training, validation and test sets | [01](01_data_and_task.md) |
| 2 | Large network (Teacher) | 1 | training images | trained Teacher; one score per image | [02](02_teacher.md) |
| 3 | Knowledge distillation | 2 | frozen Teacher, training images | trained Student weights | [03](03_distillation.md) |
| 4 | Small network (Student) | 2 | image size, width | quantized model definition | [04](04_student.md) |
| 5 | Firmware | 2 | trained Student | HLS project, C simulation, (bitstream) | [05](05_firmware.md) |
| 6 | Benchmark | 2 | scores of every stage | performance, resources, latency, power | [06](06_benchmarking.md) |

Stages 3 and 4 are described on separate pages but run in one script, because the Student is
defined and trained together.

## What "largely independent" means

- The **distillation procedure** is the same for any Teacher. Its settings (target transformation,
  loss weighting, augmentation, schedule) have to be tuned for each application.
- The **Student** follows one template. Only its output layer depends on the task: one score for
  anomaly detection, one output per class for classification.
- The **hls4ml conversion and the FPGA flow** do not depend on the application. They depend on the
  FPGA.
- The **benchmarks** are the same for every application; the signal samples and the baseline are
  not.

Only anomaly detection is demonstrated, in the paper and here. Statements about other tasks
describe what the pipeline is designed for and have not been tested.

## The example in this repository and the one in the paper

| | This repository | Paper |
|---|---|---|
| Data | toy images generated on the fly | MicroBooNE open data (collection plane) |
| Nominal class | straight tracks and noise hits | cosmic-ray activity (real data) |
| Outlier exposure and main benchmark | "shower" images | simulated ν<sub>e</sub> CC interactions |
| Unseen anomaly | "vertex" images | ν<sub>μ</sub> NC interactions |
| Teacher | same autoencoder, trained alone | autoencoder, co-trained with an auxiliary Student |
| Student | same topology; dense layer and batch normalization as separate layers | batch normalization folded into the quantized dense layer (`QDenseBatchnorm`) |
| hls4ml | released version, `Vitis` backend | [NevisRAD/hls4ml](https://github.com/NevisRAD/hls4ml), branch `firefly` (`VitisAccelerator` backend) |
| Stops at | bit-accurate C simulation | kernel running on an Alveo U250 |
| Code | here | [seokjuchung/E2E4RAD](https://github.com/seokjuchung/E2E4RAD) |

The toy exists so that every step can be run in minutes without downloading data. Its numbers say
nothing about a real detector.

## How to read the stage pages

Every page has the same sections.

- **Purpose**: what the stage is for.
- **Inputs / Outputs**: files, with array shapes.
- **Run**: the command.
- **Check**: what to look at before going on, with the values from one run of the example.
- **Adapt**: what to change for your own application.
- **Pitfalls**: mistakes that cost us time.
