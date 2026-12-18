# Stage 4: Small network (Student)

Part 2 of the pipeline (common template, task-specific output). In the paper: Appendix A.4;
section "Teacher and Student networks".

## Purpose

Define a network that is small enough for a fraction of an FPGA, uses only operations that hls4ml
can turn into firmware, and is trained with the fixed-point precision it will have on the device.

## Template

`firefly/students.py`, built with QKeras for quantization-aware training.

| Block | Layers | Output shape (64 × 64 input, `width` = 1) |
|---|---|---|
| 4 × convolution stage | `QConv2D` 3×3, stride 1, no bias → quantized ReLU → `AveragePooling2D` 2×2 | 32×32×4, 16×16×6, 8×8×8, 4×4×8 |
| Readout | `GlobalAveragePooling2D` and `GlobalMaxPooling2D`, concatenated | 16 |
| Head | `QDense(16)` → `BatchNormalization` → quantized ReLU | 16 |
| Output | `Dense(1)` → ReLU | 1 (non-negative score) |

- **Full resolution first.** The first convolution has stride 1 and sees every pixel, so the
  network can resolve fine structure before the image is downsampled. In our tests, Students with
  a strided first convolution followed the Teacher clearly less well, and making them wider did
  not help: the topology, not the size, was the limit.
- **It costs little on the FPGA.** In a streaming implementation the throughput is set by the rate
  at which input pixels arrive (about three clock cycles per pixel), and the number of multipliers
  scales with the number of weights, not with the image size.
- **One width multiplier.** `width` scales the filters (4, 6, 8, 8) and the dense units (16).
  `width: 1.0` corresponds to Student-S of the paper and `width: 1.5` to Student-L.
- **Quantization.** Convolution weights, dense weights and biases, and activations use 16 bits with
  6 integer bits (`quantized_bits(16, 6)`, `quantized_relu(16, 6)`).
- **Task-specific output.** Only the last row depends on the task: a single non-negative output
  for an anomaly score, or `Dense(n_classes)` with a softmax for classification (not tested here).

## Inputs

The image shape and `student.width` in `config.yaml`. The Student is built and trained by
`scripts/03_distill.py`; there is no separate script for this stage.

## Outputs

The model definition. Its trained weights are `output/student/best_student.h5`
([Stage 3](03_distillation.md)).

## Run

    python -c "from firefly import students; m = students.build_student(width=1.0); m.summary(); print(students.count_multipliers(m))"

## Check

- `width: 1.0` gives 1,613 parameters and 1,532 multipliers (kernel weights), 37 times fewer
  parameters than the Teacher. `width: 1.5` gives 3,529 parameters.
- The distillation check of [Stage 3](03_distillation.md) is the real test of the Student.

## Adapt

- Increase `width` only after tuning the distillation. In the paper, going from 1.0 to 1.5 mainly
  improved the correlation for background images; the efficiency for neutrino interactions was
  the same.
- For a different image size, keep the feature map before the global pooling at a few pixels per
  side. Add or remove entries in `BASE_FILTERS`.
- Keep to layer types that hls4ml supports in `io_stream` mode. Check a new layer type with the
  C simulation of [Stage 5](05_firmware.md) before training for long.

## Pitfalls

- **Clipped batch-normalization weights.** The paper's Students fold the batch normalization into
  the quantized dense layer during training (`QDenseBatchnorm`). With a narrow quantizer such as
  `quantized_bits(8, 1)` the folded weights are clipped at ±2, which made full-resolution
  Students unstable. Use 16 bits with 6 integer bits there.
- **Difference from the paper.** This example keeps `QDense` and `BatchNormalization` as two
  standard layers, because the released hls4ml has no converter for `QDenseBatchnorm` (the
  [NevisRAD fork](https://github.com/NevisRAD/hls4ml) has). The parameter count differs by one
  (1,613 against 1,614) and the batch normalization becomes its own fixed-point layer in the
  firmware.
- **A dead output.** The score passes through a final ReLU. If the last dense layer starts with a
  negative output for every image, the gradient is zero and the Student stays at zero: this
  happened in a quick test on a CPU, with a constant output and an undefined rank correlation.
  The last layer therefore starts with a bias of 1.
- **Keras 2.** QKeras layers are Keras 2 layers. Set `TF_USE_LEGACY_KERAS=1` before importing
  TensorFlow, or the model will not build.
