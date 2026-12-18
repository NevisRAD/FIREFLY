# Stage 5: Firmware generation and deployment

Part 2 of the pipeline (independent of the application). In the paper: Appendix A.5; section
"FPGA implementation".

## Purpose

Turn the trained Student into firmware and confirm, before any synthesis, that the firmware
computes the same numbers as the software model. The stage has two halves:

1. **Conversion and C simulation** (this page, run by the example). hls4ml writes the network as
   C++ for high-level synthesis and compiles a bit-accurate simulation of it with `g++`. No FPGA
   tools are needed.
2. **Synthesis, linking and running on the card** ([`fpga/README.md`](../fpga/README.md), not run
   by the example). Needs Vitis and an Alveo card.

## Configuration

Implemented in `firefly/hls.py`. The image is streamed pixel by pixel (`io_type="io_stream"`).

**Reuse factor and strategy** (`hls.reuse` in `config.yaml`). The reuse factor is the number of
multiplications that share one multiplier.

| Scheme | conv1 | conv2 | conv3, conv4, dense | Used for |
|---|---|---|---|---|
| `mix8c2` | 1, Latency | 1, Latency | 8, Resource | Student-S (`width` 1.0) |
| `mix8c2r4` | 1, Latency | 4, Resource | 8, Resource | Student-L (`width` 1.5) |
| `rf1` | 1 | 1 | 1 | reference without sharing |

The first convolution sees every input pixel and has to keep pace with the input stream, so it
gets one multiplier per multiplication. Later layers see at most a sixteenth of the pixels and can
share. hls4ml replaces a reuse factor that does not divide the number of multiplications by the
nearest valid one and prints a warning (8 becomes 9 for conv3).

**Precision.** hls4ml reads the weight and activation types from the QKeras quantizers and infers
the widths of the convolution and dense results. The following are set by hand
(`hls.wide_results: true`; the input type always):

| What | Type | Why |
|---|---|---|
| Input | `ufixed<16,1>` | images are normalized to [0, 1] |
| Pooling results and accumulators | `ufixed<22,6,RND,SAT>`, accumulator `ufixed<32,14>` | an average needs extra fractional bits; with the 16-bit type of the preceding activation every pooling truncates |
| Output | `fixed<26,10,RND,SAT>` | |
| Parameters of `BatchNormalization` and the final `Dense` | 16 bits, with only as many integer bits as the values need | they have no QKeras quantizer; the default type wastes bits on the integer part |

## Inputs

`output/student/best_student.h5`, `output/data/X_{test,shower_eval,vertex_eval}.npy`. Settings
under `hls:` in `config.yaml`.

## Outputs

In `output/hls/`:

| File | Content |
|---|---|
| `project/` | the HLS project: `firmware/` (C++ and weights), build scripts, and `tb_data/` with the simulated images and outputs as test vectors |
| `hls4ml_config.json` | the hls4ml configuration that was used |
| `precisions.json` | result type of every layer after hls4ml's inference |
| `csim.npz` | `keras_<kind>` and `hls_<kind>`: QKeras and C-simulation outputs for the first `n_csim` (500) images of each evaluation set |
| `agreement.json` | the comparison below |

## Run

    python scripts/04_convert_hls.py

About 25 seconds: 5 seconds to compile the simulation and a few milliseconds per image to run it.

## Check

The script prints, per evaluation set, the largest absolute difference and the mean difference
between the C simulation and the QKeras Student.

| Sample | Images | max \|HLS − QKeras\| | Mean difference |
|---|---|---|---|
| Background | 500 | 0.0101 | −0.0005 |
| Shower | 500 | 0.0168 | −0.0008 |
| Vertex | 500 | 0.0137 | −0.0006 |

**Pass:** the differences are small compared with the spread of the Student output (2.5 over all
images here, 0.11 for background alone), and no selection decision changes
([Stage 6](06_benchmarking.md) counts them: 0 of 1,500). For comparison, the paper reports a mean
offset of about 0.002 and a largest difference of 0.008 between the FPGA and the software Student.

If the check fails, find the layer responsible before changing anything else: set `"Trace": True`
for every layer in the hls4ml configuration, call `hls_model.trace(X)`, and compare each layer
output with the Keras output of the same layer.

![HLS C simulation against QKeras](img/fig_hls_agreement.png)

## What the precision settings do

Measured during development on a briefly trained test Student (spread of its output 0.07), on
the same 1,500 images for every row:

| Configuration | max \|HLS − QKeras\| | Mean difference |
|---|---|---|
| everything inferred by hls4ml | 0.0063 | −0.0010 |
| + wider pooling results and output | 0.0049 | −0.0006 |
| + fitted types for the unquantized parameters | 0.0050 | +0.0015 |
| + wider pooling accumulators (the default here) | 0.0018 | −0.0001 |

The third row is worse on average than the second. A layer-by-layer trace showed why: the global
average and global max pooling were still computed in a 16-bit accumulator and came out low by
about 0.7 and 0.4 of the last bit, which the truncated weights of the last layer had partly
cancelled. Fixing one source of error exposed the other. The trace, not the final number, is what
located it.

## Adapt

- **Another FPGA.** Change `part` (and `board`) in `config.yaml`.
- **Fewer resources.** Raise the reuse factors of the late layers, or narrow the types by hand,
  starting from `precisions.json`. Repeat the check after every change. The inferred result types
  are wide (up to 60 bits) because they are sized so that nothing overflows; the paper's designs
  use hand-chosen widths of 20 to 28 bits for layer outputs.
- **Running on a card.** Follow [`fpga/README.md`](../fpga/README.md).

## Pitfalls

- **hls4ml chooses the wrong parser.** hls4ml 1.3 decides between its Keras 2 and Keras 3 parsers
  from the version of the installed `keras` package. With TensorFlow 2.16 or later that package is
  Keras 3 even when `TF_USE_LEGACY_KERAS=1`, and a QKeras model then fails with
  `AttributeError: 'Node' object has no attribute 'arguments'`. `firefly.hls.keras2_parser()` is a
  context manager that makes hls4ml take the Keras 2 path; `make_config` and `convert` use it.
- **Truncation bias.** Results narrower than the values they hold truncate towards minus infinity,
  and the errors add up to an output that is systematically low. Use wider accumulators and
  rounding for the layers that average.
- **A reuse factor on a layer with many pixels** makes that layer the bottleneck and lengthens the
  initiation interval of the whole network. Keep the first one or two convolutions at reuse
  factor 1 (or 4 for the second).
- **Rounding on the first convolution** can prevent it from keeping pace with the input; the
  paper's designs keep a truncating type there.
- **The C simulation is not a latency measurement.** It is a bit-accurate emulation and runs at
  milliseconds per image on a CPU. Latency comes from the synthesis report
  ([Stage 6](06_benchmarking.md)).
