# Stage 1: Data and task

Part 1 of the pipeline (specific to the application). In the paper: Appendix A.1; sections "Data sets" and "Preprocessing".

## Purpose

Turn the detector readout into fixed-size, normalized images and split them into the samples that
the later stages need. For anomaly detection these are a **nominal** sample (what the detector
normally sees), optionally a small labeled **outlier** sample for outlier exposure (OE), and
held-out samples of every class for evaluation.

The example generates toy images instead of reading a detector:

| Class | Content | Role | Role of the same kind in the paper |
|---|---|---|---|
| background | 1–4 straight through-going tracks, isolated noise hits | nominal class | cosmic-ray activity |
| shower | 1–3 tracks plus a cone of 8–80 scattered hits | OE (half) and main benchmark (other half) | ν<sub>e</sub> CC interactions |
| vertex | 1–3 tracks plus 2–4 short, heavily ionizing prongs from one point | anomaly never shown in training | ν<sub>μ</sub> NC interactions |

![Example images](img/examples.png)

## Inputs

None. Settings are under `data:` in `config.yaml`.

## Outputs

In `output/data/`:

| File | Shape, type | Content |
|---|---|---|
| `X_<split>.npy` | `(N, 64, 64, 1)` float32 in [0, 1] | normalized images |
| `adc_<split>.npy` | `(N,)` float32 | sum of the raw pixel values of each image (the baseline score) |
| `norm.json` | | normalization constant `q99`, number of images per split |
| `examples.png` | | four images of each class |

Splits:

| Split | Images | From | Used for |
|---|---|---|---|
| `train` | 27,200 | background (68%) | Teacher and Student training |
| `val` | 4,800 | background (12%) | checkpoint selection |
| `test` | 8,000 | background (20%) | thresholds and background acceptance |
| `oe_train` | 4,250 | shower, OE half | outlier exposure, Student training |
| `oe_val` | 750 | shower, OE half | checkpoint selection |
| `shower_eval` | 5,000 | shower, held-out half | evaluation |
| `vertex_eval` | 5,000 | vertex | evaluation |

Preparation steps, in order:

1. **Threshold.** Raw pixel values below `pixel_threshold` (50) are set to zero.
2. **Activity filter.** Images with fewer than `min_hits` (20) non-zero pixels are dropped.
3. **Normalization.** `x = min[ln(1 + q) / q99, 1]`, where `q99` is the 99th percentile of
   `ln(1 + q)` over the non-zero pixels of the background training images. The logarithm compresses
   the range between faint and dense deposits.

## Run

    python scripts/01_make_data.py

About 15 seconds on one CPU core. The images are generated from the seed in `config.yaml` and are
the same on every run.

## Check

- Look at `output/data/examples.png`. The classes must be distinguishable by eye in the normalized
  images; if they are not, no network downstream will repair it.
- The script prints the median number of non-zero pixels and the median raw sum per split. In our
  run: 224 non-zero pixels (5.5%) for background, 233 (5.7%) for showers, 245 (6.0%) for vertices;
  median raw sum 4.3 × 10⁴, 4.4 × 10⁴ and 6.7 × 10⁴. The showers therefore carry almost no extra
  charge, so a selection on the total charge cannot find them. The vertices do carry more.
- `q99` was 6.17.

## Adapt

- Replace `make_images()` in `firefly/toy_data.py` by a loader for your data that returns raw
  images `(N, H, W)`. Keep `build_dataset()`: it does the splits, the normalization and the file
  names that the later stages read.
- **Image size.** This is the choice with the largest effect downstream. The streaming firmware
  reads the image pixel by pixel, and its latency grows with the number of pixels (about three
  clock cycles per pixel in the paper's designs). Window and pool the readout to the smallest image
  that keeps the features separating your signal. The paper pools a 256 × 512 window of the
  MicroBooNE collection plane to 64 × 64.
- **Outlier sample.** OE needs a labeled sample that is out of distribution. It sharpens the
  response to anomalies of that kind. Split it before training, so that evaluation uses images the
  networks have never seen.
- **A second anomaly class.** Keep at least one kind of anomaly out of training entirely. The
  efficiency for the OE class is not a test of model independence.

## Pitfalls

- Computing `q99` on all samples leaks information from the anomalies into the normalization. Use
  the nominal training images only.
- In a real detector, the window containing the signal is not known in advance. The paper places
  the signal window using simulation truth and lists this as a limitation; a trigger has to tile
  the readout.
- Coarse pooling and a pixel threshold suit signals with large deposits. They can erase
  low-energy signals completely.
