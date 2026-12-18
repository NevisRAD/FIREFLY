# Adapting the pipeline to a new detector or task

The pipeline has two parts. Part 1 (data, task, Teacher) is yours to write. Part 2 (distillation,
Student, firmware, benchmark) is meant to be reused with tuned settings. Work through the list in
order and repeat the Check of each stage page before moving on.

## 1. Data and task (replace)

- [ ] Write a loader that returns raw images of shape `(N, H, W)` for the nominal class and, if you
      use outlier exposure, for one labeled anomaly sample. Replace `make_images()` in
      `firefly/toy_data.py`; keep `build_dataset()` so that the splits and file names stay the same.
- [ ] Choose the image size from the latency you can afford, not only from the physics. The
      streaming firmware needs about three clock cycles per input pixel
      ([Stage 5](05_firmware.md)), so a 64×64 image takes about 13,000 cycles.
- [ ] Choose the pooling and the pixel threshold so that the features that distinguish your signal
      survive. Look at example images of every class before training anything.
- [ ] Keep an anomaly sample that is used nowhere in training. It is the only test of whether the
      score responds to something it was not shown.
- [ ] Fix the normalization on the nominal training images only and store its constants with the
      data (`norm.json`).

If your images are not single-channel `H × W`, the Teacher, the Student input and the hls4ml input
type must change together. The docs do not cover this case.

## 2. Teacher (replace or keep)

- [ ] Any architecture is allowed. The later stages need only two things from it, both in
      `firefly/teacher.py`: `score_tf(teacher, x)`, one number per image computed inside TensorFlow
      (it is called on augmented images during distillation), and `to_target(score)`, the
      transformation that gives the Student target.
- [ ] If the Teacher is not differentiable TensorFlow code (for example a model in another
      framework), turn off the augmentation in `firefly/distill.py` and train the Student on stored
      targets. Expect a less faithful Student.
- [ ] Check the Teacher on held-out data against a simple baseline (here: the pixel sum) before
      distilling it. The Student cannot be better than its Teacher by design.

## 3. Distillation (keep the procedure, tune the settings)

Settings in `config.yaml` under `distill:` that depend on the application:

| Setting | What to look at |
|---|---|
| `y_scale` | The target `ln(1 + y_scale · s)` should spread the bulk and the tail of the score over a range of order one. Plot its histogram. |
| `oe_frac` | Fraction of outlier images per batch. Without them the Student never sees the high-score region. |
| `tail_gamma` | Larger values weight the high-score tail more. Raise it if the Student saturates below the Teacher for anomalies. |
| `overlay_p` | Only meaningful if summing two images in raw charge gives a valid image of your detector. Set it to 0 otherwise. |
| flips | Only valid if your detector is symmetric under them. Remove the call to `random_flip` otherwise. |
| `epochs` | No early stopping: the cosine schedule must run to its end. |

## 4. Student (keep the template, change the output for another task)

- [ ] Start from `width: 1.0`. Increase it only if the Check of the distillation fails after tuning.
- [ ] If your image is not 64×64, check that four 2×2 poolings still leave a feature map of a few
      pixels; add or remove a stage in `BASE_FILTERS` otherwise.
- [ ] For classification, replace the last two layers by `Dense(n_classes)` and a softmax, use the
      Teacher's class probabilities as targets and a cross-entropy or Kullback–Leibler loss, and
      select the checkpoint on validation accuracy or agreement with the Teacher. **This is not
      implemented or tested here.**

## 5. Firmware (keep)

- [ ] Run `scripts/04_convert_hls.py` unchanged first. Look at the reuse factors it prints and at
      the agreement with QKeras.
- [ ] If the image size or the number of stages changed, revisit the reuse factors: a layer that
      still sees a quarter of the input pixels must not have a large reuse factor.
- [ ] For another FPGA, change `part` (and `board`) in `config.yaml`.

## 6. Benchmark (keep, extend)

- [ ] Replace the signal names in `scripts/05_benchmark.py` (`CLASS`, `SIGNALS`) by yours.
- [ ] Add the baseline that your experiment would use without machine learning.
- [ ] Report efficiency at a fixed background acceptance that corresponds to a data rate you can
      afford, and say how many background images define that threshold.
