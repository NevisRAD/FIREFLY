# Stage 2: Large network (Teacher)

Part 1 of the pipeline (specific to the application). In the paper: Appendix A.2; sections "Teacher
and Student networks" and "Training with outlier exposure and knowledge distillation".

## Purpose

Train a network that assigns to every image the quantity the selection is based on. The Teacher
runs only offline, in floating point, and is not limited by the FPGA, so it can be as large as the
task needs.

In the example, as in the paper, the Teacher is a convolutional autoencoder with 59,375 parameters
(`firefly/teacher.py`). Four convolution and average-pooling stages reduce the 64 × 64 image to
4 × 4 × 40, a convolutional bottleneck compresses it to 4 × 4 × 4 (64 values), and four transposed
convolutions return an image of the input size. The anomaly score is the reconstruction error over
the non-zero pixels of the input,

    s_T(x) = mean over {p : x_p > 0} of (x_p − x̂_p)²

Restricting the mean to non-zero pixels keeps the score of these sparse images from being dominated
by the empty background. The Teacher is trained with outlier exposure:

    loss = ⟨s_T(x)⟩ over background  +  λ ⟨max(0, m − s_T(x′))⟩ over outliers

with λ = `oe_lambda` = 0.5 and margin m = `oe_margin` = 0.05. The second term penalizes the Teacher
when it reconstructs an outlier with an error below the margin, and vanishes above it. The score
is still defined by reconstruction quality, so images unlike the background can be flagged even if
they do not resemble the outlier sample.

## Inputs

`output/data/X_{train,val,oe_train,oe_val}.npy`. Settings under `teacher:` in `config.yaml`.

## Outputs

In `output/teacher/`:

| File | Content |
|---|---|
| `teacher.h5` | the full model in Keras 2 HDF5 format |
| `history.csv` | per-epoch training and validation losses |
| `s_<split>.npy` | Teacher score `s_T` of every image of every split, `(N,)` float32 |
| `y_<split>.npy` | Student target `ln(1 + y_scale · s_T)`, `(N,)` float32 |

## Run

    python scripts/02_train_teacher.py

About 1.5 minutes on one GPU (100 epochs of 53 steps; batches of 512 background and 128 outlier
images). The weights with the lowest validation loss are kept; training stops early if that loss
has not improved for `patience` (15) epochs.

## Check

The script prints three things. Values from our run are in the right column.

| Printed | Pass | Our run |
|---|---|---|
| fraction of OE training images above the margin | well above zero: the OE term has taken effect | 0.95 |
| shower: ROC AUC, efficiency at 1% background acceptance | far above the pixel-sum baseline (0.525, 0.2%) | 0.987, 95.7 ± 0.3% |
| vertex: ROC AUC, efficiency at 1% background acceptance | reported, not required | 0.943, 14.8 ± 0.5% |

The best epoch was 86 of 100. In an earlier run with the same settings the shower efficiency at 1%
was 95.9% and the vertex efficiency 12.9%: the main signal is stable, the unseen anomaly less so.

The vertex result is the instructive one. The Teacher ranks vertex images above background on
average (AUC 0.94), but at a tight working point it selects no more of them than the pixel sum
does (14.3%). An anomaly detector trained with OE is sensitive mainly to what resembles its
outlier sample. Measure this for your application; do not assume it.

## Adapt

- **Architecture.** Any network can be the Teacher: a convolutional network, an autoencoder, a
  transformer. The later stages use it only through two functions in `firefly/teacher.py`:
  `score_tf(teacher, x)`, which returns one number per image and is called inside the TensorFlow
  graph of the distillation, and `to_target(score, y_scale)`.
- **Task.** For classification, the Teacher output would be a vector of class probabilities and
  the Student target that vector (not tested here).
- **Without outlier exposure.** Set `oe_lambda: 0`. The score then relies on reconstruction quality
  alone. Compare both; the paper lists this comparison as future work.
- **Image size.** The encoder halves the image four times and the decoder doubles it four times,
  so height and width must be multiples of 16.
- **Margin.** `oe_margin` should sit a few times above the background reconstruction error
  (0.008 here). Too low and the OE term does nothing; too high and it fights the reconstruction.

## Pitfalls

- **Selecting the checkpoint on the background loss alone.** With this toy the OE term starts to
  act only after the background loss has reached a first plateau. In a test on a smaller sample, a
  checkpoint chosen on the background validation loss was taken before that, with no OE image above
  the margin and a shower efficiency of 14%; selecting on the full validation loss (both terms)
  gave 84% on the same sample. The example selects on the full validation loss.
  The paper selects on the cosmic validation loss, which worked there because the OE term had
  already settled.
- **Judging the Teacher by its training loss.** The loss says nothing about the separation. Always
  look at the efficiency at fixed background acceptance on held-out images.
- **The paper trains the Teacher jointly with a small auxiliary Student** (co-learning, following
  CICADA). That is part of the paper's history and is not needed: the Students used for the
  results are distilled afterwards from the frozen Teacher, which is what this example does.
- Models are saved as `.h5` so that environments with different TensorFlow versions can load them.
