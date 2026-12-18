# Stage 3: Knowledge distillation

Part 2 of the pipeline (common procedure, tuned settings). In the paper: Appendix A.3; section
"Training with outlier exposure and knowledge distillation".

## Purpose

Compress the Teacher into a network small enough for the FPGA. The Student does not reconstruct
the image. It is trained to regress the Teacher's score directly from the input, so that a
threshold on the Student output selects the same images as a threshold on the Teacher score.

## Procedure

Implemented in `firefly/distill.py`. The Teacher is frozen.

| Element | What is done | Why |
|---|---|---|
| Target | `y = ln(1 + y_scale · s_T)`, `y_scale` = 100 | compresses the long tail of the Teacher score |
| Batches | 1024 images, of which `oe_frac` = 25% are outlier-exposure images | the Student also has to learn the Teacher response to anomalous inputs |
| Augmentation | flips along both axes (probability 0.5 each); with probability `overlay_p` = 0.3 a second image of the batch is added in raw charge and the sum renormalized | covers more of the input space than the training images alone; the overlay mimics pile-up |
| Online Teacher | the Teacher is evaluated on the augmented images to give their targets | the Student learns the Teacher *function*, not a fixed set of labels |
| Loss | mean absolute error, weighted per image by `(y / ⟨y⟩)^tail_gamma`, `tail_gamma` = 0.5 | more weight on the high-score tail, which sets the selection |
| Schedule | Adam, learning rate 3 × 10⁻³ decaying to 1% along a cosine over all epochs | |
| Checkpoint | after each epoch, the Spearman rank correlation between Student and Teacher on the background validation set and on the outlier validation set; the epoch with the highest mean is kept | a threshold depends only on the ordering of the scores |

## Inputs

`output/data/X_{train,oe_train,val,oe_val}.npy`, `output/teacher/teacher.h5`,
`output/teacher/y_{val,oe_val}.npy`. Settings under `distill:` and `student:` in `config.yaml`.

## Outputs

In `output/student/`:

| File | Content |
|---|---|
| `best_student.h5` | weights of the selected checkpoint (weights only; build the model with `firefly.students.load_student`) |
| `history.csv` | per-epoch loss and the two rank correlations |
| `s_<split>.npy` | Student output on the three evaluation sets, `(N,)` float32 |
| `summary.json` | parameter counts, selected epoch, correlations and overlap with the Teacher |

## Run

    python scripts/03_distill.py

About 4 minutes on one GPU (300 epochs of 35 steps).

## Check

| Printed | Pass | Our run |
|---|---|---|
| rank correlation on the outlier validation set, last epochs | close to 1 and no longer rising | 0.98 |
| shower: Pearson r between Student output and target | above about 0.95 | 0.980 |
| shower: overlap with the Teacher selection at 1% | above about 95% | 98.7% |
| background: Pearson r, Spearman ρ | reported | 0.706, 0.360 |
| vertex: Pearson r, overlap at 1% | reported | 0.729, 72.5% |

The overlap is the most direct measure: of the images the Teacher selects at 1% background
acceptance, the fraction the Student also selects, with each threshold set on its own background
scores.

The selected epoch was 264 of 300. In the three full distillations run while writing this page
(from two Teacher trainings) the shower overlap was 96.7–99.1% and the shower correlation
0.96–0.98, while the background correlation ranged from 0.59 to 0.75. The background targets sit
in a narrow range, so their correlation is the lowest and the least stable; the paper sees the
same ordering (r = 0.87 for cosmic images against 0.95–0.96 for neutrino interactions).

The Student follows the Teacher closely for the class it saw during distillation and only loosely
for the vertex images, which were in neither training. Read the vertex efficiency of the Student
in the benchmark with that in mind: where the two disagree, the Student is not a compressed
Teacher.

## Adapt

See the table in [adapting.md](adapting.md#3-distillation-keep-the-procedure-tune-the-settings).
In short: keep the procedure; revisit `y_scale`, `oe_frac`, `tail_gamma` and the augmentations.
Use an augmentation only if it produces images your detector could have recorded.

## Pitfalls

- **Early stopping before the learning rate has decayed.** The rank correlation rises steeply at
  first and then slowly until the end of the cosine schedule. A patience of 50 epochs stopped our
  early trainings too soon. The example has no early stopping.
- **Selecting the checkpoint on the background validation loss only.** It does not constrain the
  high-score tail. Include anomalous images in the validation.
- **Fixed targets with augmentation.** If the images are augmented, the targets must be recomputed
  by the Teacher on the augmented images.
- **A Student that is better than the Teacher on some sample** has learned something else there.
  It is a warning, not a success.
