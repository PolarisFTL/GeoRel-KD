# Checkpoint provenance and evaluation

Download the [eight student checkpoints](../README.md#student-checkpoints) from Google Drive or Baidu Netdisk (extraction code `tl12`). The table lists the filenames expected by the evaluation scripts. Each MS-AWD checkpoint covers one band across all nine weather conditions.

## What the release reproduces

The public code follows the submitted method. All three training paths build their
references exclusively from training crops. They exclude the query's source, use
original box area thresholds of 32² and 96² pixels, shortlist 50 CLS neighbors per
other class and rerank by the fused descriptor. Rows without the required quota are
masked. The four negatives exchange local descriptors within pairs. The unchanged
positive is the teacher query. The five-way KL is averaged over valid instances
globally. RADA uses temperature 0.07 and the fixed calibrated coefficient
0.031679256823525084, rounded to 0.031679 in the manuscript, with a three-epoch ramp.
The original calibration mini-batch and gradient target are not redistributed.

The reference training schedule uses the paper's epoch counts and global batches.
Learning rates, optimizer warmup and the random seed are explicit reconstruction
settings. The MS-AWD short stage uses detector and projector rates of 0.00002 and
0.00004. Its 500-step optimizer warmup follows the saved model configuration.
An accompanying training note gives 100 steps. The exact historical optimizer
trajectory is unresolved. At 299 images and batch size 32 the 10-epoch short stage
has only 100 iterations, so this setting keeps it inside optimizer warmup.
The RADA coefficient ramp is independent of the optimizer warmup.

## Archived detectors

The archived checkpoints are provided for evaluation. Their metrics alone do not
establish that the published training algorithm produced them.

- **CAD-ADD.** The archived training run started from an earlier detector.
  Its negative features came directly from donor rows, without local exchange.
  Some rows also lacked the two-per-class balance. Its epoch 8 snapshot was
  selected on the mean of five test splits.
- **HazyDet.** The archived final model used an additional ten-epoch adaptation
  mixing 400 real training images with a synthetic subset. Relational supervision
  applied to synthetic samples. A reconstruction of the historical data join
  found overlapping numeric image IDs across domains. This is a training-data
  risk. The public HazyDet path uses the 8,000 paired synthetic training views only.
- **MS-AWD.** The archived runs started from earlier per-band students. They
  reused donor descriptors without local exchange and selected epochs on clear
  test AP, including epoch zero. In band order RGB, Blue, Green, Red, Red Edge,
  NIR the selected epochs were 6, 4, 3, 8, 0 and 7. The Red Edge checkpoint
  therefore predates the short distillation stage.

Test-based selection can bias CAD-ADD and MS-AWD estimates. For independent
comparisons, retrain under the stated protocol, freeze selection on validation
data and evaluate held-out test splits once. The current trainer saves EMA weights
without using test labels for selection.

## Export conventions

The default evaluator keeps the native 300 predictions at full precision. The
COCO evaluator uses maxDets [1, 10, 100]. Report the arithmetic mean of split APs
without weighting by image count. CAD-ADD Mean4 excludes real-world images. Mean5
includes them. HazyDet averages the two splits. MS-AWD averages nine weather
conditions within each band, then averages the six band means.

Use `--archive-format` only for comparisons to the archived export path.

- CAD-ADD and HazyDet used batch size one in FP32. The exporter had a 0.001
  score cutoff and rounded corner coordinates to one decimal and scores to four
  decimals. The saved evaluation logs contain 300 predictions per image on average.
  The archived tables average split scores recorded to two decimal percentage points.
- MS-AWD used 512-pixel images in batches of 16 with CUDA FP16 autocast,
  excluded non-positive-area boxes, and recorded per-split AP fractions to four decimals.
  Use the same 512-pixel image and annotation pairs in this mode.

The code has been checked on CPU with eight strict student loads and synthetic
integration examples. These checks establish software compatibility. They do
not establish matched full-dataset accuracy or GPU training equivalence.
