# Weakly Supervised Traffic Accident Detection (3D CNN + Multiple-Instance Learning)

A weakly supervised 3D CNN for detecting traffic accidents in dashcam videos on the
**CCD (Car Crash Dataset)**. Each video is treated as a *bag* of overlapping clips, and the
video score is the mean of the top-k clip scores. Training uses **video-level labels only**;
frame-level annotations are used for evaluation only.

## Method
- **Input:** 32-frame clips, 96x96 resolution, stride 6
- **Model:** 3D CNN producing a per-clip accident score
- **Weak supervision (MIL):** video score = mean of top-k clip scores (k = 2); loss on the video label only
- **Split:** 80% / 20% video-level stratified split. A small slice of the 80% is used for early
  stopping (`INNER_VAL_FRAC`), so the 20% hold-out is never used to choose epochs or thresholds
- **Seeds:** results reported as mean +- std over multiple seeds

## What the script produces
- **Metrics:** accuracy, precision, recall, F1, ROC-AUC, PR-AUC, bootstrap 95% confidence
  intervals, frame-level AUC
- **Figures:** inference grid, sample frames, pipeline diagram, training curves, ROC curve and
  confusion matrix, PR curve, score histogram, localization plots
- **Efficiency:** inference time per clip, FPS, FLOPs/MACs, GPU memory, parameters, model size,
  CPU latency, preprocessing time
- **Data audit:** class counts, clips per video, annotation sanity check, metadata-shortcut test,
  near-duplicate check (including duplicates across train and hold-out)

## Requirements
- Python 3.9+
- A GPU is strongly recommended (tested on a Colab T4)

```bash
pip install -r requirements.txt
```

## Usage

### Google Colab (recommended)
1. Set the runtime to GPU: *Runtime > Change runtime type > T4 GPU*.
2. Upload `cnnMIL.ipynb` to Colab.
3. Run in a cell:
   ```python
   %run /content/cnnMIL.ipynb
   ```
   Use `%run` (not `!python`) so Google Drive can be mounted and results survive disconnects.
   If Colab disconnects, run the same cell again; finished seeds are skipped.

### Local machine
```bash
python cnnMIL.ipynb
```

The script downloads the dataset automatically (via `gdown`), trains the model for every seed,
evaluates it, and saves everything to a results folder. At the end it creates
`accident_results_bundle_full.zip` containing all tables, figures and the summary report.

## Configuration
All settings are at the top of `run_all_paper_experiments.py`:

| Setting | Default | Meaning |
|---|---|---|
| `SEEDS` | `[0, 1, 2]` | Random seeds (results are averaged) |
| `TRAIN_FRAC` | `0.80` | Fraction of videos used for training |
| `INNER_VAL_FRAC` | `0.10` | Slice of the training set used for early stopping |
| `CLIP_LEN`, `SIZE`, `STRIDE` | `32, 96, 6` | Clip length, frame size, clip stride |
| `POOLING`, `TOPK` | `"topk", 2` | MIL pooling mode and k |
| `BATCH_SIZE`, `EPOCHS`, `LR` | `4, 100, 1e-3` | Training settings |
| `EXTERNAL_DIR` | `None` | Optional folder with `accident/` and `normal/` videos for an extra check |

## Dataset
Experiments use the Car Crash Dataset (CCD) with `Crash-1500` accident videos, `Normal` videos
and frame-level annotations in `Crash-1500.txt`. Please cite the original CCD authors
and follow the dataset's license and terms of use.

## Citation
Paper Under Review
