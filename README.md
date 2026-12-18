# 3D Multimodal Medical AI for Chest CT

A self-supervised 3D CT encoder, tested on low-data tumour segmentation and then connected to a language model to draft radiology reports.

The project targets two bottlenecks in medical imaging AI:

- **Annotation cost.** Voxel-level labels need a radiologist's time, so labelled scans are scarce while unlabelled scans are plentiful.
- **Report writing.** Most medical models output a label or a mask; clinical work runs on free-text reports.

> **Status: work in progress.** The data pipeline is in place. No model has been trained yet, so there are no results to report. See [Status](#status).

This is a research and learning project. Nothing here is a medical device or suitable for clinical use.

## Approach

```
                 Unlabelled chest CT (CT-RATE subset + MSD Lung)
                                    │
                                    ▼
               ┌──────────────────────────────────────────┐
               │ Phase 1: self-supervised pretraining     │
               │ 3D masked autoencoder on a ViT encoder   │
               └────────────────────┬─────────────────────┘
                                    │ pretrained encoder
               ┌────────────────────┴─────────────────────┐
               ▼                                          ▼
┌──────────────────────────────┐          ┌──────────────────────────────┐
│ Phase 2: low-data            │          │ Phase 3: report generation   │
│ segmentation benchmark       │          │ encoder → MLP projector →    │
│ UNETR, pretrained vs scratch │          │ small LLM (LoRA)             │
│ 5 / 10 / 35 labelled scans   │          │ trained on CT-RATE reports   │
│ metric: Dice                 │          │ metric: RadGraph F1          │
└──────────────────────────────┘          └──────────────────────────────┘
```

**Phase 1: self-supervised pretraining.** Each CT volume is cut into 3D patches, 75% of them are hidden, and a Vision Transformer encoder with a light decoder learns to reconstruct the missing voxels (masked autoencoder, MSE loss on the masked patches). No labels are used.

**Phase 2: low-data segmentation benchmark.** The pretrained encoder is placed inside a UNETR and fine-tuned to segment lung tumours from only 5 or 10 labelled scans. The control is the same UNETR trained from scratch on the same scans. Both are compared against training on all 35 training scans. The question is how much of the gap to "full data" pretraining closes.

**Phase 3: report generation.** The same encoder turns a CT volume into a sequence of visual tokens. A small MLP projects them into the embedding space of a 1.5–3B instruction-tuned LLM, trained LLaVA-style in two stages: projector alignment first, then LoRA fine-tuning of the LLM on real radiology reports.

**Evaluation of reports.** Word-overlap metrics such as BLEU and ROUGE reward phrasing, not clinical correctness. The primary metric is RadGraph F1, which extracts clinical entities and relations (finding, anatomical site, presence or absence) from the generated and reference reports and scores their overlap. BLEU-4 and ROUGE-L are reported alongside for comparison.

The whole project stays in one anatomical domain, the chest, so the encoder that is tested on segmentation is the same one that feeds the report generator.

## Data

| Dataset | Used for | Contents |
|---|---|---|
| [MSD Task06 Lung](http://medicaldecathlon.com/) | Segmentation benchmark, pretraining | 63 chest CTs with lung-tumour masks, 32 without. CC-BY-SA 4.0. |
| [CT-RATE](https://huggingface.co/datasets/ibrahimhamamci/CT-RATE) | Pretraining, report generation | Chest CTs paired with radiology reports. Access is gated; a subset is used. |

No data is stored in this repository.

### Preprocessing

Every scan goes through the same deterministic steps (`src/ctvlm/data/transforms.py`):

1. Reorient to RAS.
2. Resample to 1.5 mm isotropic voxels (bilinear for images, nearest-neighbour for masks).
3. Clip intensities to [-1000, 1000] HU and scale to [0, 1].
4. Crop to the body bounding box to drop the surrounding air.

Training then draws random 96³ patches (14.4 cm across), half centred on tumour and half elsewhere. The balancing matters: tumours take up a median of 0.011% of a scan.

Preprocessed volumes are cached on disk, so only the random cropping runs each epoch.

### Split

MSD publishes no masks for its test images, so the 63 labelled cases are split into 35 train / 8 validation / 20 test, stratified by tumour volume. The split is fixed in [`splits/msd_lung.json`](splits/msd_lung.json).

The low-data subsets (5 and 10 scans) are each drawn three times, so results can be reported as a mean with spread instead of depending on one choice of scans. Validation and test cases are also excluded from self-supervised pretraining.

## Status

| Step | State |
|---|---|
| MSD Lung download and inspection | Done |
| Preprocessing transforms | Done |
| Fixed train / val / test split | Done |
| Cached datasets and DataLoaders | Done |
| UNETR model and overfit-one-batch check | Done |
| CT-RATE subset download and preprocessing | Done (1,000 train + 100 validation scans) |
| Phase 1: 3D MAE pretraining | Not started |
| Phase 2: segmentation benchmark | Not started |
| Phase 3: report generation and RadGraph evaluation | Not started |

## Getting started

Requires Python 3.10+ and [uv](https://docs.astral.sh/uv/). PyTorch is pinned to the CUDA 12.6 wheels.

```bash
uv sync

# Download and extract MSD Task06 Lung into data/raw/
uv run python scripts/download_msd_lung.py

# Per-case summary (shape, spacing, HU range, tumour size) and a plot of one case
uv run python scripts/inspect_msd_lung.py

# Run the preprocessing on one case; prints checks and saves an overlay figure
uv run python scripts/check_transforms.py

# Load batches from the train and validation loaders; builds the cache on first run
uv run python scripts/check_loaders.py

# Overfit UNETR on one batch; prints loss, Dice, parameters, GPU memory and speed
uv run python scripts/overfit_one_batch.py

# CT-RATE subset (gated: request access on Hugging Face, then `uv run hf auth login`)
uv run python scripts/download_ct_rate.py --split train --num-scans 1000
uv run python scripts/download_ct_rate.py --split valid --num-scans 100

# Preprocess the downloaded CT-RATE scans into one float16 .npy per scan
uv run python scripts/preprocess_ct_rate.py --split train
uv run python scripts/preprocess_ct_rate.py --split valid
```

Figures and other outputs are written to `outputs/`. The split file is already committed; `scripts/make_msd_lung_split.py` regenerates it identically.

## Repository layout

```
src/ctvlm/            Installable package
  data/
    transforms.py     Preprocessing and cropping pipelines
    msd_lung.py       Cached datasets and DataLoaders for MSD Lung
  models/
    unetr.py          UNETR with ViT-Small and ViT-Base encoder configurations
scripts/              Entry points: download, inspection, split, preprocessing, checks
splits/               Fixed data splits (committed)
DECISIONS.md          Log of design choices and the reasoning behind them
```

Not tracked in git: `data/` (raw and preprocessed scans), `outputs/`, and model checkpoints.

## Compute

- **Local, GTX 1070 (8 GB):** preprocessing, MAE pretraining and segmentation. This shapes several choices, such as 96³ patches and 1.5 mm spacing.
- **Rented GPU or Kaggle:** training the vision-language model. Only preprocessed data is uploaded.

## Design decisions

Choices of dataset, architecture, preprocessing and tooling are logged with their reasoning in [`DECISIONS.md`](DECISIONS.md). Entries marked *tentative* (currently the model architecture) may still change.
