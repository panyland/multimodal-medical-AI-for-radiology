# Decisions

Short log of project choices. Newest at the bottom. Status: **decided** or **tentative**.

## 2026-11-26: Development workflow
**Status:** decided
Small reviewed steps (propose → approve → write → explain → verify → commit), documented in `CLAUDE.md`.

## 2026-11-26: Compute split
**Status:** decided
3D vision work (MAE pretraining, segmentation) runs locally on the GTX 1070 (no session limits, 12 CPU cores). VLM training runs on a rented GPU (RunPod/Vast.ai, budget ~$20–50) or Kaggle.

## 2026-11-26: Datasets
**Status:** tentative
- Segmentation benchmark: an MSD task (e.g. Task09 Spleen).
- Report generation: CT-RATE subset (3D chest CT + real reports), replacing MIMIC-CXR (2D) / M3D-Cap.
- MAE pretraining: mixed unlabeled CT pool (CT-RATE + MSD) so one encoder serves both branches.

## 2026-11-26: Architecture
**Status:** tentative
- MAE-pretrained 3D ViT encoder, used inside UNETR for segmentation; scratch UNETR as control.
- Small instruct LLM (1.5–3B, Qwen class) + MLP projector, LLaVA-style two-stage training.

## 2026-11-26: Chest-only domain
**Status:** decided
Supersedes the segmentation/pretraining parts of "Datasets" above.
- Segmentation benchmark: MSD Task06 Lung (lung tumours), replacing Task09 Spleen.
- MAE pretraining pool: chest CT only (CT-RATE subset + MSD Lung images).
- Report generation: CT-RATE (access granted), one reconstruction per scan, subset downloaded locally; only preprocessed data goes to cloud.
**Why:** one anatomical domain across all three phases, so the encoder that serves segmentation also serves report generation. Trade-off: lung tumours are small and hard, so low-data Dice will be lower and noisier than spleen would have been.

## 2026-11-26: Preprocessing and code layout
**Status:** decided
- Orientation RAS; resample to 1.5 mm isotropic (image bilinear, label nearest). A 96³ crop covers 14.4 cm; smallest MSD Lung tumour stays ~7 voxels wide.
- HU window [-1000, 1000] clipped and scaled to [0, 1]: keeps lung, soft tissue/tumour and bone, clips metal outliers (max seen: 20349).
- Crop to body bounding box (> -500 HU) to drop surrounding air.
- Training crops: 96³ via `RandCropByPosNegLabeld`, pos:neg = 1:1, because tumours are a median 0.011% of the volume.
- Importable code lives in an installable package `src/ctvlm/` (hatchling build); `scripts/` holds entry points.

## 2026-12-11: MSD Lung data split
**Status:** decided
- 63 labelled cases split 20 test / 8 val / 35 train, fixed in `splits/msd_lung.json` (seed 0, written by `scripts/make_msd_lung_split.py`). MSD's own `imagesTs` has no public masks, so the test set is carved from the labelled cases.
- Stratified by tumour-volume tertile: tumour size drives Dice, and 20 test cases is too few to trust a plain random draw.
- Low-data subsets `train_5` ⊂ `train_10` ⊂ `train`, 3 independent draws each, so the benchmark reports mean ± spread instead of one lucky or unlucky set of scans.
- MAE pretraining may use `train` and the 32 `unlabelled` cases, never `val` or `test`, even though it uses no labels.

## 2026-12-11: Data loading and caching
**Status:** decided
- Preprocessed volumes are cached on disk with MONAI `PersistentDataset` in `data/processed/` (~150 MB per case). Only the random 96³ cropping runs each epoch. Chosen over an in-RAM cache because the machine has 15 GB RAM.
- The cache directory name contains the preprocessing constants (spacing, HU window, body threshold), because MONAI keys the cache by file path only; changing a constant starts a fresh cache.
- Default training batch: 2 volumes × 2 crops = 4 patches of 96³. A starting value, to be revisited once the model's memory use is known.

## 2026-12-11: Segmentation model and encoder size
**Status:** tentative (encoder size); decided (the rest)
- Segmentation model: MONAI `UNETR`, patch size 16³ (216 tokens per 96³ crop), 12 transformer layers. MONAI's matching `MaskedAutoEncoderViT` will be used for pretraining so encoder weights transfer directly.
- Encoder size: ViT-Small (width 384, 6 heads, 22.9 M parameters) over ViT-Base (width 768, 12 heads, 88.4 M). **Why:** the pretraining pool is small and fine-tuning uses 5–10 scans, so a smaller encoder is less likely to memorise; MAE pretraining on the GTX 1070 should also be several times cheaper (not yet measured). Trade-off: narrower tokens for the language model. Tentative: revisit if the CT-RATE subset is large and pretraining is fast. Both sizes are defined in `src/ctvlm/models/unetr.py`.
- Loss: Dice + cross-entropy (`DiceCELoss`), Dice on the tumour channel only and computed over the whole batch, since half the patches contain no tumour.
- Batch size confirmed: 4 patches of 96³ uses 5.3 GB (Small) or 6.4 GB (Base) of the 1070's 8 GB, at about 1.1–1.2 s per training step.
- Overfitting one batch needs lr 1e-3 and ~400 steps: the loss plateaus near 1.0 for ~125 steps (model predicts all background) before the tumour emerges. Final loss 0.027, Dice 0.996.

## 2026-12-12: CT-RATE subset
**Status:** decided
- Training subset: the first 1,000 chest scans of the CT-RATE training set (825 patients, 197 GB raw). Used for MAE pretraining and for training the report generator.
- Report test set: the first 100 chest scans of CT-RATE's official validation set (86 patients, 20 GB raw), never used in pretraining or training. **Why:** these are separate patients by construction, and published work reports on the same validation set.
- Files come from `train_fixed` / `valid_fixed` (CT-RATE v2): HU correction already applied and spacing stored in the NIfTI header, so no slope/intercept fix from the metadata table is needed.
- One reconstruction per scan: the lowest-numbered one that is not in `no_chest_*.txt` (the lists of brain scans). Reconstructions of one scan share anatomy and report, so more of them would add disk use but little information.
- Any further split of CT-RATE is made by patient, not by scan: 2,638 of the 20,000 training patients have more than one scan, and repeat scans of a patient are near-duplicates.
- Licence CC-BY-NC-SA 4.0 with no redistribution: scans, slices and report text stay out of the repository, and preprocessed data uploaded for cloud training must stay private.
- Written by `scripts/download_ct_rate.py` into `data/raw/CT-RATE/`.

## 2026-12-17: CT-RATE preprocessing and storage
**Status:** decided
- Same deterministic steps as MSD Lung (`get_preprocess_transforms`), run ahead of time by `scripts/preprocess_ct_rate.py`, because decoding and resampling raw scans (up to 1024×1024 per slice) is too slow to repeat every epoch.
- One float16 `.npy` per scan, (X, Y, Z) in RAS order, 9–54 MB each (24.3 GB for the 1,000 training scans). **Why:** half the size of float32, which also shortens the cloud upload; the rounding error is at most ~0.5 HU. Uncompressed `.npy` can be memory-mapped, so a 96³ crop does not load the whole volume.
- The affine is not stored: pretraining and report generation do not need it, and the raw files still have it.
- Raw scans are kept after preprocessing, as disk space allows.
- One scan at a time by default: a 1024×1024×365 scan peaks at ~6 GB of the machine's 15 GB RAM.
