"""MSD Task06 Lung datasets and DataLoaders, built from the fixed split file.

Two layers:
  PersistentDataset  deterministic preprocessing, computed once per case and cached on disk
  Dataset            (train only) random 96^3 crops on top, recomputed every epoch
"""

import json
from pathlib import Path

from monai.data import DataLoader, Dataset, PersistentDataset

from ctvlm.data.transforms import (
    BODY_HU,
    HU_WINDOW,
    TARGET_SPACING,
    get_crop_transforms,
    get_preprocess_transforms,
)

DATA_ROOT = Path("data/raw/Task06_Lung")
SPLIT_FILE = Path("splits/msd_lung.json")
# The cache is keyed by file path only, not by the transforms. Putting the preprocessing
# constants in the directory name means changing them starts a fresh cache instead of
# silently reusing stale volumes.
CACHE_DIR = Path("data/processed") / (
    f"msd_lung_sp{TARGET_SPACING[0]}_hu{HU_WINDOW[0]:.0f}_{HU_WINDOW[1]:.0f}_body{BODY_HU:.0f}"
)


def load_cases(split: str, draw: int | None = None, split_file: Path = SPLIT_FILE) -> list[str]:
    """Case names for a split. Low-data splits ('train_5', 'train_10') need a `draw` index."""
    cases = json.loads(split_file.read_text())[split]
    if isinstance(cases[0], list):  # low-data splits hold one list per draw
        if draw is None:
            raise ValueError(f"split '{split}' has {len(cases)} draws; pass draw=0..{len(cases) - 1}")
        return cases[draw]
    return cases


def make_items(cases: list[str], root: Path = DATA_ROOT) -> list[dict]:
    """One {'image': path, 'label': path} dict per case, the input format of the transforms."""
    return [
        {"image": str(root / "imagesTr" / f"{c}.nii.gz"),
         "label": str(root / "labelsTr" / f"{c}.nii.gz")}
        for c in cases
    ]


def get_preprocessed_dataset(cases: list[str], cache_dir: Path = CACHE_DIR) -> PersistentDataset:
    """Full preprocessed volumes: {'image': (1, X, Y, Z), 'label': (1, X, Y, Z)}, cached on disk."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    return PersistentDataset(
        data=make_items(cases),
        transform=get_preprocess_transforms(),
        cache_dir=cache_dir,
        # Keep the affine/spacing metadata in the cache (needed later to save predictions as
        # NIfTI). That requires full unpickling, which is fine for files we wrote ourselves.
        track_meta=True,
        weights_only=False,
    )


def get_train_loader(split: str = "train", draw: int | None = None, batch_volumes: int = 2,
                     num_samples: int = 2, num_workers: int = 4) -> DataLoader:
    """Batches of random crops: image and label (batch_volumes * num_samples, 1, 96, 96, 96)."""
    volumes = get_preprocessed_dataset(load_cases(split, draw))
    # Each item is a list of `num_samples` crop dicts; MONAI's DataLoader flattens these
    # lists, so one batch holds batch_volumes * num_samples patches.
    crops = Dataset(data=volumes, transform=get_crop_transforms(num_samples))
    return DataLoader(crops, batch_size=batch_volumes, shuffle=True, num_workers=num_workers)


def get_eval_loader(split: str = "val", num_workers: int = 4) -> DataLoader:
    """One full volume per batch, (1, 1, X, Y, Z); sizes differ between cases so no larger batches."""
    volumes = get_preprocessed_dataset(load_cases(split))
    return DataLoader(volumes, batch_size=1, shuffle=False, num_workers=num_workers)
