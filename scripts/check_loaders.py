"""Visibly check the MSD Lung DataLoaders: split sizes, batch shapes, and the disk cache.

Usage:
    uv run python scripts/check_loaders.py
"""

import time

from monai.utils import set_determinism

from ctvlm.data.msd_lung import CACHE_DIR, get_eval_loader, get_train_loader, load_cases


def main() -> None:
    set_determinism(seed=0)

    for split in ("train", "val", "test"):
        print(f"{split:6s} {len(load_cases(split)):2d} cases")
    print(f"train_5 draw 0: {load_cases('train_5', draw=0)}")
    print(f"cache dir: {CACHE_DIR}\n")

    # Two passes over the 5-scan set. Pass 1 preprocesses any case not yet cached;
    # pass 2 only reads the cache and crops.
    loader = get_train_loader("train_5", draw=0)
    for epoch in (1, 2):
        start = time.perf_counter()
        for i, batch in enumerate(loader):
            img, lbl = batch["image"], batch["label"]
            with_tumour = int((lbl.flatten(1) > 0).any(dim=1).sum())
            print(f"  pass {epoch} batch {i}: image {tuple(img.shape)} {img.dtype}  "
                  f"label {tuple(lbl.shape)}  range [{img.min():.2f}, {img.max():.2f}]  "
                  f"patches with tumour {with_tumour}/{len(lbl)}")
        print(f"pass {epoch}: {time.perf_counter() - start:.1f} s\n")

    # num_workers=0 so only the one case we look at is preprocessed here.
    batch = next(iter(get_eval_loader("val", num_workers=0)))
    img, lbl = batch["image"], batch["label"]
    print(f"val batch: image {tuple(img.shape)}  label {tuple(lbl.shape)}  "
          f"tumour voxels {int((lbl > 0).sum())}  spacing {[round(float(s), 2) for s in img.pixdim[0]]}")


if __name__ == "__main__":
    main()
