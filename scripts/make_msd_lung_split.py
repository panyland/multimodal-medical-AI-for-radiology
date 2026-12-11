"""Write the fixed train/val/test split for MSD Task06 Lung to splits/msd_lung.json.

Splits are stratified by tumour volume (tertiles) so each one sees small, medium and
large tumours. Low-data subsets are nested: train_5[i] is the first half of train_10[i].

Usage:
    uv run python scripts/make_msd_lung_split.py [--root data/raw/Task06_Lung]
"""

import argparse
import json
from pathlib import Path

import nibabel as nib
import numpy as np

N_TEST, N_VAL = 20, 8
LOW_DATA_SIZES = (5, 10)
N_DRAWS = 3  # independent draws of each low-data subset
SEED = 0


def case_name(path: str) -> str:
    """'./imagesTr/lung_053.nii.gz' -> 'lung_053'."""
    return Path(path).name.removesuffix(".nii.gz")


def tumour_ml(label_path: Path) -> float:
    """Tumour volume in millilitres: voxel count x voxel volume (mm^3) / 1000."""
    lbl = nib.load(label_path)
    voxels = int((np.asanyarray(lbl.dataobj) > 0).sum())
    return voxels * float(np.prod(lbl.header.get_zooms()[:3])) / 1000.0


def stratified_order(cases: list[str], volumes: dict[str, float],
                     rng: np.random.Generator) -> list[str]:
    """Shuffle `cases` so that every prefix is balanced across tumour-volume tertiles.

    Sort by volume, cut into 3 equal bins, shuffle inside each bin, then interleave:
    small, medium, large, small, medium, large, ... Taking the first n of the result
    gives a random sample with ~n/3 cases from each bin.
    """
    by_volume = sorted(cases, key=lambda c: (volumes[c], c))
    bins = [list(b) for b in np.array_split(by_volume, 3)]
    for b in bins:
        rng.shuffle(b)
    order = []
    for i in range(max(len(b) for b in bins)):
        order += [b[i] for b in bins if i < len(b)]
    return order


def make_split(cases: list[str], volumes: dict[str, float]) -> dict:
    order = stratified_order(cases, volumes, np.random.default_rng(SEED))
    split = {
        "test": sorted(order[:N_TEST]),
        "val": sorted(order[N_TEST:N_TEST + N_VAL]),
        "train": sorted(order[N_TEST + N_VAL:]),
    }
    # Low-data subsets: one stratified reshuffle of train per draw; nested by taking prefixes.
    # Not sorted, so train_5[i] stays visibly the first half of train_10[i].
    for n in LOW_DATA_SIZES:
        split[f"train_{n}"] = []
    for draw in range(N_DRAWS):
        sub = stratified_order(split["train"], volumes, np.random.default_rng(SEED + 1 + draw))
        for n in LOW_DATA_SIZES:
            split[f"train_{n}"].append(sub[:n])
    return split


def check_and_report(split: dict, cases: list[str], volumes: dict[str, float]) -> None:
    """Assert the split is a partition with nested subsets, then print a summary."""
    test, val, train = set(split["test"]), set(split["val"]), set(split["train"])
    assert not (test & val or test & train or val & train), "splits overlap"
    assert test | val | train == set(cases), "splits do not cover all cases"
    assert not (set(split["unlabelled"]) & set(cases)), "unlabelled overlaps labelled"
    for draw in range(N_DRAWS):
        small, large = split["train_5"][draw], split["train_10"][draw]
        assert set(small) <= set(large) <= train, "low-data subsets not nested in train"

    def row(name: str, names: list[str]) -> None:
        v = np.array([volumes[c] for c in names])
        print(f"{name:12s} n={len(names):2d}  tumour mL: min {v.min():7.2f}  "
              f"median {np.median(v):7.2f}  max {v.max():7.2f}")

    for name in ("test", "val", "train"):
        row(name, split[name])
    for n in LOW_DATA_SIZES:
        for draw in range(N_DRAWS):
            row(f"train_{n}[{draw}]", split[f"train_{n}"][draw])
    print(f"unlabelled   n={len(split['unlabelled'])}  (imagesTs, no masks; MAE only)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/raw/Task06_Lung"))
    parser.add_argument("--out", type=Path, default=Path("splits/msd_lung.json"))
    args = parser.parse_args()

    meta = json.loads((args.root / "dataset.json").read_text())
    cases = sorted(case_name(t["image"]) for t in meta["training"])
    volumes = {c: tumour_ml(args.root / "labelsTr" / f"{c}.nii.gz") for c in cases}

    split = make_split(cases, volumes)
    split["unlabelled"] = sorted(case_name(p) for p in meta["test"])
    check_and_report(split, cases, volumes)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"seed": SEED, **split}, indent=2) + "\n")
    print(f"\nSaved {args.out}")


if __name__ == "__main__":
    main()
