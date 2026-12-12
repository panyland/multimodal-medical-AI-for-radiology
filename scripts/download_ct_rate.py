"""Download the CT-RATE tables and a few volumes, then print what each volume looks like.

Pilot for choosing the subset size: measures file size, download time, shape and spacing.
Needs a Hugging Face login with access to the gated dataset (`uv run hf auth login`).

Usage:
    uv run python scripts/download_ct_rate.py [--root data/raw/CT-RATE] [--num-scans 5]
"""

import argparse
import csv
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # write PNGs without needing a display
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
from huggingface_hub import hf_hub_download

REPO = "ibrahimhamamci/CT-RATE"
VOLUME_DIR = "dataset/train_fixed"  # v2: HU correction applied, spacing in the NIfTI header
REPORTS = "dataset/radiology_text_reports/train_reports.csv"
TABLES = [
    REPORTS,
    "dataset/metadata/train_metadata.csv",
    "dataset/multi_abnormality_labels/train_predicted_labels.csv",
    "dataset/metadata/no_chest_train.txt",  # series that are brain scans, to be skipped
]
LUNG_WINDOW = (-1350, 150)  # HU display window (level -600, width 1500)


def fetch(repo_path: str, root: Path) -> Path:
    """Download one file into root, keeping the repo's folder structure. Skips existing files."""
    return Path(hf_hub_download(REPO, repo_path, repo_type="dataset", local_dir=root))


def split_name(volume: str) -> tuple[int, str, int]:
    """'train_12_a_2.nii.gz' -> (12, 'a', 2): patient number, scan letter, reconstruction."""
    _, patient, scan, recon = volume.removesuffix(".nii.gz").split("_")
    return int(patient), scan, int(recon)


def pick_volumes(reports: dict[str, dict], no_chest: set[str], num_scans: int) -> list[str]:
    """One reconstruction (the lowest-numbered chest one) for each of the first num_scans scans."""
    chosen: dict[tuple[int, str], str] = {}
    for volume in sorted(reports, key=split_name):
        patient, scan, _ = split_name(volume)
        if volume not in no_chest:
            chosen.setdefault((patient, scan), volume)  # keeps the first one seen per scan
    return list(chosen.values())[:num_scans]


def repo_path(volume: str) -> str:
    """'train_12_a_2.nii.gz' -> 'dataset/train_fixed/train_12/train_12_a/train_12_a_2.nii.gz'."""
    patient, scan, _ = split_name(volume)
    return f"{VOLUME_DIR}/train_{patient}/train_{patient}_{scan}/{volume}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/raw/CT-RATE"))
    parser.add_argument("--num-scans", type=int, default=5)
    parser.add_argument("--out", type=Path, default=Path("outputs/ct_rate_pilot.png"))
    args = parser.parse_args()

    tables = {t: fetch(t, args.root) for t in TABLES}
    with open(tables[REPORTS], newline="") as f:
        reports = {row["VolumeName"]: row for row in csv.DictReader(f)}
    no_chest = {Path(line).name for line in tables[TABLES[3]].read_text().split()}
    volumes = pick_volumes(reports, no_chest, args.num_scans)
    print(f"{len(reports)} volumes with reports, {len(no_chest)} listed as non-chest; "
          f"downloading {len(volumes)}\n")

    print(f"{'volume':20s} {'MB':>6s} {'sec':>6s} {'shape':16s} {'spacing (mm)':20s} "
          f"{'orient':6s} {'HU min':>7s} {'HU max':>7s}")
    fig, axes = plt.subplots(1, len(volumes), figsize=(4 * len(volumes), 4.4), squeeze=False)
    for ax, volume in zip(axes[0], volumes):
        start = time.perf_counter()
        path = fetch(repo_path(volume), args.root)
        seconds = time.perf_counter() - start  # near zero if the file was already downloaded

        img = nib.load(path)
        data = np.asanyarray(img.dataobj)  # (X, Y, Z), header slope/intercept applied
        spacing = tuple(round(float(s), 3) for s in img.header.get_zooms()[:3])
        print(f"{volume.removesuffix('.nii.gz'):20s} {path.stat().st_size / 1e6:6.0f} "
              f"{seconds:6.1f} {str(data.shape):16s} {str(spacing):20s} "
              f"{''.join(nib.aff2axcodes(img.affine)):6s} {int(data.min()):7d} {int(data.max()):7d}")

        # Middle axial slice; transposed so the first array axis runs left-right on screen.
        ax.imshow(data[:, :, data.shape[2] // 2].T, cmap="gray", origin="lower",
                  vmin=LUNG_WINDOW[0], vmax=LUNG_WINDOW[1])
        ax.set_title(volume.removesuffix(".nii.gz"))
        ax.axis("off")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(args.out, dpi=110)
    print(f"\nSaved {args.out}")

    for volume in volumes:
        report = reports[volume]
        print(f"\n--- {volume}\nFindings: {report['Findings_EN'].strip()}\n"
              f"Impression: {report['Impressions_EN'].strip()}")


if __name__ == "__main__":
    main()
