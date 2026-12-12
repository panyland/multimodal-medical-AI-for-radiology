"""Download a CT-RATE subset: the split's tables and the first N scans, one volume per scan.

Prints file size and download time per volume; the first few are also opened to show
shape, spacing, HU range and report, and plotted. Re-running skips files already present.
Needs a Hugging Face login with access to the gated dataset (`uv run hf auth login`).

Usage:
    uv run python scripts/download_ct_rate.py [--split train] [--num-scans 5] [--inspect 5]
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
# Table paths per split. CT-RATE's own file names mix "valid" and "validation".
TABLES = {
    "train": {
        "reports": "dataset/radiology_text_reports/train_reports.csv",
        "metadata": "dataset/metadata/train_metadata.csv",
        "labels": "dataset/multi_abnormality_labels/train_predicted_labels.csv",
        "no_chest": "dataset/metadata/no_chest_train.txt",  # brain scans, to be skipped
    },
    "valid": {
        "reports": "dataset/radiology_text_reports/validation_reports.csv",
        "metadata": "dataset/metadata/validation_metadata.csv",
        "labels": "dataset/multi_abnormality_labels/valid_predicted_labels.csv",
        "no_chest": "dataset/metadata/no_chest_valid.txt",
    },
}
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
    """'train_12_a_2.nii.gz' -> 'dataset/train_fixed/train_12/train_12_a/train_12_a_2.nii.gz'.

    The '_fixed' folders hold CT-RATE v2: HU correction applied, spacing in the NIfTI header.
    """
    split = volume.split("_")[0]  # 'train' or 'valid'
    patient, scan, _ = split_name(volume)
    return f"dataset/{split}_fixed/{split}_{patient}/{split}_{patient}_{scan}/{volume}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/raw/CT-RATE"))
    parser.add_argument("--split", choices=list(TABLES), default="train")
    parser.add_argument("--num-scans", type=int, default=5)
    parser.add_argument("--inspect", type=int, default=5, help="volumes to open and plot")
    args = parser.parse_args()

    tables = {name: fetch(path, args.root) for name, path in TABLES[args.split].items()}
    with open(tables["reports"], newline="") as f:
        reports = {row["VolumeName"]: row for row in csv.DictReader(f)}
    no_chest = {Path(line).name for line in tables["no_chest"].read_text().split()}
    volumes = pick_volumes(reports, no_chest, args.num_scans)
    inspected = volumes[: args.inspect]
    print(f"{args.split}: {len(reports)} volumes with reports, {len(no_chest)} listed as "
          f"non-chest; downloading {len(volumes)}\n")

    print(f"{'volume':20s} {'MB':>6s} {'sec':>6s} {'shape':16s} {'spacing (mm)':20s} "
          f"{'orient':6s} {'HU min':>7s} {'HU max':>7s}")
    fig, axes = plt.subplots(1, max(len(inspected), 1), figsize=(4 * max(len(inspected), 1), 4.4))
    axes = np.atleast_1d(axes)
    total_mb = total_seconds = 0.0
    for i, volume in enumerate(volumes):
        start = time.perf_counter()
        path = fetch(repo_path(volume), args.root)
        seconds = time.perf_counter() - start  # near zero if the file was already downloaded
        megabytes = path.stat().st_size / 1e6
        total_mb += megabytes
        total_seconds += seconds
        line = f"{volume.removesuffix('.nii.gz'):20s} {megabytes:6.0f} {seconds:6.1f}"

        if i < len(inspected):
            img = nib.load(path)
            data = np.asanyarray(img.dataobj)  # (X, Y, Z), header slope/intercept applied
            spacing = tuple(round(float(s), 3) for s in img.header.get_zooms()[:3])
            line += (f" {str(data.shape):16s} {str(spacing):20s} "
                     f"{''.join(nib.aff2axcodes(img.affine)):6s} "
                     f"{int(data.min()):7d} {int(data.max()):7d}")
            # Middle axial slice; transposed so the first array axis runs left-right on screen.
            axes[i].imshow(data[:, :, data.shape[2] // 2].T, cmap="gray", origin="lower",
                           vmin=LUNG_WINDOW[0], vmax=LUNG_WINDOW[1])
            axes[i].set_title(volume.removesuffix(".nii.gz"))
            axes[i].axis("off")
        print(line, flush=True)

    print(f"\n{len(volumes)} volumes, {total_mb / 1000:.1f} GB, {total_seconds / 60:.1f} min")
    out = Path("outputs") / f"ct_rate_{args.split}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out, dpi=110)
    print(f"Saved {out}")

    for volume in inspected:
        report = reports[volume]
        print(f"\n--- {volume}\nFindings: {report['Findings_EN'].strip()}\n"
              f"Impression: {report['Impressions_EN'].strip()}")


if __name__ == "__main__":
    main()
