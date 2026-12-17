"""Preprocess downloaded CT-RATE scans and save each as one float16 .npy volume.

Same deterministic steps as MSD Lung (see ctvlm/data/transforms.py). Output arrays are
(X, Y, Z) in RAS order at 1.5 mm, values in [0, 1]. Prints shape, size and time per scan and
plots the first few. Re-running skips scans already done, so it can run during the download.

Usage:
    uv run python scripts/preprocess_ct_rate.py [--split valid] [--limit N] [--workers 1] [--plot 4]
"""

import argparse
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from ctvlm.data.transforms import BODY_HU, HU_WINDOW, TARGET_SPACING, get_preprocess_transforms

# Preprocessing constants in the name: changing one starts a fresh directory (as for MSD Lung).
OUT_ROOT = Path("data/processed") / (
    f"ct_rate_sp{TARGET_SPACING[0]}_hu{HU_WINDOW[0]:.0f}_{HU_WINDOW[1]:.0f}_body{BODY_HU:.0f}_f16"
)


def scan_order(path: Path) -> tuple[int, str]:
    """Sort key: '.../valid_12_a_1.nii.gz' -> (12, 'a'), so patient 2 comes before patient 10."""
    _, patient, scan, _ = path.name.removesuffix(".nii.gz").split("_")
    return int(patient), scan


def preprocess_one(src: Path, dst: Path) -> str:
    """Preprocess one scan, write it to dst, and return a summary line."""
    start = time.perf_counter()
    image = get_preprocess_transforms(keys=("image",))({"image": str(src)})["image"]
    volume = image[0].numpy().astype(np.float16)  # (1, X, Y, Z) -> (X, Y, Z)
    # Write under a temporary name, then rename: an interrupted run never leaves a
    # half-written file that the next run would skip as finished.
    tmp = dst.with_suffix(".tmp")
    with open(tmp, "wb") as f:
        np.save(f, volume)
    os.replace(tmp, dst)
    return (f"{dst.stem:16s} {str(volume.shape):16s} {dst.stat().st_size / 1e6:6.0f} "
            f"{time.perf_counter() - start:6.1f} {volume.min():6.3f} {volume.max():6.3f} "
            f"{volume.mean(dtype=np.float64):6.3f}")


def plot_volumes(paths: list[Path], out_path: Path) -> None:
    """Middle axial (top) and coronal (bottom) slice of each volume."""
    fig, axes = plt.subplots(2, len(paths), figsize=(4 * len(paths), 8), squeeze=False)
    for column, path in zip(axes.T, paths):
        volume = np.load(path, mmap_mode="r")  # reads only the slices used below
        _, y, z = (size // 2 for size in volume.shape)
        for ax, plane in zip(column, (volume[:, :, z], volume[:, y, :])):
            # Transpose and flip: patient right on screen left, anterior / head at the top.
            ax.imshow(np.flip(plane.T).astype(np.float32), cmap="gray", vmin=0, vmax=1)
            ax.axis("off")
        column[0].set_title(f"{path.stem} {volume.shape}", fontsize=9)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=100)
    print(f"Saved {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/raw/CT-RATE"))
    parser.add_argument("--split", choices=["train", "valid"], default="valid")
    parser.add_argument("--limit", type=int, help="only the first N downloaded scans")
    parser.add_argument("--workers", type=int, default=1,
                        help="parallel scans; a large scan peaks at ~6 GB of RAM")
    parser.add_argument("--plot", type=int, default=4)
    args = parser.parse_args()

    sources = sorted((args.root / "dataset" / f"{args.split}_fixed").rglob("*.nii.gz"),
                     key=scan_order)[: args.limit]
    out_dir = OUT_ROOT / args.split
    out_dir.mkdir(parents=True, exist_ok=True)
    targets = {src: out_dir / f"{src.name.removesuffix('.nii.gz')}.npy" for src in sources}
    todo = {src: dst for src, dst in targets.items() if not dst.exists()}
    print(f"{args.split}: {len(sources)} scans selected, {len(todo)} to preprocess\n")
    print(f"{'scan':16s} {'shape':16s} {'MB':>6s} {'sec':>6s} {'min':>6s} {'max':>6s} {'mean':>6s}")

    failed = []
    # Split the CPU threads between workers so they do not compete for cores.
    threads = max(1, (os.cpu_count() or 1) // args.workers)
    with ProcessPoolExecutor(args.workers, initializer=torch.set_num_threads,
                             initargs=(threads,)) as pool:
        jobs = {pool.submit(preprocess_one, src, dst): src for src, dst in todo.items()}
        for job in as_completed(jobs):
            try:
                print(job.result(), flush=True)
            except Exception as error:  # report a bad scan and carry on with the rest
                failed.append(jobs[job].name)
                print(f"FAILED {jobs[job].name}: {error}", flush=True)

    done = [dst for dst in targets.values() if dst.exists()]
    total_gb = sum(dst.stat().st_size for dst in done) / 1e9
    print(f"\n{len(done)} volumes, {total_gb:.1f} GB in {out_dir}; failed: {failed or 'none'}")
    if done and args.plot:
        plot_volumes(done[: args.plot], Path("outputs") / f"ct_rate_{args.split}_preprocessed.png")


if __name__ == "__main__":
    main()
