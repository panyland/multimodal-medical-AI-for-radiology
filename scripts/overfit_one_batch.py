"""Overfit UNETR on one fixed batch, for each encoder size.

If data, labels, model, loss and optimiser are wired correctly, the loss falls towards 0
and Dice on that batch approaches 1. Also reports parameters, peak GPU memory and speed.

Usage:
    uv run python scripts/overfit_one_batch.py [--steps 400] [--lr 1e-3] [--encoders small base]
"""

import argparse
import time

import torch
from monai.losses import DiceCELoss
from monai.utils import set_determinism

from ctvlm.data.msd_lung import get_train_loader
from ctvlm.models.unetr import ENCODERS, build_unetr


def tumour_dice(logits: torch.Tensor, label: torch.Tensor) -> float:
    """Dice of the predicted tumour mask (argmax over channels) against the label, over the batch."""
    pred = logits.argmax(dim=1, keepdim=True) == 1
    target = label > 0
    return (2 * (pred & target).sum() / (pred.sum() + target.sum()).clamp(min=1)).item()


def get_fixed_batch() -> tuple[torch.Tensor, torch.Tensor]:
    """First batch from the 5-scan train set in which at least two patches contain tumour."""
    for batch in get_train_loader("train_5", draw=0):
        patches_with_tumour = int((batch["label"].flatten(1) > 0).any(dim=1).sum())
        if patches_with_tumour >= 2:
            print(f"batch: image {tuple(batch['image'].shape)}  patches with tumour "
                  f"{patches_with_tumour}/{len(batch['label'])}  "
                  f"tumour voxels {int((batch['label'] > 0).sum())}\n")
            # as_tensor() drops MONAI's metadata wrapper; the model only needs plain tensors.
            return batch["image"].as_tensor(), batch["label"].as_tensor()
    raise RuntimeError("no batch with two tumour patches; rerun with another seed")


def overfit(encoder: str, image: torch.Tensor, label: torch.Tensor, steps: int, lr: float) -> dict:
    device = torch.device("cuda")
    model = build_unetr(encoder).to(device)
    params = sum(p.numel() for p in model.parameters())
    vit_params = sum(p.numel() for p in model.vit.parameters())
    print(f"[{encoder}] {params / 1e6:.1f} M parameters, {vit_params / 1e6:.1f} M in the ViT encoder")

    # Dice + cross-entropy. to_onehot_y turns the (B, 1, ...) label into (B, 2, ...) to match the
    # logits; include_background=False computes Dice on the tumour channel only.
    loss_fn = DiceCELoss(to_onehot_y=True, softmax=True, include_background=False, batch=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    image, label = image.to(device), label.to(device)

    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    for step in range(1, steps + 1):
        logits = model(image)  # (B, 2, 96, 96, 96)
        loss = loss_fn(logits, label)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if step == 1 or step % 25 == 0:
            print(f"  step {step:4d}  loss {loss.item():.4f}  tumour Dice {tumour_dice(logits, label):.3f}")
    torch.cuda.synchronize()
    result = {
        "encoder": encoder, "params_m": params / 1e6, "vit_params_m": vit_params / 1e6,
        "peak_gb": torch.cuda.max_memory_allocated() / 1e9,
        "s_per_step": (time.perf_counter() - start) / steps,
        "loss": loss.item(), "dice": tumour_dice(logits, label),
    }
    print()
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=400)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--encoders", nargs="+", default=list(ENCODERS), choices=list(ENCODERS))
    args = parser.parse_args()
    set_determinism(seed=0)

    image, label = get_fixed_batch()
    results = [overfit(e, image, label, args.steps, args.lr) for e in args.encoders]

    print(f"{'encoder':8s} {'params M':>9s} {'ViT M':>7s} {'peak GB':>8s} {'s/step':>7s} "
          f"{'final loss':>11s} {'final Dice':>11s}")
    for r in results:
        print(f"{r['encoder']:8s} {r['params_m']:9.1f} {r['vit_params_m']:7.1f} {r['peak_gb']:8.2f} "
              f"{r['s_per_step']:7.2f} {r['loss']:11.4f} {r['dice']:11.3f}")


if __name__ == "__main__":
    main()
