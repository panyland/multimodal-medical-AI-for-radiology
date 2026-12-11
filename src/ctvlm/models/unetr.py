"""UNETR segmentation model: a ViT encoder with a convolutional U-Net style decoder.

Data flow for one 96^3 crop (B = batch size, H = encoder width):
  image (B, 1, 96, 96, 96)
    -> 16^3 patches            (B, 216, H)   6 x 6 x 6 tokens
    -> 12 transformer layers   (B, 216, H)   outputs of layers 3, 6, 9, 12 are kept
    -> decoder: each kept output is reshaped to a (B, H, 6, 6, 6) grid and upsampled,
       merging with the shallower ones on the way up (skip connections)
    -> logits (B, 2, 96, 96, 96)             channel 0 background, channel 1 tumour
"""

from monai.networks.nets import UNETR

from ctvlm.data.transforms import CROP_SIZE

# ViT encoder sizes. MONAI's UNETR fixes the patch size at 16 and the depth at 12 layers.
ENCODERS = {
    "small": {"hidden_size": 384, "mlp_dim": 1536, "num_heads": 6},
    "base": {"hidden_size": 768, "mlp_dim": 3072, "num_heads": 12},
}


def build_unetr(encoder: str = "small", out_channels: int = 2) -> UNETR:
    """UNETR for CROP_SIZE single-channel CT crops. The encoder is `model.vit`."""
    return UNETR(
        in_channels=1,
        out_channels=out_channels,
        img_size=CROP_SIZE,
        feature_size=16,  # decoder channels at full resolution; doubles at each coarser scale
        **ENCODERS[encoder],
    )
