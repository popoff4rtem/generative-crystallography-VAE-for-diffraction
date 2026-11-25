"""Resample a reference-spacing probability map on the physical detector grid."""

import torch
from torch.nn import functional as F


def warp_from_reference(decoded_minus1to1, raw_d, reference_d):
    """Move a Bragg line from d_ref to d while keeping the scattering angle fixed.

    The decoder's row coordinate is lambda_ref in [0.1, 10] angstrom at d_ref.
    Each output row at lambda samples lambda_ref = lambda * d_ref / d.
    Values outside the reference detector are set to -1 (zero probability).
    """
    if decoded_minus1to1.ndim != 4 or not decoded_minus1to1.is_floating_point():
        raise ValueError("Expected floating-point reference maps [B,C,H,W]")
    batch, _, height, width = decoded_minus1to1.shape
    if min(height, width) < 2:
        raise ValueError("The detector requires at least two rows and columns")
    device = decoded_minus1to1.device
    with torch.autocast(device_type=device.type, enabled=False):
        raw = torch.as_tensor(raw_d, device=device, dtype=torch.float32).reshape(-1)
        ref = torch.as_tensor(reference_d, device=device, dtype=torch.float32).reshape(-1)
        if raw.numel() not in (1, batch) or ref.numel() not in (1, batch):
            raise ValueError("One spacing per matrix or a shared scalar spacing is required")
        if not ((raw > 0).all() & raw.isfinite().all() & (ref > 0).all() & ref.isfinite().all()):
            raise ValueError("The spacings must be finite and positive")
        scale = (ref / raw).expand(batch)
        wavelength = torch.linspace(.1, 10., height, device=device, dtype=torch.float32)
        lambda_ref = wavelength[None, :] * scale[:, None]
        valid = (lambda_ref >= .1) & (lambda_ref <= 10.)
        rows = ((lambda_ref - .1) * (2. / 9.9) - 1.).unsqueeze(-1)
        columns = torch.linspace(-1., 1., width, device=device, dtype=torch.float32)
        grid = torch.stack((columns.expand(batch, height, width),
                            rows.expand(batch, height, width)), dim=-1)
        mapped = F.grid_sample(decoded_minus1to1.float(), grid, mode="bilinear",
                               padding_mode="border", align_corners=True)
        mapped = torch.where(valid[:, None, :, None], mapped, -1.)
    return mapped.to(decoded_minus1to1.dtype)
