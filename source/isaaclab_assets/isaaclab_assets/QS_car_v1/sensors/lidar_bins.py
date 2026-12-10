"""QCar SDK samples to fixed-size policy input. This file only needs PyTorch."""

import math

import torch

RAW_FRONT_ZERO_RAD = 1.714923639134896
NEAR_M = 0.20
POLICY_RANGE_M = 5.0
SDK_RANGE_M = 8.0


def encode_ranges(distances, has_return, near_m=NEAR_M, max_m=POLICY_RANGE_M):
    distances = torch.where(has_return, distances.clamp(near_m, max_m), 0.0)
    valid = has_return & (distances > near_m) & (distances < max_m)
    return distances, valid


def bin_sdk_returns(heading_rad, distance_m, quality, bins=180):
    """Encode an SDK batch with the closest quality-positive return per body-angle bin."""
    usable = heading_rad.isfinite() & (distance_m > 0.0) & (distance_m <= SDK_RANGE_M) & (quality >= 1)
    theta = -(heading_rad - RAW_FRONT_ZERO_RAD)
    indices = torch.where(usable, theta, 0.).mul(bins / (2 * math.pi)).round().long().remainder(bins)
    values = torch.full((*theta.shape[:-1], bins), torch.inf, dtype=distance_m.dtype, device=distance_m.device)
    values.scatter_reduce_(-1, indices, torch.where(usable, distance_m, torch.inf), reduce="amin")
    return encode_ranges(values, values.isfinite())
