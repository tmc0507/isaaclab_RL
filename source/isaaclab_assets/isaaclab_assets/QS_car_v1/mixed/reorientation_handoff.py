"""V4.2 geometry and shaping shared by the offline bank and runtime.

All distances are swept body travel in metres, not raw LiDAR range.
The runtime geometry is privileged training/evaluation information only.
"""
import math

import numpy as np
import torch

HEADING_DEG = 45.0
HEADING_COS = math.cos(math.radians(HEADING_DEG))
FRONT_REQUIRED_M = 0.60
FRONT_TARGET_M = 0.80
FRONT_CAUTION_M = 0.25
EPS = 1e-5


def numpy_heading_ok(poses, goal):
    poses = np.asarray(poses)
    delta = np.asarray(goal)[:2] - poses[..., :2]
    distance = np.linalg.norm(delta, axis=-1)
    heading = np.stack((np.cos(poses[..., 2]), np.sin(poses[..., 2])), axis=-1)
    return (distance > .05) & ((delta * heading).sum(axis=-1) >= (HEADING_COS - EPS) * distance)


def handoff_geometry(xy, yaw, goal, front_m, navigable):
    delta = goal - xy
    distance = delta.norm(dim=-1)
    heading = torch.stack((yaw.cos(), yaw.sin()), dim=-1)
    cosine = ((delta * heading).sum(dim=-1) / distance.clamp_min(1e-6)).clamp(-1., 1.)
    cosine = torch.where(distance > .05, cosine, torch.zeros_like(cosine))
    front_score = (front_m / FRONT_TARGET_M).clamp(0., 1.)
    qualified = navigable & (distance > .05) & (cosine >= HEADING_COS - EPS) & (front_m >= FRONT_REQUIRED_M - EPS)
    return cosine, front_score, qualified


def forward_obstacle_cost(front_m, actual_speed, command_speed, max_speed):
    """Positive penalty magnitude; no penalty for backing away or waiting."""
    intrusion = (1. - front_m / FRONT_CAUTION_M).clamp(0., 1.).square()
    forward = torch.maximum(actual_speed, command_speed).clamp_min(0.)
    return intrusion * (forward / max(float(max_speed), 1e-6)).clamp(0., 1.)
