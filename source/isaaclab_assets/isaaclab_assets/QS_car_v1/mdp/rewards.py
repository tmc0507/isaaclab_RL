"""Reward terms for turning the QCar toward the exit."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch

from isaaclab.managers import ManagerTermBase

from .task_state import task_signals

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv
    from isaaclab.managers import RewardTermCfg


class FrontClearanceProgress(ManagerTermBase):
    """Difference in the front clearance score on consecutive usable scans."""

    def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self._previous_phi = torch.zeros(env.num_envs, device=env.device)
        self._previous_valid = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
        self._last_sequence = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)

    def reset(self, env_ids: Sequence[int] | None = None):
        ids = slice(None) if env_ids is None else env_ids
        self._previous_phi[ids] = 0.0
        self._previous_valid[ids] = False
        self._last_sequence[ids] = 0

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        angle_range_deg: tuple[float, float],
        mean_weight: float,
        min_weight: float,
    ) -> torch.Tensor:
        signals = task_signals(env)
        mean, minimum, valid = signals.front_scan(angle_range_deg)
        sequence = env.scene["lidar"].data.scan_sequence
        phi = (mean_weight * mean + min_weight * minimum) / signals.max_range
        new_scan = sequence != self._last_sequence
        consecutive = sequence == self._last_sequence + 1
        delta = torch.where(valid & self._previous_valid & consecutive & new_scan, phi - self._previous_phi, 0.0)
        self._previous_phi.copy_(torch.where(new_scan & valid, phi, self._previous_phi))
        self._previous_valid.copy_(valid & (new_scan | self._previous_valid))
        self._last_sequence.copy_(sequence)
        return delta / env.step_dt


class HeadingProgress(ManagerTermBase):
    """Reward signed progress toward the exit axis, in either turning direction."""

    def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self._previous_error = torch.zeros(env.num_envs, device=env.device)

    def reset(self, env_ids: Sequence[int] | None = None):
        ids = slice(None) if env_ids is None else env_ids
        yaw = self._env.scene["robot"].data.heading_w[ids]
        self._previous_error[ids] = torch.atan2(yaw.sin(), -yaw.cos()).abs()

    def __call__(self, env: ManagerBasedRLEnv) -> torch.Tensor:
        error = task_signals(env).heading_error
        progress = (self._previous_error - error) / math.pi
        self._previous_error.copy_(error)
        return progress / env.step_dt


def exit_forward_speed(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Reward forward motion with enough room to drive through the mouth."""
    signals = task_signals(env)
    speed = env.scene["robot"].data.root_link_lin_vel_b[:, 0].clamp_min(0.0)
    alignment = signals.heading_error.cos().clamp_min(0.0)
    return speed * alignment * signals.exit_corridor_clear


def stalled_penalty(env: ManagerBasedRLEnv, speed_mps: float, yaw_rate_rad_s: float) -> torch.Tensor:
    """Charge idle time while still allowing pauses to switch gear."""
    robot = env.scene["robot"].data
    idle_speed = (1.0 - robot.root_link_lin_vel_b[:, 0].abs() / speed_mps).clamp(0.0, 1.0)
    idle_turn = (1.0 - robot.root_link_ang_vel_b[:, 2].abs() / yaw_rate_rad_s).clamp(0.0, 1.0)
    return -(idle_speed * idle_turn)


def lidar_safety_penalty(
    env: ManagerBasedRLEnv, safety_factor: float, footprint_xy_m: tuple[float, float, float, float]
) -> torch.Tensor:
    """Negative mean squared intrusion over the full LiDAR sweep."""
    signals = task_signals(env)
    # Task initialization uses footprint_xy_m to cache each ray's footprint intersection.
    safe = (safety_factor * signals.body_distance).clamp_min(1e-6)
    intrusion = ((safe - signals.distances) / safe).clamp(0.0, 1.0)
    known = signals.known & signals.fresh[:, None]
    return -torch.where(known, intrusion.square(), 0.0).mean(dim=-1)


def time_penalty(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Time is charged from the first policy step, including sensor warm-up."""
    return torch.full((env.num_envs,), -1.0, device=env.device)


def collision_event_reward(env: ManagerBasedRLEnv) -> torch.Tensor:
    return env.termination_manager.get_term("collision").float() / env.step_dt


def out_of_region_penalty(env: ManagerBasedRLEnv) -> torch.Tensor:
    return env.termination_manager.get_term("out_of_region").float() / env.step_dt


def success_event_reward(env: ManagerBasedRLEnv) -> torch.Tensor:
    return env.termination_manager.get_term("success").float() / env.step_dt
