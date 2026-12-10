"""Batched Ackermann targets for normalized speed and virtual steering."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import MISSING
from typing import TYPE_CHECKING

import torch

from isaaclab.managers import ActionTerm, ActionTermCfg
from isaaclab.utils import configclass

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv


class AckermannAction(ActionTerm):
    """Turn [a_v, a_delta] into rear wheel velocities and front steering positions."""

    def __init__(self, cfg: AckermannActionCfg, env: ManagerBasedEnv):
        super().__init__(cfg, env)
        dimensions = (cfg.wheelbase, cfg.front_track_width, cfg.rear_track_width, cfg.wheel_radius, cfg.max_velocity)
        if not all(math.isfinite(x) and x > 0.0 for x in dimensions):
            raise ValueError("Ackermann dimensions and maximum velocity must be finite and positive.")
        if not 0.0 < cfg.max_steering < math.pi / 2 or not 0.0 < cfg.max_wheel_steering < math.pi / 2:
            raise ValueError("Ackermann steering limits must be between 0 and pi/2.")
        if any(sign not in (-1, 1) for sign in (*cfg.steering_signs, *cfg.rear_wheel_signs)):
            raise ValueError("Joint signs must be -1 or +1.")
        self._steering_ids, _ = self._asset.find_joints(cfg.steering_joint_names, preserve_order=True)
        self._rear_wheel_ids, _ = self._asset.find_joints(cfg.rear_wheel_joint_names, preserve_order=True)
        if len(self._steering_ids) != 2 or len(self._rear_wheel_ids) != 2:
            raise ValueError("Ackermann action requires two ordered steering joints and two ordered rear wheels.")

        self._steering_signs = torch.tensor(cfg.steering_signs, device=self.device)
        self._wheel_signs = torch.tensor(cfg.rear_wheel_signs, device=self.device)
        self._steering_zero = self._asset.data.default_joint_pos[:, self._steering_ids].clone()
        self._wheel_speed_limits = self._asset.data.joint_vel_limits[:, self._rear_wheel_ids].clone()
        if not (self._wheel_speed_limits > 0.0).all():
            raise ValueError("Rear wheel velocity limits must be positive.")
        physical_limits = (
            self._asset.data.joint_pos_limits[:, self._steering_ids] - self._steering_zero.unsqueeze(-1)
        ) * self._steering_signs.view(1, 2, 1)
        self._curvature_left = self._curvature_bound(physical_limits.amax(dim=-1), 1.0)
        self._curvature_right = self._curvature_bound(-physical_limits.amin(dim=-1), -1.0)
        self._raw_actions = torch.zeros((self.num_envs, 2), device=self.device)
        self._processed_actions = torch.zeros_like(self._raw_actions)
        self._wheel_targets = torch.zeros_like(self._raw_actions)
        self._steering_targets = self._steering_zero.clone()

    def _curvature_bound(self, wheel_angle_limit: torch.Tensor, direction: float) -> torch.Tensor:
        cfg = self.cfg
        if not (wheel_angle_limit > 0.0).all():
            raise ValueError("Steering zero must leave travel in both directions on each front joint.")
        tangent = wheel_angle_limit.clamp(max=cfg.max_wheel_steering).tan()
        wheel_y = tangent.new_tensor((0.5, -0.5)) * cfg.front_track_width * direction
        denominator = cfg.wheelbase + wheel_y * tangent
        bound = torch.where(denominator > 0, tangent / denominator, math.inf).amin(dim=-1)
        return bound.clamp(max=(2.0 - 1e-6) / cfg.front_track_width)

    @property
    def action_dim(self) -> int:
        return 2

    @property
    def raw_actions(self) -> torch.Tensor:
        return self._raw_actions

    @property
    def processed_actions(self) -> torch.Tensor:
        return self._processed_actions

    def process_actions(self, actions: torch.Tensor) -> None:
        cfg = self.cfg
        self._raw_actions.copy_(actions)
        inputs = actions.clamp(-1.0, 1.0)
        speed = inputs[:, 0] * cfg.max_velocity
        curvature = ((inputs[:, 1] * cfg.max_steering).tan() / cfg.wheelbase).clamp(
            -self._curvature_right, self._curvature_left
        )
        turning = curvature * (0.5 * cfg.rear_track_width)
        wheel_factors = torch.stack((1.0 - turning, 1.0 + turning), dim=-1) / cfg.wheel_radius
        speed_limit = (self._wheel_speed_limits / wheel_factors.abs()).amin(dim=-1)
        speed = speed.clamp(-speed_limit, speed_limit)
        self._wheel_targets[:] = speed[:, None] * wheel_factors * self._wheel_signs

        front_turning = curvature * (0.5 * cfg.front_track_width)
        radius_term = cfg.wheelbase * curvature
        fl = torch.atan2(radius_term, 1.0 - front_turning)
        fr = torch.atan2(radius_term, 1.0 + front_turning)
        self._steering_targets[:] = torch.stack((fl, fr), dim=-1) * self._steering_signs + self._steering_zero
        self._processed_actions[:, 0] = speed
        self._processed_actions[:, 1] = radius_term.atan()

    def apply_actions(self) -> None:
        self._asset.set_joint_position_target(self._steering_targets, joint_ids=self._steering_ids)
        self._asset.set_joint_velocity_target(self._wheel_targets, joint_ids=self._rear_wheel_ids)

    def reset(self, env_ids: Sequence[int] | None = None) -> None:
        ids = slice(None) if env_ids is None else env_ids
        self._raw_actions[ids] = 0.0
        self._processed_actions[ids] = 0.0
        self._wheel_targets[ids] = 0.0
        self._steering_targets[ids] = self._steering_zero[ids]


@configclass
class AckermannActionCfg(ActionTermCfg):
    """Wheel and steering joints are ordered left, right. Geometry is in meters."""

    class_type: type[ActionTerm] = AckermannAction
    steering_joint_names: list[str] = MISSING
    rear_wheel_joint_names: list[str] = MISSING
    steering_signs: tuple[int, int] = (1, 1)
    rear_wheel_signs: tuple[int, int] = (1, 1)
    wheelbase: float = MISSING
    front_track_width: float = MISSING
    rear_track_width: float = MISSING
    wheel_radius: float = MISSING
    max_velocity: float = 0.5
    max_steering: float = math.pi / 6.0
    max_wheel_steering: float = math.pi / 6.0
