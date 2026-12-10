"""Onboard policy observations and simulator state for the critic."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab.managers import SceneEntityCfg
from isaaclab.utils.math import quat_apply_inverse

from .walls import task_region

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv


def lidar_scan(env: ManagerBasedEnv) -> torch.Tensor:
    sensor = env.scene["lidar"]
    return sensor.data.distances / sensor.cfg.max_range_m


def scan_ready(env: ManagerBasedEnv) -> torch.Tensor:
    return env.scene["lidar"].data.scan_ready[:, None].to(dtype=torch.float32)


def encoder_velocity(env: ManagerBasedEnv) -> torch.Tensor:
    return env.scene["encoder"].data[:, None]


def gyro_z(env: ManagerBasedEnv) -> torch.Tensor:
    return env.scene["imu"].gyro_z_b[:, None]


def relative_yaw(env: ManagerBasedEnv) -> torch.Tensor:
    yaw = env.scene["imu"].relative_yaw
    return torch.stack((yaw.sin(), yaw.cos()), dim=-1)


def virtual_steering_command(env: ManagerBasedEnv) -> torch.Tensor:
    """Expose the limited steering setpoint, also available from real command history."""
    return env.action_manager.get_term("ackermann").processed_actions[:, 1:2]


def ground_truth_linear_velocity_xy(env: ManagerBasedEnv) -> torch.Tensor:
    return env.scene["robot"].data.root_link_lin_vel_b[:, :2]


def ground_truth_angular_velocity_z(env: ManagerBasedEnv) -> torch.Tensor:
    return env.scene["robot"].data.root_link_ang_vel_b[:, 2:3]


def ground_truth_steering_positions(env: ManagerBasedEnv, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    return env.scene[asset_cfg.name].data.joint_pos[:, asset_cfg.joint_ids]


def heading_error_to_exit(env: ManagerBasedEnv) -> torch.Tensor:
    """Signed yaw error relative to the outward normal of the mouth."""
    exit_x, front_x = task_region(env)[:, :2].unbind(dim=-1)
    outward_yaw = torch.atan2(torch.zeros_like(exit_x), exit_x - front_x)
    error = outward_yaw - env.scene["robot"].data.heading_w
    return torch.stack((error.sin(), error.cos()), dim=-1)


def robot_position_local_xy(env: ManagerBasedEnv) -> torch.Tensor:
    return env.scene["robot"].data.root_link_pos_w[:, :2] - env.scene.env_origins[:, :2]


def relative_exit_position_body_xy(env: ManagerBasedEnv) -> torch.Tensor:
    exit_x, _, right_y, left_y = task_region(env).unbind(dim=-1)
    exit_xy = torch.stack((exit_x, (right_y + left_y) * 0.5), dim=-1)
    delta_xy = exit_xy - robot_position_local_xy(env)
    delta = torch.cat((delta_xy, torch.zeros_like(delta_xy[:, :1])), dim=-1)
    return quat_apply_inverse(env.scene["robot"].data.root_link_quat_w, delta)[:, :2]


def environment_width(env: ManagerBasedEnv) -> torch.Tensor:
    region = task_region(env)
    return region[:, 3:4] - region[:, 2:3]


def environment_length(env: ManagerBasedEnv) -> torch.Tensor:
    """Usable longitudinal depth from the mouth to the inside face of the front wall."""
    region = task_region(env)
    return region[:, 1:2] - region[:, 0:1]
