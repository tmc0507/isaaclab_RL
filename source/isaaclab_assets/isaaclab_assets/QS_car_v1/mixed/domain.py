"""Independent optional domain variations. Bounds are experimental unless noted."""

from __future__ import annotations

import math
from random import Random

import torch

import isaaclab.envs.mdp as mdp
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass

from ..mdp.actions import AckermannAction
from ..qcar_v1_cfg import REAR_WHEEL_JOINTS


@configclass
class DomainCfg:
    lidar_noise_m: tuple[float, float] | None = None
    lidar_dropout: tuple[float, float] | None = None
    lidar_angle_rad: tuple[float, float] | None = None
    lidar_mount_xy_m: tuple[float, float] | None = None
    lidar_delay_steps: tuple[int, int] | None = None
    imu_noise_rad_s: float | None = None
    gyro_bias_rad_s: tuple[float, float] | None = None
    gyro_drift_rad_s_sqrt_s: float | None = None
    encoder_noise_mps: float | None = None
    motor_delay_steps: tuple[int, int] | None = None
    steering_delay_steps: tuple[int, int] | None = None
    steering_backlash_rad: tuple[float, float] | None = None
    motor_strength_scale: tuple[float, float] | None = None
    wheel_friction: tuple[float, float] | None = None
    ground_friction: tuple[float, float] | None = None
    mass_scale: tuple[float, float] | None = None
    com_xyz_m: tuple[float, float] | None = None
    actuator_gain_scale: tuple[float, float] | None = None


class DelayedAckermannAction(AckermannAction):
    """Apply independent high-level delays before the existing Ackermann conversion."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        domain = env.cfg.domain
        self._input = torch.zeros_like(self._raw_actions)
        self._actuated = torch.zeros_like(self._raw_actions)
        self._delay_ranges = domain.motor_delay_steps or (0, 0), domain.steering_delay_steps or (0, 0)
        self._backlash_range = domain.steering_backlash_rad or (0., 0.)
        self._ring = torch.zeros((1 + max(pair[1] for pair in self._delay_ranges), *self._input.shape),
                                 device=self.device)
        self._head = 0
        self._delay = torch.zeros_like(self._input, dtype=torch.long)
        self._backlash = torch.zeros(self.num_envs, device=self.device)
        self._rows = torch.arange(self.num_envs, device=self.device)

    def process_actions(self, actions):
        self._input.copy_(actions)

    def apply_actions(self):
        self._ring[self._head] = self._input
        delay = (self._head - self._delay).remainder(len(self._ring))
        delayed = self._ring[delay, self._rows[:, None], torch.arange(2, device=self.device)]
        steering = self._actuated[:, 1].clamp(delayed[:, 1] - self._backlash, delayed[:, 1] + self._backlash)
        self._actuated.copy_(torch.stack((delayed[:, 0], steering), dim=-1))
        super().process_actions(self._actuated)
        super().apply_actions()
        self._head = (self._head + 1) % len(self._ring)

    def reset(self, env_ids=None):
        super().reset(env_ids)
        ids = slice(None) if env_ids is None else env_ids
        self._input[ids] = 0.0
        self._actuated[ids] = 0.0
        self._ring[:, ids] = 0.0
        for channel, (low, high) in enumerate(self._delay_ranges):
            self._delay[ids, channel] = torch.randint(low, high + 1, self._delay[ids, channel].shape, device=self.device)
        self._backlash[ids] = torch.empty_like(self._backlash[ids]).uniform_(*self._backlash_range) / self.cfg.max_steering


def randomize_lidar(env, env_ids):
    domain = env.cfg.domain
    sensor = env.scene["lidar"]
    sample = lambda bounds, default, size: torch.empty(size, device=env.device).uniform_(*(bounds or (default, default)))
    n = len(env_ids)
    xy = sample(domain.lidar_mount_xy_m, 0, (n, 2))
    translation = torch.cat((xy, torch.zeros((n, 1), device=env.device)), dim=-1)
    low, high = domain.lidar_delay_steps or (0, 0)
    delay = torch.randint(low, high + 1, (n,), device=env.device)
    sensor.set_domain(env_ids, translation, sample(domain.lidar_angle_rad, 0, (n,)),
                      sample(domain.lidar_noise_m, sensor.cfg.distance_noise_std_m, (n,)),
                      sample(domain.lidar_dropout, sensor.cfg.dropout_probability, (n,)), delay)


def randomize_motor_strength(env, env_ids, limits, asset_cfg):
    asset = env.scene[asset_cfg.name]
    values = asset.data.joint_effort_limits[:, asset_cfg.joint_ids].clone()
    values.mul_(torch.empty_like(values).uniform_(*limits))
    asset.write_joint_effort_limit_to_sim(values, joint_ids=asset_cfg.joint_ids)


def configure_domain(cfg):
    d = cfg.domain
    for name, bounds in d.__dict__.items():
        if isinstance(bounds, (tuple, list)) and (len(bounds) != 2 or not all(math.isfinite(x) for x in bounds)
                                                   or bounds[0] > bounds[1]):
            raise ValueError(f"Invalid domain range for {name}.")
    for name in ("lidar_delay_steps", "motor_delay_steps", "steering_delay_steps"):
        bounds = getattr(d, name)
        if bounds is not None and (not all(isinstance(x, int) for x in bounds) or bounds[0] < 0 or bounds[1] > 5):
            raise ValueError(f"{name} must contain integers from 0 to 5 physics steps.")
    if d.lidar_dropout and not 0.0 <= d.lidar_dropout[0] <= d.lidar_dropout[1] <= 1.0:
        raise ValueError("Dropout must be between zero and one.")
    for name in ("imu_noise_rad_s", "gyro_drift_rad_s_sqrt_s", "encoder_noise_mps"):
        value = getattr(d, name)
        if value is not None and (not math.isfinite(value) or value < 0):
            raise ValueError(f"{name} must be finite and nonnegative.")
    if d.lidar_noise_m and d.lidar_noise_m[0] < 0:
        raise ValueError("LiDAR noise must be nonnegative.")
    if d.steering_backlash_rad and d.steering_backlash_rad[0] < 0:
        raise ValueError("Backlash must be nonnegative.")
    if any(v is not None for v in (d.lidar_noise_m, d.lidar_dropout, d.lidar_angle_rad,
                                   d.lidar_mount_xy_m, d.lidar_delay_steps)):
        cfg.scene.lidar.randomized_mount = d.lidar_angle_rad is not None or d.lidar_mount_xy_m is not None
        cfg.scene.lidar.max_delivery_delay_steps = (d.lidar_delay_steps or (0, 0))[1]
        cfg.events.domain_lidar = EventTerm(func=randomize_lidar, mode="reset")
    if d.imu_noise_rad_s is not None:
        cfg.scene.imu.gyro_z_noise_std_rad_s = d.imu_noise_rad_s
    if d.gyro_bias_rad_s is not None:
        cfg.scene.imu.gyro_z_bias_range_rad_s = d.gyro_bias_rad_s
    if d.gyro_drift_rad_s_sqrt_s is not None:
        cfg.scene.imu.gyro_z_drift_rad_s_sqrt_s = d.gyro_drift_rad_s_sqrt_s
    if d.encoder_noise_mps is not None:
        cfg.scene.encoder.velocity_noise_std_mps = d.encoder_noise_mps
    if any(v is not None for v in (d.motor_delay_steps, d.steering_delay_steps, d.steering_backlash_rad)):
        cfg.actions.ackermann.class_type = DelayedAckermannAction
    if d.ground_friction is not None:
        friction = Random(cfg.seed).uniform(*d.ground_friction)
        cfg.scene.ground.spawn.physics_material.static_friction = friction
        cfg.scene.ground.spawn.physics_material.dynamic_friction = 0.9 * friction
    if d.wheel_friction is not None:
        cfg.events.domain_wheel = EventTerm(func=mdp.randomize_rigid_body_material, mode="startup", params=dict(
            asset_cfg=SceneEntityCfg("robot", body_names="wheel.*"), static_friction_range=d.wheel_friction,
            dynamic_friction_range=tuple(0.90 * x for x in d.wheel_friction), restitution_range=(0., 0.),
            num_buckets=16))
    if d.mass_scale is not None:
        cfg.events.domain_mass = EventTerm(func=mdp.randomize_rigid_body_mass, mode="startup", params=dict(
            asset_cfg=SceneEntityCfg("robot"), mass_distribution_params=d.mass_scale, operation="scale"))
    if d.com_xyz_m is not None:
        cfg.events.domain_com = EventTerm(func=mdp.randomize_rigid_body_com, mode="startup", params=dict(
            asset_cfg=SceneEntityCfg("robot", body_names="base"), com_range={axis: d.com_xyz_m for axis in "xyz"}))
    if d.motor_strength_scale is not None:
        cfg.events.domain_motor = EventTerm(func=randomize_motor_strength, mode="startup", params=dict(
            asset_cfg=SceneEntityCfg("robot", joint_names=REAR_WHEEL_JOINTS), limits=d.motor_strength_scale))
    if d.actuator_gain_scale is not None:
        cfg.events.domain_gains = EventTerm(func=mdp.randomize_actuator_gains, mode="startup", params=dict(
            asset_cfg=SceneEntityCfg("robot"), stiffness_distribution_params=d.actuator_gain_scale,
            damping_distribution_params=d.actuator_gain_scale, operation="scale"))
