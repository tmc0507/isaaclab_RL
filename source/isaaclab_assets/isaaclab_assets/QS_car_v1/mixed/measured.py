"""Opt-in QCar Recovery profile from the Jetson sensor and speed response logs."""

import math

import torch

from isaaclab.utils import configclass

from ..mdp.actions import AckermannAction
from ..sensors.heading_imu import HeadingImu
from ..sensors.rear_encoder import RearEncoder
from ..sensors.recovery_lidar import RecoveryLidar
from .domain import DomainCfg
from .recovery import QCarRecoveryEnvCfg, SafeHandoffCfg

BOARD_PERIOD_S = 0.020
BOARD_FILTER_S = 0.080
MOTOR_SLEW_MPS2 = 0.30
REVERSE_HOLD_PRODUCT_MPS2 = 0.0016
MOTOR_START_S = 0.25
MOTOR_COAST_S = 0.075
LOW_SPEED_SHORTFALL_MPS = 0.023
LOW_SPEED_SETTLING_S = 0.95
HIGH_SPEED_OVERSHOOT = 0.18
HIGH_SPEED_SETTLING_S = 0.40
LIDAR_PHASE_S = 0.030


class MeasuredRearEncoder(RearEncoder):
    def __init__(self, cfg):
        super().__init__(cfg)
        self._sample_elapsed = 0.0

    def update(self, dt, force_recompute=False):
        self._sample_elapsed += dt
        if self._sample_elapsed + 1e-9 < BOARD_PERIOD_S:
            return
        elapsed, self._sample_elapsed = self._sample_elapsed, 0.0
        previous = self._velocity.clone()
        super().update(elapsed, force_recompute)
        self._velocity.lerp_(previous, BOARD_FILTER_S / (BOARD_FILTER_S + elapsed))


class MeasuredHeadingImu(HeadingImu):
    def __init__(self, cfg):
        super().__init__(cfg)
        self._sample_elapsed = 0.0

    def update(self, dt, force_recompute=False):
        self._sample_elapsed += dt
        if self._sample_elapsed + 1e-9 < BOARD_PERIOD_S:
            return
        elapsed, self._sample_elapsed = self._sample_elapsed, 0.0
        previous = self.gyro_z_b.clone()
        yaw = self.relative_yaw.clone()
        super().update(elapsed, force_recompute)
        self.gyro_z_b.lerp_(previous, BOARD_FILTER_S / (BOARD_FILTER_S + elapsed))
        self.relative_yaw.copy_(yaw.add_(previous + self.gyro_z_b, alpha=0.5 * elapsed))


class MeasuredRecoveryLidar(RecoveryLidar):
    def __init__(self, cfg):
        super().__init__(cfg)
        self._phase_remaining = LIDAR_PHASE_S

    def reset(self, env_ids=None):
        super().reset(env_ids)
        if env_ids is None or len(env_ids) == self.num_instances:
            self._phase_remaining = LIDAR_PHASE_S

    def update(self, dt, force_recompute=False):
        # Shift the sweep phase to reproduce the observed scan age at the 10 Hz policy tick.
        wait = min(dt, self._phase_remaining)
        self._phase_remaining -= wait
        self._clock += wait
        if dt - wait > 1e-9:
            super().update(dt - wait, force_recompute)


class MeasuredAckermannAction(AckermannAction):
    """Keep the policy command nominal while applying the measured drive response."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self._dt = env.physics_dt
        self._nominal_targets = torch.zeros_like(self._wheel_targets)
        self._ramped_speed = torch.zeros(self.num_envs, device=self.device)
        self._drive_elapsed = torch.zeros_like(self._ramped_speed)
        self._target_elapsed = torch.zeros_like(self._ramped_speed)
        self._coast_targets = torch.zeros_like(self._wheel_targets)
        self._unpowered = torch.ones_like(self._ramped_speed, dtype=torch.bool)
        self._coast_decay = math.exp(-self._dt / MOTOR_COAST_S)

    def process_actions(self, actions):
        super().process_actions(actions)
        self._nominal_targets.copy_(self._wheel_targets)

    def apply_actions(self):
        speed = self.processed_actions[:, 0]
        measured = self._env.scene["encoder"].data
        neutral = (speed == 0.0) | (speed * measured < -REVERSE_HOLD_PRODUCT_MPS2)
        step = MOTOR_SLEW_MPS2 * self._dt
        self._ramped_speed.add_((speed - self._ramped_speed).clamp(-step, step)).masked_fill_(neutral, 0.)
        self._drive_elapsed.add_(self._dt).masked_fill_(neutral, 0.)
        at_target = (speed - self._ramped_speed).abs() < 1e-6
        self._target_elapsed.add_(self._dt).masked_fill_(neutral | ~at_target, 0.)
        unpowered = neutral | (self._drive_elapsed < MOTOR_START_S)
        entered = unpowered & ~self._unpowered
        self._coast_targets.copy_(torch.where(entered[:, None], self._asset.data.joint_vel[:, self._rear_wheel_ids],
                                             self._coast_targets))
        self._coast_targets.mul_(self._coast_decay)
        self._unpowered.copy_(unpowered)
        # Interpolate the startup shortfall at 0.10 m/s and the overshoot measured at 0.50 m/s.
        fast = ((speed.abs() - 0.1) / 0.4).clamp(0., 1.)
        launch_time = (self._drive_elapsed - MOTOR_START_S).clamp_min(0.)
        shortfall = LOW_SPEED_SHORTFALL_MPS * (1. - fast) * (-launch_time / LOW_SPEED_SETTLING_S).exp()
        overshoot = HIGH_SPEED_OVERSHOOT * fast * (-self._target_elapsed / HIGH_SPEED_SETTLING_S).exp()
        effective_speed = (self._ramped_speed.abs() * (1. + overshoot) - shortfall).clamp_min(0.)
        effective_speed *= self._ramped_speed.sign()
        ratio = effective_speed / torch.where(speed == 0.0, 1.0, speed)
        self._wheel_targets.copy_(torch.where(unpowered[:, None], self._coast_targets,
                                              self._nominal_targets * ratio[:, None]))
        super().apply_actions()

    def reset(self, env_ids=None):
        super().reset(env_ids)
        ids = slice(None) if env_ids is None else env_ids
        self._nominal_targets[ids] = 0.
        self._ramped_speed[ids] = 0.
        self._drive_elapsed[ids] = 0.
        self._target_elapsed[ids] = 0.
        self._coast_targets[ids] = 0.
        self._unpowered[ids] = True


@configclass
class QCarMeasuredRecoveryEnvCfg(QCarRecoveryEnvCfg):
    safe_handoff: SafeHandoffCfg = SafeHandoffCfg(enabled=True)
    domain: DomainCfg = DomainCfg(lidar_dropout=(0.01, 0.05), lidar_delay_steps=(1, 5))

    def __post_init__(self):
        super().__post_init__()
        self.scene.encoder.class_type = MeasuredRearEncoder
        self.scene.imu.class_type = MeasuredHeadingImu
        self.scene.imu.gyro_z_noise_std_rad_s = 0.0643
        self.scene.imu.gyro_z_bias_range_rad_s = (-0.013, 0.0035)
        self.scene.lidar.class_type = MeasuredRecoveryLidar
        self.actions.ackermann.class_type = MeasuredAckermannAction
