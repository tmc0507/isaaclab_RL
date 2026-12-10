"""Integrate the existing Isaac Lab IMU's body gyro for relative heading."""

import math
from collections.abc import Sequence

import torch

from isaaclab.sensors import Imu, ImuCfg
from isaaclab.utils import configclass
from isaaclab.utils.math import quat_apply


class HeadingImu(Imu):
    """IMU with an episode-relative yaw estimate from its Z-axis gyro."""

    cfg: "HeadingImuCfg"

    def _initialize_impl(self):
        super()._initialize_impl()
        noise = self.cfg.gyro_z_noise_std_rad_s
        bias_min, bias_max = self.cfg.gyro_z_bias_range_rad_s
        if not math.isfinite(noise) or noise < 0.0:
            raise ValueError("Gyro noise standard deviation must be finite and non-negative.")
        if not (math.isfinite(bias_min) and math.isfinite(bias_max) and bias_min <= bias_max):
            raise ValueError("Gyro bias range must be finite and ordered.")
        if self.cfg.gyro_bias_calibration_samples < 1:
            raise ValueError("Gyro bias calibration requires at least one sample.")
        self._all_env_ids = range(self.num_instances)
        self.gyro_z_b = torch.zeros(self.num_instances, device=self.device)
        self.gyro_z_raw_b = torch.zeros_like(self.gyro_z_b)
        self.relative_yaw = torch.zeros(self.num_instances, device=self.device)
        self._has_previous_gyro = torch.zeros_like(self.gyro_z_b, dtype=torch.bool)
        self._rng = torch.Generator(device=self.device).manual_seed(torch.initial_seed())
        self._gyro_bias = torch.empty_like(self.gyro_z_b).uniform_(bias_min, bias_max, generator=self._rng)
        self._gyro_drift = torch.zeros_like(self.gyro_z_b)
        # Simulate the mean of the firmware's stationary calibration samples without a startup wait.
        calibration_std = noise / math.sqrt(self.cfg.gyro_bias_calibration_samples)
        self._calibrated_bias = self._gyro_bias + self._sample_noise() * calibration_std

    def _sample_noise(self) -> torch.Tensor:
        return torch.randn(self.gyro_z_b.shape, device=self.device, generator=self._rng)

    def update(self, dt: float, force_recompute: bool = False):
        self._dt = dt
        # The scene calls this once per physics step for the whole batch.
        self._update_buffers_impl(self._all_env_ids)
        self._is_outdated.fill_(False)
        body_rate = quat_apply(self._offset_quat_b, self._data.ang_vel_b)[:, 2]
        self.gyro_z_raw_b.copy_(body_rate + self._gyro_bias)
        if self.cfg.gyro_z_drift_rad_s_sqrt_s:
            self._gyro_drift.add_(self._sample_noise(), alpha=self.cfg.gyro_z_drift_rad_s_sqrt_s * math.sqrt(dt))
            self._gyro_drift.clamp_(-0.02, 0.02)
            self.gyro_z_raw_b.add_(self._gyro_drift)
        if self.cfg.gyro_z_noise_std_rad_s:
            self.gyro_z_raw_b.add_(self._sample_noise(), alpha=self.cfg.gyro_z_noise_std_rad_s)
        corrected_rate = self.gyro_z_raw_b - self._calibrated_bias
        previous_rate = torch.where(self._has_previous_gyro, self.gyro_z_b, corrected_rate)
        self.relative_yaw.add_(previous_rate + corrected_rate, alpha=0.5 * dt)
        self.gyro_z_b.copy_(corrected_rate)
        self._has_previous_gyro.fill_(True)

    def reset(self, env_ids: Sequence[int] | None = None):
        super().reset(env_ids)
        ids = slice(None) if env_ids is None else env_ids
        self.gyro_z_b[ids] = 0.0
        self.gyro_z_raw_b[ids] = 0.0
        self.relative_yaw[ids] = 0.0
        self._gyro_drift[ids] = 0.0
        self._has_previous_gyro[ids] = False
        self._is_outdated[ids] = False


@configclass
class HeadingImuCfg(ImuCfg):
    class_type: type = HeadingImu
    gyro_z_bias_range_rad_s: tuple[float, float] = (0.0, 0.0)
    gyro_z_noise_std_rad_s: float = 0.0
    gyro_bias_calibration_samples: int = 500
    gyro_z_drift_rad_s_sqrt_s: float = 0.0
