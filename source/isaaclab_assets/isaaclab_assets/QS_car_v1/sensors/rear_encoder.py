"""A sampled single-channel encoder derived from the QCar's rear axle."""

from __future__ import annotations

import math
from collections.abc import Sequence

import torch
from isaacsim.core.simulation_manager import SimulationManager

from isaaclab.sensors import SensorBase, SensorBaseCfg
from isaaclab.utils import configclass

from ..qcar_v1_cfg import REAR_WHEEL_JOINTS, REAR_WHEEL_SIGNS, WHEEL_RADIUS


class RearEncoder(SensorBase):
    """Quantize rear-wheel travel and estimate signed speed from the sampled counter."""

    cfg: RearEncoderCfg

    @property
    def data(self) -> torch.Tensor:
        """Latest sampled signed speed in m/s, one value per environment."""
        return self._velocity

    def _initialize_impl(self):
        super()._initialize_impl()
        if not math.isfinite(self.cfg.counts_per_meter) or self.cfg.counts_per_meter <= 0:
            raise ValueError("Encoder counts_per_meter must be positive and finite.")
        if not 2 <= self.cfg.counter_bits <= 32:
            raise ValueError("Encoder counter_bits must be between 2 and 32.")
        self._half_range = 1 << (self.cfg.counter_bits - 1)
        view = SimulationManager.get_physics_sim_view()
        self._view = view.create_articulation_view(self.cfg.prim_path.replace(".*", "*"))
        if self._view.count != self.num_instances:
            raise RuntimeError("The rear encoder requires one QCar articulation per environment.")
        names = self._view.shared_metatype.dof_names
        self._wheel_ids = torch.tensor([names.index(name) for name in REAR_WHEEL_JOINTS], device=self.device)
        self._wheel_signs = torch.tensor(REAR_WHEEL_SIGNS, device=self.device)
        self._fractional_counts = torch.zeros(self.num_instances, device=self.device, dtype=torch.float64)
        self._last_count = torch.zeros_like(self._fractional_counts, dtype=torch.int64)
        self._velocity = torch.zeros(self.num_instances, device=self.device)
        self._rng = torch.Generator(device=self.device).manual_seed(torch.initial_seed())

    def update(self, dt: float, force_recompute: bool = False):
        self._dt = dt
        self._update_buffers_impl(slice(None))

    def _update_buffers_impl(self, env_ids: Sequence[int] | slice):
        wheel_speeds = self._view.get_dof_velocities()[env_ids][:, self._wheel_ids]
        speed = (wheel_speeds * self._wheel_signs).mean(dim=-1) * WHEEL_RADIUS
        if self.cfg.velocity_noise_std_mps:
            noise = torch.randn(speed.shape, device=self.device, generator=self._rng)
            speed = speed + noise * self.cfg.velocity_noise_std_mps
        counts_advanced = speed.to(self._fractional_counts.dtype) * (self._dt * self.cfg.counts_per_meter)
        fractional_count = self._fractional_counts[env_ids] + counts_advanced
        # Discard complete counter turns while preserving the fractional pulse for the next sample.
        period = 2 * self._half_range
        fractional_count = (fractional_count + self._half_range).remainder(period) - self._half_range
        self._fractional_counts[env_ids] = fractional_count
        count = fractional_count.round().to(torch.int64)
        delta = (count - self._last_count[env_ids] + self._half_range).remainder(period) - self._half_range
        self._last_count[env_ids] = count
        self._velocity[env_ids] = delta / (self.cfg.counts_per_meter * self._dt)

    def reset(self, env_ids: Sequence[int] | None = None):
        super().reset(env_ids)
        ids = slice(None) if env_ids is None else env_ids
        self._fractional_counts[ids] = 0.0
        self._last_count[ids] = 0
        self._velocity[ids] = 0.0

    def _invalidate_initialize_callback(self, event):
        super()._invalidate_initialize_callback(event)
        self._view = None


@configclass
class RearEncoderCfg(SensorBaseCfg):
    """QCar firmware counter settings. Sample once per physics step."""

    class_type: type = RearEncoder
    counts_per_meter: float = 145250.0
    counter_bits: int = 24
    velocity_noise_std_mps: float = 0.0
