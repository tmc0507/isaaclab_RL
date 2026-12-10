"""Per-step QCar task signals shared by rewards and terminations."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import TYPE_CHECKING

import carb
import torch
from isaacsim.core.simulation_manager import SimulationManager

import isaaclab.sim as sim_utils
from isaaclab.managers import ManagerTermBase
from isaaclab.sensors import SensorBase, SensorBaseCfg
from isaaclab.utils import configclass
from isaaclab.utils.math import quat_apply

from .walls import task_region

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv
    from isaaclab.managers import TerminationTermCfg

# All eight rigid bodies have collision geometry in the composed QCar asset.
_CONTACT_LINKS = ("base", "hubfl", "hubfr", "wheelfl", "wheelfr", "wheelrl", "wheelrr", "lidar")


class WallContacts(SensorBase):
    """Latch obstacle contact impulses over all physics substeps, including brief contacts."""

    cfg: WallContactsCfg

    def __init__(self, cfg: WallContactsCfg):
        super().__init__(cfg)
        # Isaac Lab disables CPU contact processing until a contact sensor enables it.
        carb.settings.get_settings().set_bool("/physics/disableContactProcessing", False)

    @property
    def data(self) -> torch.Tensor:
        return self._contact

    def _initialize_impl(self):
        super()._initialize_impl()
        view = SimulationManager.get_physics_sim_view()
        env_regex = self.cfg.prim_path.rsplit("/", 1)[0]
        paths = [expr.format(ENV_REGEX_NS=env_regex) for expr in self.cfg.filter_prim_paths_expr]
        if not paths or any(not sim_utils.find_matching_prim_paths(path, stage=self.stage) for path in paths):
            raise ValueError("Every configured QCar obstacle filter must resolve to a scene prim.")
        filters = [path.replace(".*", "*") for path in paths]
        robot = self.cfg.prim_path.replace(".*", "*")
        # PhysX supports filtered contact views with one source body per environment.
        self._views = [
            view.create_rigid_contact_view(f"{robot}/{body}", filter_patterns=filters) for body in _CONTACT_LINKS
        ]
        if any(contact.sensor_count != self.num_instances or contact.filter_count == 0 for contact in self._views):
            raise RuntimeError("PhysX could not resolve the QCar wall contact pairs.")
        self._contact = torch.zeros(self.num_instances, dtype=torch.bool, device=self.device)

    def _update_buffers_impl(self, env_ids: Sequence[int] | slice):
        for view in self._views:
            # dt=1 returns impulses. Any reported nonzero pair counts in the absence of a calibrated threshold.
            self._contact |= (view.get_contact_force_matrix(dt=1.0).abs() > 0.0).any(dim=(1, 2))

    def update(self, dt: float, force_recompute: bool = False):
        self._update_buffers_impl(slice(None))

    def take(self) -> torch.Tensor:
        contact = self._contact.clone()
        self._contact.zero_()
        return contact

    def reset(self, env_ids: Sequence[int] | None = None):
        super().reset(env_ids)
        self._contact[slice(None) if env_ids is None else env_ids] = False

    def _invalidate_initialize_callback(self, event):
        super()._invalidate_initialize_callback(event)
        self._views = []


@configclass
class WallContactsCfg(SensorBaseCfg):
    """Internal collision sensor. Filter paths exclude the floor and robot itself."""

    class_type: type = WallContacts
    filter_prim_paths_expr: tuple[str, ...] = ()


class QCarTaskSignals(ManagerTermBase):
    """Evaluated by the first termination term, after physics and before reward or reset."""

    def __init__(self, cfg: TerminationTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        lidar = env.scene["lidar"]
        if not lidar.cfg.prim_path.endswith("/Robot/base"):
            raise ValueError("The reward footprint is expressed in the QCar base frame.")
        self._lidar = lidar
        self._contacts = env.scene["wall_contacts"]
        self.max_range = lidar.cfg.max_range_m
        self._armed = torch.zeros(env.num_envs, device=env.device, dtype=torch.bool)
        self._last_scan_sequence = torch.zeros(env.num_envs, device=env.device, dtype=torch.long)
        self._episode_start_step = torch.zeros_like(self._last_scan_sequence)
        self._handoff_steps = torch.zeros_like(self._last_scan_sequence)
        self.collision = torch.zeros_like(self._armed)
        self.out_of_region = torch.zeros_like(self._armed)
        self.success = torch.zeros_like(self._armed)
        self._scan_period = 1.0 / lidar.cfg.rotation_frequency_hz
        scan_age = cfg.params["max_scan_age_s"]
        if scan_age is not None and (not math.isfinite(scan_age) or scan_age <= 0.0):
            raise ValueError("The maximum scan age must be positive and finite.")
        if not 0.0 < cfg.params["heading_tolerance_rad"] < math.pi / 2.0:
            raise ValueError("The exit heading tolerance must be between 0 and pi/2.")
        clearance = cfg.params["required_clearance_m"]
        if clearance is not None and not 0.0 <= clearance < self.max_range:
            raise ValueError("The required clearance must be below the configured LiDAR range.")

        reward_params = env.cfg.rewards.safety_zone_penalty.params
        x_min, x_max, y_min, y_max = reward_params["footprint_xy_m"]
        safety = reward_params["safety_factor"]
        if not math.isfinite(safety) or safety <= 0.0:
            raise ValueError("The safety factor must be positive and finite.")
        self._corners = torch.tensor(
            ((x_min, y_min), (x_min, y_max), (x_max, y_min), (x_max, y_max)), device=env.device
        )
        x_s, y_s, _ = lidar.cfg.offset.pos
        if not x_min < x_s < x_max or not y_min < y_s < y_max:
            raise ValueError("The LiDAR mount must lie inside the measured QCar footprint.")
        local_angles = lidar.data.angles - lidar.cfg.yaw_offset
        directions = torch.stack((local_angles.cos(), local_angles.sin(), torch.zeros_like(local_angles)), dim=-1)
        mount_quat = directions.new_tensor(lidar.cfg.offset.rot).expand(directions.shape[0], -1)
        self._directions = quat_apply(mount_quat, directions)
        x, y = self._directions[:, 0], self._directions[:, 1]
        tx = torch.where(x.abs() > 1e-6, torch.where(x > 0, x_max - x_s, x_min - x_s) / x, torch.inf)
        ty = torch.where(y.abs() > 1e-6, torch.where(y > 0, y_max - y_s, y_min - y_s) / y, torch.inf)
        self.body_distance = torch.minimum(tx, ty)
        self._front_sector = None
        self._front = None

    def _in_region(self, pos_xy: torch.Tensor, region: torch.Tensor) -> torch.Tensor:
        x, y = pos_xy.unbind(dim=-1)
        exit_x, front_x, right_y, left_y = region.unbind(dim=-1)
        return (x >= exit_x) & (x <= front_x) & (y >= right_y) & (y <= left_y)

    def reset(self, env_ids: Sequence[int] | None = None) -> None:
        ids = slice(None) if env_ids is None else env_ids
        env = self._env
        reasons = torch.stack(
            (self.success[ids], self.collision[ids], self.out_of_region[ids], env.termination_manager.time_outs[ids]),
            dim=-1,
        )
        # RSL-RL concatenates samples before taking the mean. Count each completed episode once.
        elapsed_steps = env.common_step_counter - self._episode_start_step[ids]
        completed = reasons.any(dim=-1) & (elapsed_steps > 0)
        samples = reasons[completed].float()
        log = env.extras["log"]
        for column, name in enumerate(("success", "collision", "out_of_region", "timeout")):
            log[f"QCar/{name}_rate"] = samples[:, column]
        log["QCar/mean_success_completion_time_s"] = (
            elapsed_steps[completed & reasons[:, 0]].float() * env.step_dt
        )
        self._episode_start_step[ids] = env.common_step_counter

        xy = env.scene["robot"].data.root_link_pos_w[ids, :2] - env.scene.env_origins[ids, :2]
        self._armed[ids] = self._in_region(xy, task_region(env)[ids])
        self._last_scan_sequence[ids] = 0
        self._handoff_steps[ids] = 0
        for event in (self.collision, self.out_of_region, self.success):
            event[ids] = False
        self._front = None

    def front_scan(self, angle_range_deg: tuple[float, float]):
        """Cache front mean, minimum and coverage once for both success and progress."""
        if angle_range_deg != self._front_sector:
            lower, upper = (math.radians(value) for value in angle_range_deg)
            angles = torch.atan2(self._directions[:, 1], self._directions[:, 0])
            self._front_mask = (angles >= lower - 1e-6) & (angles <= upper + 1e-6)
            self._front_count = self._front_mask.sum().clamp_min(1)
            self._front_sector = angle_range_deg
            self._front = None
        if self._front is None:
            front = self._front_mask
            mean = torch.where(front, self.distances, 0.0).sum(dim=-1) / self._front_count
            minimum = torch.where(front, self.distances, self.max_range).amin(dim=-1)
            reliable = self.fresh & (self.known | ~front).all(dim=-1) & front.any()
            self._front = mean, minimum, reliable
        return self._front

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        heading_tolerance_rad: float,
        required_clearance_m: float | None,
        max_scan_age_s: float | None,
        handoff_speed_mps: float,
        handoff_max_steering_rad: float,
        handoff_steps: int,
    ) -> torch.Tensor:
        # The base env only replaces its log dictionary on reset; avoid replaying that cohort on later steps.
        env.extras.pop("log", None)
        self.collision.copy_(self._contacts.take())
        scan = self._lidar.data
        new_scan = scan.scan_sequence != self._last_scan_sequence
        self._last_scan_sequence.copy_(scan.scan_sequence)
        # The scan timestamp belongs to the sensor's own clock, which includes scene prefill.
        scan_age = self._lidar._clock - scan.scan_timestamp
        age_limit = self._scan_period if max_scan_age_s is None else max_scan_age_s
        self.fresh = scan.scan_ready & (scan_age <= age_limit + 1e-6)
        finite = scan.distances.isfinite()
        no_hit = (~scan.valid_mask) & (scan.distances == self.max_range) & (scan.ray_hits_w == 0.0).all(dim=-1)
        near = (~scan.valid_mask) & (scan.distances == self._lidar.cfg.min_range_m) & (scan.distances > 0.0)
        # The writer encodes dropout as zero and clips too-close distances to the sensor minimum.
        # The true range of a too-close return is unknown, so use its conservative lower bound.
        self.known = finite & (scan.valid_mask | no_hit | near)
        self.distances = torch.where(self.known & ~near, scan.distances.clamp(0.0, self.max_range), 0.0)
        self._front = None
        sector = env.cfg.rewards.front_clearance_progress.params["angle_range_deg"]
        _, front_min, reliable = self.front_scan(sector)
        if required_clearance_m is None:
            factor = env.cfg.rewards.safety_zone_penalty.params["safety_factor"]
            required_clearance_m = factor * torch.where(self._front_mask, self.body_distance, 0.0).amax()

        robot = env.scene["robot"].data
        xy = robot.root_link_pos_w[:, :2] - env.scene.env_origins[:, :2]
        heading = robot.heading_w
        dx, dy = heading.cos(), heading.sin()
        region = task_region(env)
        inside = self._in_region(xy, region)
        # Short walls can start ahead of the car. Enter the U facing inward before arming success.
        self._armed |= inside & (dx > 0.0)
        self.out_of_region.copy_(self._armed & ~inside & ~self.collision)

        exit_x, front_x, right_y, left_y = region.unbind(dim=-1)
        u, v = self._corners.unbind(dim=-1)
        rotated_y = dy[:, None] * u + dx[:, None] * v
        rotated_x = dx[:, None] * u - dy[:, None] * v
        rear_extent_x = rotated_x.amax(dim=-1)
        # Continue the corridor check until the last corner can clear the mouth.
        travel = ((exit_x - xy[:, 0] - rear_extent_x) / dx.clamp(max=-1e-6)).clamp_min(0.0)
        exit_y = xy[:, 1] + travel * dy
        fits = (xy[:, 1].minimum(exit_y) + rotated_y.amin(dim=-1) >= right_y)
        fits &= (xy[:, 1].maximum(exit_y) + rotated_y.amax(dim=-1) <= left_y)
        fits &= (xy[:, 0] + rear_extent_x <= front_x)

        # Test actual LiDAR hits against the footprint swept forward to the exit.
        hit_offset = scan.ray_hits_w[..., :2] - robot.root_link_pos_w[:, None, :2]
        hit_x = hit_offset[..., 0] * dx[:, None] + hit_offset[..., 1] * dy[:, None]
        hit_y = -hit_offset[..., 0] * dy[:, None] + hit_offset[..., 1] * dx[:, None]
        blocked = (
            self.known & ~no_hit
            & (hit_x > u.amin()) & (hit_x < u.amax() + travel[:, None])
            & (hit_y > v.amin()) & (hit_y < v.amax())
        ).any(dim=-1)
        self.heading_error = torch.atan2(dy, -dx).abs()
        self.exit_corridor_clear = fits & ~blocked & reliable & (front_min > required_clearance_m)
        ready = (
            self._armed & inside & (self.heading_error < heading_tolerance_rad)
            & self.exit_corridor_clear & ~self.collision
        )
        steering = env.action_manager.get_term("ackermann").processed_actions[:, 1]
        driving_out = (
            ready & (robot.root_link_lin_vel_b[:, 0] >= handoff_speed_mps)
            & (steering.abs() <= handoff_max_steering_rad)
        )
        self._handoff_steps.copy_(torch.where(driving_out, self._handoff_steps + 1, 0))
        self.success.copy_(ready & new_scan & (self._handoff_steps >= handoff_steps) & driving_out)
        env.extras["qcar_scan"] = {
            "ready": scan.scan_ready.clone(),
            "age_s": scan_age,
            "front_coverage": (self.known & self._front_mask).sum(dim=-1) / self._front_count,
            "front_min_m": front_min,
        }
        return self.collision


def task_signals(env: ManagerBasedRLEnv) -> QCarTaskSignals:
    return env.termination_manager.get_term_cfg("collision").func
