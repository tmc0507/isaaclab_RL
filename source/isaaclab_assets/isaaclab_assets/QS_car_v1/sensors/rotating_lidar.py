"""Sequential planar LiDAR using Isaac Lab mesh resolution and a batched Warp kernel."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import torch
import warp as wp

from isaaclab.sensors import MultiMeshRayCaster, MultiMeshRayCasterCfg
from isaaclab.sensors.ray_caster.ray_cast_utils import obtain_world_pose_from_view
from isaaclab.sensors.sensor_base import SensorBase
from isaaclab.utils import configclass
from isaaclab.utils.math import combine_frame_transforms, convert_quat, quat_from_euler_xyz, quat_mul


@wp.kernel(enable_backward=False)
def _cast_bins(
    meshes: wp.array2d(dtype=wp.uint64),
    mesh_pos: wp.array2d(dtype=wp.vec3),
    mesh_quat: wp.array2d(dtype=wp.quat),
    mesh_scale: wp.array2d(dtype=wp.vec3),
    mesh_active: wp.array2d(dtype=wp.bool),
    origin: wp.array(dtype=wp.vec3),
    orientation: wp.array(dtype=wp.quat),
    pattern: wp.array(dtype=wp.vec3),
    first_bin: int,
    direction_sign: int,
    first_time: wp.float64,
    time_per_ray: wp.float64,
    min_range: float,
    max_range: float,
    noise: wp.array(dtype=wp.float32),
    dropout: wp.array(dtype=wp.float32),
    seed: int,
    distance: wp.array2d(dtype=wp.float32),
    hits: wp.array2d(dtype=wp.vec3),
    timestamps: wp.array2d(dtype=wp.float64),
    valid: wp.array2d(dtype=wp.bool),
    filled: wp.array2d(dtype=wp.bool),
):
    env, ray = wp.tid()
    bin_id = (pattern.shape[0] + direction_sign * (first_bin + ray)) % pattern.shape[0]
    heading = wp.quat_rotate(orientation[env], pattern[bin_id])
    pos = origin[env]
    nearest = max_range
    found = bool(False)
    for mesh in range(meshes.shape[1]):
        if not mesh_active[env, mesh]:
            continue
        rotation = mesh_quat[env, mesh]
        scale = mesh_scale[env, mesh]
        pos_local = wp.cw_div(wp.quat_rotate_inv(rotation, pos - mesh_pos[env, mesh]), scale)
        heading_local = wp.cw_div(wp.quat_rotate_inv(rotation, heading), scale)
        ray_scale = wp.length(heading_local)
        query = wp.mesh_query_ray(meshes[env, mesh], pos_local, heading_local / ray_scale, nearest * ray_scale)
        if query.result:
            nearest = query.t / ray_scale
            found = True

    wp_hit = wp.vec3(0.0)
    is_valid = found and nearest >= min_range
    if found:
        wp_hit = pos + nearest * heading
        nearest = wp.max(nearest, min_range)
    if noise[env] > 0.0 or dropout[env] > 0.0:
        rng = wp.rand_init(seed, env * pattern.shape[0] + bin_id)
        if dropout[env] > 0.0 and wp.randf(rng) < dropout[env]:
            nearest = 0.0
            wp_hit = wp.vec3(0.0)
            is_valid = False
        elif is_valid and noise[env] > 0.0:
            nearest = wp.clamp(nearest + noise[env] * wp.randn(rng), min_range, max_range)
    distance[env, bin_id] = wp.min(nearest, max_range)
    hits[env, bin_id] = wp_hit
    timestamps[env, bin_id] = first_time + wp.float64(ray) * time_per_ray
    valid[env, bin_id] = is_valid
    filled[env, bin_id] = True


@dataclass
class RotatingLidarData:
    """Latest completed revolution. Timestamps are in simulation seconds."""

    distances: torch.Tensor
    angles: torch.Tensor
    ray_hits_w: torch.Tensor
    timestamps: torch.Tensor
    valid_mask: torch.Tensor
    scan_ready: torch.Tensor
    scan_sequence: torch.Tensor
    scan_timestamp: torch.Tensor


class RotatingLidar(MultiMeshRayCaster):
    """Cast only due bins in each physics step. The published scan has fixed body-frame order."""

    cfg: RotatingLidarCfg

    def __init__(self, cfg: RotatingLidarCfg):
        super().__init__(cfg)
        if (
            cfg.horizontal_fov_deg != 360.0
            or not math.isfinite(cfg.horizontal_resolution_deg)
            or not 0.0 < cfg.horizontal_resolution_deg <= 360.0
            or not (360.0 / cfg.horizontal_resolution_deg).is_integer()
            or not math.isfinite(cfg.rotation_frequency_hz)
            or cfg.rotation_frequency_hz <= 0.0
            or not 0.0 <= cfg.min_range_m < cfg.max_range_m < math.inf
            or (cfg.raycast_max_range_m is not None and not cfg.max_range_m <= cfg.raycast_max_range_m < math.inf)
            or not 0.0 <= cfg.distance_noise_std_m < math.inf
            or not 0.0 <= cfg.dropout_probability <= 1.0
            or not math.isfinite(cfg.yaw_offset)
            or cfg.scan_direction not in (-1, 1)
            or cfg.ray_alignment != "base"
            or cfg.update_period != 0.0
        ):
            raise ValueError("Invalid rotating LiDAR configuration.")
        # shortcut: cache static obstacle poses, track PhysX views if obstacles move at runtime.
        if any(target.track_mesh_transforms for target in self._raycast_targets_cfg):
            raise ValueError("Rotating LiDAR targets must remain static during a simulation run.")

    @property
    def data(self) -> RotatingLidarData:
        return self._data

    def _initialize_rays_impl(self):
        # The mesh loader and PhysX view come from MultiMeshRayCaster. A sweep needs no full-batch ray pattern.
        cfg = self.cfg
        self.num_rays = round(360.0 / cfg.horizontal_resolution_deg)
        angles = torch.arange(self.num_rays, device=self.device, dtype=torch.float32) * math.radians(
            cfg.horizontal_resolution_deg
        )
        aligned = angles - cfg.yaw_offset
        directions = torch.stack((aligned.cos(), aligned.sin(), torch.zeros_like(aligned)), dim=-1)
        self._directions = wp.from_torch(directions, dtype=wp.vec3)
        self._mesh_pos = wp.from_torch(self._mesh_positions_w, dtype=wp.vec3)
        self._mesh_scales = torch.ones_like(self._mesh_positions_w)
        self._mesh_scale = wp.from_torch(self._mesh_scales, dtype=wp.vec3)
        self._mesh_quat_xyzw = convert_quat(self._mesh_orientations_w, to="xyzw").contiguous()
        self._mesh_quat = wp.from_torch(self._mesh_quat_xyzw, dtype=wp.quat)
        self._mesh_active = torch.ones(self._mesh_scales.shape[:2], dtype=torch.bool, device=self.device)
        self._mesh_active_wp = wp.from_torch(self._mesh_active)

        n = self._view.count
        if n != self._num_envs:
            raise ValueError("Rotating LiDAR requires one sensor per environment.")
        mount_pos = torch.tensor(cfg.offset.pos, device=self.device).expand(n, -1)
        mount_quat = torch.tensor(cfg.offset.rot, device=self.device).expand(n, -1)
        self._mount_pos, self._mount_quat = combine_frame_transforms(*self._offset, mount_pos, mount_quat)
        self._mount_translation = torch.zeros_like(self._mount_pos)
        self._mount_angle = torch.zeros(n, device=self.device)
        self._noise = torch.full((n,), cfg.distance_noise_std_m, device=self.device)
        self._dropout = torch.full((n,), cfg.dropout_probability, device=self.device)
        self._noise_wp = wp.from_torch(self._noise)
        self._dropout_wp = wp.from_torch(self._dropout)
        size = (n, self.num_rays)
        pending_distances = torch.full(size, cfg.max_range_m, device=self.device)
        pending_hits = torch.zeros((*size, 3), device=self.device)
        pending_times = torch.zeros(size, dtype=torch.float64, device=self.device)
        pending_valid = torch.zeros(size, dtype=torch.bool, device=self.device)
        self._filled = torch.zeros_like(pending_valid)
        self._pending = (pending_distances, pending_hits, pending_times, pending_valid)
        self._pending_wp = (
            wp.from_torch(pending_distances),
            wp.from_torch(pending_hits, dtype=wp.vec3),
            wp.from_torch(pending_times),
            wp.from_torch(pending_valid),
            wp.from_torch(self._filled),
        )
        self._data = RotatingLidarData(
            distances=pending_distances.clone(),
            angles=angles,
            ray_hits_w=pending_hits.clone(),
            timestamps=pending_times.clone(),
            valid_mask=pending_valid.clone(),
            scan_ready=torch.zeros(n, dtype=torch.bool, device=self.device),
            scan_sequence=torch.zeros(n, dtype=torch.int64, device=self.device),
            scan_timestamp=torch.zeros(n, dtype=torch.float64, device=self.device),
        )
        self._steps = 0
        if cfg.max_delivery_delay_steps:
            self._delivery = tuple(torch.empty_like(tensor) for tensor in self._pending)
            self._delivery_ready = torch.zeros_like(self._data.scan_ready)
            self._delivery_due = torch.zeros_like(self._data.scan_sequence)
            self._delay_steps = torch.zeros_like(self._delivery_due)
        self._phase = self._clock = 0.0
        self._next_bin = 0
        self._seed = torch.initial_seed() % (2**31)
        self.last_step_rays = self.total_rays_cast = 0

    def reset(self, env_ids: Sequence[int] | None = None):
        SensorBase.reset(self, env_ids)
        ids = slice(None) if env_ids is None else env_ids
        self._filled[ids] = False
        if self.cfg.max_delivery_delay_steps:
            self._delivery_ready[ids] = False
        for tensor in (
            self.data.ray_hits_w,
            self.data.timestamps,
            self.data.valid_mask,
            self.data.scan_ready,
            self.data.scan_sequence,
            self.data.scan_timestamp,
        ):
            tensor[ids] = 0
        self.data.distances[ids] = self.cfg.max_range_m
        if env_ids is None or len(env_ids) == self.num_instances:
            self._next_bin = 0
            self._phase = 0.0

    def set_mesh_layout(
        self, env_ids: torch.Tensor, meshes: slice, positions: torch.Tensor, scales: torch.Tensor,
        orientations: torch.Tensor | None = None, active: torch.Tensor | None = None,
    ):
        """Update selected mesh centers (world frame) and scales (mesh frame) after an episode reset."""
        self._mesh_positions_w[env_ids, meshes] = positions
        self._mesh_scales[env_ids, meshes] = scales
        if orientations is not None:
            self._mesh_quat_xyzw[env_ids, meshes] = convert_quat(orientations, to="xyzw")
        if active is not None:
            self._mesh_active[env_ids, meshes] = active

    def set_domain(self, env_ids, translation, angle, noise, dropout, delay):
        self._mount_translation[env_ids] = translation
        self._mount_angle[env_ids] = angle
        self._noise[env_ids] = noise
        self._dropout[env_ids] = dropout
        if self.cfg.max_delivery_delay_steps:
            self._delay_steps[env_ids] = delay

    def update(self, dt: float, force_recompute: bool = False):
        # Scene.update calls this per physics substep, including when other sensors are lazy.
        cfg = self.cfg
        self._steps += 1
        rays_per_sec = self.num_rays * cfg.rotation_frequency_hz
        first_time = self._clock + (1.0 - self._phase) / rays_per_sec
        budget = self._phase + dt * rays_per_sec
        due = math.floor(budget + 1e-9)
        self._phase = max(0.0, budget - due)
        self._clock += dt
        self.last_step_rays = self.num_instances * due
        if due == 0:
            self._deliver()
            return

        device = wp.device_from_torch(self.device)
        stream = wp.stream_from_torch(torch.cuda.current_stream(self.device)) if device.is_cuda else None
        # shortcut: use one pose per substep, interpolate poses when per-ray motion is needed.
        pos, quat = obtain_world_pose_from_view(self._view, slice(None))
        if cfg.randomized_mount:
            zero = torch.zeros_like(self._mount_angle)
            mount_yaw = quat_from_euler_xyz(zero, zero, self._mount_angle)
            pos, quat = combine_frame_transforms(
                pos, quat, self._mount_pos + self._mount_translation, quat_mul(mount_yaw, self._mount_quat)
            )
        else:
            pos, quat = combine_frame_transforms(pos, quat, self._mount_pos, self._mount_quat)
        origin = wp.from_torch(pos.contiguous(), dtype=wp.vec3)
        orientation = wp.from_torch(convert_quat(quat, to="xyzw").contiguous(), dtype=wp.quat)

        while due:
            count = min(due, self.num_rays - self._next_bin)
            wp.launch(
                _cast_bins,
                dim=(self.num_instances, count),
                inputs=[
                    self._mesh_ids_wp, self._mesh_pos, self._mesh_quat, self._mesh_scale, self._mesh_active_wp,
                    origin, orientation,
                    self._directions,
                    self._next_bin, cfg.scan_direction, first_time, 1.0 / rays_per_sec,
                    cfg.min_range_m, cfg.raycast_max_range_m or cfg.max_range_m, self._noise_wp, self._dropout_wp,
                    (self._seed + self.total_rays_cast) % (2**31), *self._pending_wp,
                ],
                device=device,
                stream=stream,
            )
            self.total_rays_cast += self.num_instances * count
            self._next_bin += count
            if self._next_bin == self.num_rays:
                self._publish()
                self._next_bin = 0
            first_time += count / rays_per_sec
            due -= count
        self._deliver()

    def _publish(self):
        ready = self._filled.all(dim=1)
        if self.cfg.max_delivery_delay_steps:
            for output, pending in zip(self._delivery, self._pending, strict=True):
                mask = ready.view(-1, *([1] * (output.ndim - 1)))
                torch.where(mask, pending, output, out=output)
            self._delivery_due.copy_(torch.where(ready, self._steps + self._delay_steps, self._delivery_due))
            self._delivery_ready |= ready
        else:
            self._write_scan(ready, self._pending)
        self._filled.zero_()

    def _deliver(self):
        if self.cfg.max_delivery_delay_steps:
            ready = self._delivery_ready & (self._delivery_due <= self._steps)
            self._write_scan(ready, self._delivery)
            self._delivery_ready &= ~ready

    def _write_scan(self, ready, scan):
        data = self.data
        for output, pending in zip(
            (data.distances, data.ray_hits_w, data.timestamps, data.valid_mask), scan, strict=True
        ):
            mask = ready.view(-1, *([1] * (output.ndim - 1)))
            torch.where(mask, pending, output, out=output)
        data.scan_ready.logical_or_(ready)
        data.scan_sequence.add_(ready)
        last_bin = (-self.cfg.scan_direction) % self.num_rays
        torch.where(ready, data.timestamps[:, last_bin], data.scan_timestamp, out=data.scan_timestamp)

    def _debug_vis_callback(self, event):
        if self.is_initialized:
            # Visualizing one environment avoids copying the whole training batch for markers.
            self.ray_visualizer.visualize(self.data.ray_hits_w[0, self.data.valid_mask[0]])


@configclass
class RotatingLidarCfg(MultiMeshRayCasterCfg):
    """Full planar sweeps from a fixed mount. No-hit is max range, near hit is min range, dropout is zero."""

    class_type: type = RotatingLidar
    pattern_cfg: None = None
    horizontal_fov_deg: float = 360.0
    horizontal_resolution_deg: float = 2.0
    rotation_frequency_hz: float = 10.0
    min_range_m: float = 0.15
    max_range_m: float = 12.0
    raycast_max_range_m: float | None = None
    distance_noise_std_m: float = 0.0
    dropout_probability: float = 0.0
    scan_direction: int = 1
    yaw_offset: float = 0.0
    """Raw sensor zero direction in radians, subtracted to align bin zero with the body."""
    randomized_mount: bool = False
    max_delivery_delay_steps: int = 0
