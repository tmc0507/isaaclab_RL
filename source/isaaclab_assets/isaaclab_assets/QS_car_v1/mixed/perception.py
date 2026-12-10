"""Onboard-only footprint estimates using range, bearing and known vehicle geometry."""

from __future__ import annotations

import math

import torch
import warp as wp

from isaaclab.utils.math import quat_apply

from .layouts import BODY, REAR_X


@wp.kernel(enable_backward=False)
def _clearance_kernel(
    obstacles: wp.array2d(dtype=wp.vec2),
    hits: wp.array2d(dtype=wp.bool),
    poses: wp.array3d(dtype=wp.vec3),
    margin: float,
    clearance: wp.array3d(dtype=wp.float32),
):
    env, candidate, step = wp.tid()
    pose = poses[env, candidate, step]
    c, s = wp.cos(pose[2]), wp.sin(pose[2])
    best = float(5.0)
    for ray in range(obstacles.shape[1]):
        if hits[env, ray]:
            point = obstacles[env, ray]
            dx, dy = point[0] - pose[0], point[1] - pose[1]
            x, y = dx * c + dy * s, -dx * s + dy * c
            ex = wp.max(-0.201 - x, x - 0.209) - margin
            ey = wp.abs(y) - 0.104 - margin
            best = wp.min(best, wp.max(ex, ey))
    clearance[env, candidate, step] = best


def classify_returns(distance, valid, ready, min_range, max_range):
    """Identify hit, no-hit, near, invalid and dropout without reading the raycast geometry."""
    finite = torch.isfinite(distance) & ready[:, None]
    hit = valid & finite
    near = finite & ~valid & (distance == min_range) & (distance > 0.0)
    no_hit = finite & ~valid & (distance == max_range)
    dropout = finite & ~valid & (distance == 0.0)
    invalid = ~(hit | near | no_hit | dropout)
    return hit, no_hit, near, invalid, dropout


def _scan(env):
    lidar = env.scene["lidar"]
    data, cfg = lidar.data, lidar.cfg
    period = 1 / cfg.rotation_frequency_hz
    ready = data.scan_ready & ((lidar._clock - data.scan_timestamp) <= 2 * period + 1e-6)
    hit, no_hit, near, invalid, dropout = classify_returns(
        data.distances, data.valid_mask, ready, cfg.min_range_m, cfg.max_range_m
    )
    angles = data.angles - cfg.yaw_offset
    directions = torch.stack((angles.cos(), angles.sin(), torch.zeros_like(angles)), dim=-1)
    directions = quat_apply(directions.new_tensor(cfg.offset.rot).expand(len(angles), -1), directions)
    sensor_pos = directions.new_tensor(cfg.offset.pos[:2])
    # Near hits have an unknown true distance. Constrain clearance conservatively close to the mount.
    distances = torch.where(near, cfg.min_range_m * 0.5, data.distances.nan_to_num())
    points = sensor_pos + distances[..., None] * directions[None, :, :2]
    return points, hit | near, no_hit, invalid | dropout, distances, sensor_pos, directions


def footprint_lidar(env, margin_m: float) -> torch.Tensor:
    """Eight sectors of clearance, observed aperture width and unknown fraction."""
    points, hits, _, unknown, _, _, _ = _scan(env)
    n, rays = hits.shape
    sectors = 8
    bins = torch.arange(rays, device=env.device)
    sector = bins * sectors // rays
    x, y = points.unbind(dim=-1)
    clearance = torch.maximum(torch.maximum(BODY[0] - x, x - BODY[1]), y.abs() - BODY[3]) - margin_m
    sector_ids = sector[None].expand(n, -1)
    nearest = torch.full((n, sectors), 5.0, device=env.device).scatter_reduce(
        1, sector_ids, torch.where(hits, clearance, 5.0), reduce="amin"
    )
    # The next observed edge bounds an aperture only when both edges are present at comparable depth.
    circular = torch.cat((hits, hits), dim=-1)
    indices = torch.arange(2 * rays, device=env.device).expand(n, -1)
    next_edge = torch.where(circular, indices, 2 * rays).flip(-1).cummin(-1).values.flip(-1)[:, 1:rays+1]
    other = next_edge.remainder(rays)
    other_points = points.gather(1, other[..., None].expand(-1, -1, 2))
    gaps = next_edge - bins[None]
    width = (other_points - points).norm(dim=-1)
    comparable_depth = (other_points.norm(dim=-1) - points.norm(dim=-1)).abs() <= 0.25
    aperture = hits & comparable_depth & (gaps > 1) & (gaps <= rays // 6)
    safe_width = (width - 2 * (BODY[3] + margin_m)).clamp_min(0)
    widest = torch.zeros_like(nearest).scatter_reduce(
        1, sector_ids, torch.where(aperture, safe_width, 0.0), reduce="amax"
    )
    unknown_count = torch.zeros_like(nearest).scatter_add(1, sector_ids, unknown.float())
    counts = torch.bincount(sector, minlength=sectors)
    return torch.stack((nearest / 5.0, widest.clamp_max(5.0) / 5.0, unknown_count / counts), dim=-1).flatten(1)


def candidate_poses(curvature: torch.Tensor, distances: torch.Tensor) -> torch.Tensor:
    angle = curvature[..., None] * distances
    x = distances * torch.sinc(angle / math.pi)
    y = distances * (angle / 2) * torch.sinc(angle / (2 * math.pi)).square()
    return torch.stack((x + REAR_X * (1 - angle.cos()), y - REAR_X * angle.sin(), angle), dim=-1)


def swept_footprint(
    env, steering_radians: tuple[float, ...], horizon_m: float, samples: int, margin_m: float,
) -> torch.Tensor:
    """Return distance, minimum clearance, movement flag and visibility uncertainty per candidate."""
    lidar = env.scene["lidar"]
    points, hits, no_hit, unknown, ranges, origin, directions = _scan(env)
    action = env.action_manager.get_term("ackermann")
    wheelbase = action.cfg.wheelbase
    values = points.new_tensor(steering_radians)
    # Values +/-1 select the actual configured endpoints. Other entries encode radians.
    desired_angle = torch.where(values.abs() == 1.0, values * action.cfg.max_steering, values)
    k = (desired_angle.tan() / wheelbase).expand(env.num_envs, -1)
    k = torch.maximum(torch.minimum(k, action._curvature_left[:, None]), -action._curvature_right[:, None])
    k = torch.cat((k, k), dim=-1)
    distance = torch.linspace(0, horizon_m, samples, device=env.device)
    signed = torch.cat((distance.expand(len(values), -1), -distance.expand(len(values), -1)))
    poses = candidate_poses(k, signed).contiguous()
    clearance = torch.empty(poses.shape[:-1], device=env.device)
    # Bound any motion of a footprint corner between consecutive samples.
    inflation = margin_m + horizon_m / (samples - 1) * (1 + 0.36 * math.tan(action.cfg.max_steering) / wheelbase) / 2
    device = wp.device_from_torch(env.device)
    wp.launch(
        _clearance_kernel, dim=tuple(clearance.shape),
        inputs=[wp.from_torch(points.contiguous(), dtype=wp.vec2), wp.from_torch(hits.contiguous()),
                wp.from_torch(poses, dtype=wp.vec3), inflation, wp.from_torch(clearance)],
        device=device,
        stream=wp.stream_from_torch(torch.cuda.current_stream(env.device)) if device.is_cuda else None,
    )
    clear_prefix = (clearance > 0.0).cumprod(dim=-1).bool()
    free_distance = torch.where(clear_prefix, distance, 0.0).amax(dim=-1)
    # A no-hit ray has finite angular support. Check the corners and center against observed ray extents.
    corners = points.new_tensor(((0, 0), (BODY[0], -BODY[3]), (BODY[0], BODY[3]),
                                 (BODY[1], -BODY[3]), (BODY[1], BODY[3])))
    yaw = poses[..., 2, None]
    x = poses[..., 0, None] + yaw.cos() * corners[:, 0] - yaw.sin() * corners[:, 1] - origin[0]
    y = poses[..., 1, None] + yaw.sin() * corners[:, 0] + yaw.cos() * corners[:, 1] - origin[1]
    theta0 = torch.atan2(directions[0, 1], directions[0, 0])
    resolution = 2 * math.pi / points.shape[1]
    bins = ((torch.atan2(y, x) - theta0) / resolution).round().long().remainder(points.shape[1])
    def gather(value):
        return value.gather(1, bins.flatten(1)).reshape(bins.shape)
    radial = torch.hypot(x, y)
    visible = (~gather(unknown)) & (radial < gather(ranges) - margin_m)
    visible &= (radial * math.sin(resolution / 2) <= margin_m + 0.015)
    # The current footprint is self-occluded and is not part of the travel uncertainty.
    # A saturated ray is weaker evidence than observed obstacle returns around the same sweep.
    visibility_risk = torch.where(visible, gather(no_hit).float() * 0.25, 1.0)
    uncertainty = visibility_risk[..., 1:, :].mean(dim=(-1, -2))
    inspected = max(1, min(samples - 1, math.ceil(0.16 / (horizon_m / (samples - 1)))))
    move = (free_distance >= 0.15) & (visible[..., 1:inspected+1, :].sum(dim=-1) >= 3).all(dim=-1)
    return torch.stack((free_distance / horizon_m, clearance.amin(dim=-1).clamp(-0.5, 1.0),
                        move.float(), uncertainty), dim=-1).flatten(1)
