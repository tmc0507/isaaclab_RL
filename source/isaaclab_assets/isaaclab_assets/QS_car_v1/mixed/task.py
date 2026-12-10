"""Local goal tracking, terminal outcomes and shared reward inputs for mixed QCar layouts."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from ..mdp import rewards
from ..mdp.task_state import QCarTaskSignals, task_signals
from .layouts import BODY, BODY_TOP, BOUNDS, INFEASIBLE, REAR_X, SENSOR_LIMITED, TYPE_IDS
from .perception import swept_footprint


def current_goal(env):
    return env.catalog["goals"][env.layout_idx, env.goal_idx]


def angle_error(target, yaw):
    angle = target - yaw
    return torch.atan2(angle.sin(), angle.cos())


def local_goal_command(env):
    """An external local target expressed in onboard, dead-reckoned body coordinates."""
    target = current_goal(env)
    yaw = env.odom[:, 2]
    delta = target[:, :2] - env.odom[:, :2]
    dx = delta[:, 0] * yaw.cos() + delta[:, 1] * yaw.sin()
    dy = -delta[:, 0] * yaw.sin() + delta[:, 1] * yaw.cos()
    error = angle_error(target[:, 2], yaw)
    command = torch.stack((dx, dy, error.sin(), error.cos()), dim=-1)
    auto = env.catalog["auto"][env.layout_idx]
    return torch.cat((torch.where(auto[:, None], 0.0, command), (~auto).float()[:, None]), dim=-1)


def scan_age(env):
    lidar = env.scene["lidar"]
    age = (lidar._clock - lidar.data.scan_timestamp).float().clamp(0, 1)
    return torch.where(lidar.data.scan_ready, age, 1.0)[:, None]


def _geometry(env, xy, yaw):
    """Padded box descriptors and SAT clearance for Critic and task validation only."""
    ids = env.layout_idx
    poses, active = env.catalog["poses"][ids], env.catalog["active"][ids]
    shapes = env.catalog["shapes"]
    dx, dy = (poses[..., :2] - xy[:, None]).unbind(dim=-1)
    cb, sb = poses[..., 3].cos(), poses[..., 3].sin()
    cy, sy = yaw.cos()[:, None], yaw.sin()[:, None]
    rel = poses[..., 3] - yaw[:, None]
    ca, sa = rel.cos().abs(), rel.sin().abs()
    x = dx * cy + dy * sy
    y = -dx * sy + dy * cy
    half_x, half_y = shapes[:, 1] / 2, shapes[:, 2] / 2
    body_cx = (BODY[0] + BODY[1]) / 2
    hx, hy = (BODY[1] - BODY[0]) / 2, BODY[3]
    separation = torch.stack((
        (x - body_cx).abs() - hx - half_x * ca - half_y * sa,
        y.abs() - hy - half_x * sa - half_y * ca,
        (dx * cb + dy * sb - body_cx * rel.cos()).abs() - half_x - hx * ca - hy * sa,
        (-dx * sb + dy * cb + body_cx * rel.sin()).abs() - half_y - hx * sa - hy * ca,
    ), dim=-1).amax(dim=-1)
    intersects_z = (poses[..., 2] - shapes[:, 3] / 2) <= BODY_TOP
    clearance = torch.where(active & intersects_z, separation, 5.0).amin(dim=-1)
    return clearance, (poses, active, shapes, x, y, rel)


def privileged(env, include_goal: bool = True):
    robot = env.scene["robot"].data
    xy = robot.root_link_pos_w[:, :2] - env.scene.env_origins[:, :2]
    yaw = robot.heading_w
    ids = env.layout_idx
    clearance, (poses, active, shapes, x, y, rel) = _geometry(env, xy, yaw)
    size = shapes[None].expand(env.num_envs, -1, -1)
    geometry = torch.cat((torch.stack((x, y, poses[..., 2], rel.sin(), rel.cos()), dim=-1),
                          size, active[..., None].float()), dim=-1)
    nearest = torch.where(active, x.square() + y.square(), torch.inf).topk(min(8, active.shape[1]), largest=False).indices
    geometry = geometry.gather(1, nearest[..., None].expand(-1, -1, geometry.shape[-1]))
    geometry = torch.where(geometry[..., -1:] > 0, geometry, 0)
    geometry = F.pad(geometry, (0, 0, 0, 8 - geometry.shape[1])).flatten(1)
    state = (xy, yaw.sin()[:, None], yaw.cos()[:, None], robot.root_link_lin_vel_b[:, :2],
             robot.root_link_ang_vel_b[:, 2:3])
    if include_goal:
        goal = current_goal(env)
        error = angle_error(goal[:, 2], yaw)
        state += (goal[:, :2] - xy, error.sin()[:, None], error.cos()[:, None])
    return torch.cat((*state, clearance[:, None], F.one_hot(env.catalog["type_idx"][ids], len(TYPE_IDS)).float(),
                      F.one_hot(env.catalog["feasibility"][ids], 5).float(), geometry), dim=-1)


class MixedTaskSignals(QCarTaskSignals):
    """Use obstacle geometry for validation and event metrics, never for policy perception."""

    metric_prefix = "Mixed"

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        n = env.num_envs
        self.previous_xy = torch.zeros(n, 2, device=env.device)
        self.previous_yaw = torch.zeros(n, device=env.device)
        self.reset_xy = torch.zeros_like(self.previous_xy)
        self.previous_gear = torch.zeros_like(self.previous_yaw)
        self.travel = torch.zeros_like(self.previous_yaw)
        self.changes = torch.zeros_like(self.previous_yaw)
        self.prediction_error = torch.zeros_like(self.previous_yaw)
        self.prediction_count = torch.zeros_like(self.previous_yaw)
        self.minimum_clearance = torch.full_like(self.previous_yaw, 5.0)
        self.false_selection = torch.zeros_like(self.collision)
        self.stationary = torch.zeros_like(self.previous_yaw)
        self.actual_traversable = torch.zeros_like(self.previous_yaw)
        self.prior_current_layout = torch.zeros_like(env.layout_idx)

    def reset(self, env_ids=None):
        ids = slice(None) if env_ids is None else env_ids
        env = self._env
        timeout = env.termination_manager.time_outs[ids]
        flags = torch.stack((self.success[ids], self.collision[ids], self.out_of_region[ids], timeout), dim=-1)
        steps = env.common_step_counter - self._episode_start_step[ids]
        completed = flags.any(-1) & (steps > 0)
        catalog_id = self.prior_current_layout[ids]
        feasibility = env.catalog["feasibility"][catalog_id]
        limited = (feasibility == SENSOR_LIMITED) | (feasibility == INFEASIBLE)
        safe_stop = limited & timeout & (self.stationary[ids] >= 0.75) & (self.travel[ids] >= 0.20)
        env.extras["qcar_completed"] = {
            "type": env.catalog["type_idx"][catalog_id][completed], "flags": flags[completed],
            "time": (steps.float() * env.step_dt)[completed], "travel": self.travel[ids][completed],
            "gear_changes": self.changes[ids][completed], "clearance": self.minimum_clearance[ids][completed],
            "false_gap": self.false_selection[ids][completed], "safe_stop": safe_stop[completed],
            "limited": limited[completed],
            "prediction_error": (self.prediction_error[ids] / self.prediction_count[ids].clamp_min(1))[completed],
            "prediction_count": self.prediction_count[ids][completed],
        }
        log = env.extras["log"]
        for column, name in enumerate(("success", "collision", "out_of_region", "timeout")):
            log[f"{self.metric_prefix}/{name}_rate"] = flags[completed, column].float()
        success_times = steps[completed & flags[:, 0]].float() * env.step_dt
        if success_times.numel():
            log[f"{self.metric_prefix}/success_time_s"] = success_times
        self._episode_start_step[ids] = env.common_step_counter
        self.prior_current_layout[ids] = env.layout_idx[ids]
        start = env.catalog["start"][env.layout_idx[ids]]
        self.previous_xy[ids] = start[:, :2]
        self.reset_xy[ids] = start[:, :2]
        self.previous_yaw[ids] = start[:, 2]
        self.minimum_clearance[ids] = 5.0
        for state in (self.collision, self.out_of_region, self.success, self.false_selection, self._last_scan_sequence,
                      self._handoff_steps, self.previous_gear, self.travel, self.changes, self.stationary,
                      self.prediction_error, self.prediction_count):
            state[ids] = 0
        self._front = None

    def __call__(self, env, heading_tolerance_rad: float, required_clearance_m: float | None,
                 max_scan_age_s: float | None, handoff_speed_mps: float,
                 handoff_max_steering_rad: float, handoff_steps: int) -> torch.Tensor:
        env.extras.pop("log", None)
        env.extras.pop("qcar_completed", None)
        self.collision.copy_(self._contacts.take())
        scan = self._lidar.data
        age_limit = self._scan_period if max_scan_age_s is None else max_scan_age_s
        new_scan = scan.scan_sequence != self._last_scan_sequence
        self._last_scan_sequence.copy_(scan.scan_sequence)
        self.fresh = scan.scan_ready & (self._lidar._clock - scan.scan_timestamp <= age_limit + 1e-6)
        no_hit = ~scan.valid_mask & (scan.distances == self.max_range)
        near = ~scan.valid_mask & (scan.distances == self._lidar.cfg.min_range_m)
        self.known = scan.distances.isfinite() & (scan.valid_mask | no_hit | near)
        self.distances = torch.where(self.known & ~near, scan.distances.clamp(0, self.max_range), 0.0)
        self._front = None

        robot = env.scene["robot"].data
        xy = robot.root_link_pos_w[:, :2] - env.scene.env_origins[:, :2]
        heading = robot.heading_w
        speed = robot.root_link_lin_vel_b[:, 0]
        clearance, _ = _geometry(env, xy, heading)
        self.minimum_clearance.copy_(torch.minimum(self.minimum_clearance, clearance))
        task_idx = env.layout_idx
        motion = (xy - self.previous_xy).norm(dim=-1)
        self.travel.add_(motion)
        gear = torch.where(speed.abs() > 0.06, speed.sign(), self.previous_gear)
        self.changes.add_((gear != self.previous_gear) & (self.previous_gear != 0))
        self.previous_gear.copy_(gear)
        stopped = (speed.abs() < 0.04) & (robot.root_link_ang_vel_b[:, 2].abs() < 0.10)
        self.stationary.copy_(torch.where(stopped, self.stationary + env.step_dt, 0.0))
        outside = xy.abs().amax(dim=-1) > BOUNDS
        start = env.catalog["start"][task_idx]
        displacement = xy - start[:, :2]
        lateral = -displacement[:, 0] * start[:, 2].sin() + displacement[:, 1] * start[:, 2].cos()
        longitudinal = displacement[:, 0] * start[:, 2].cos() + displacement[:, 1] * start[:, 2].sin()
        sealed = env.catalog["feasibility"][task_idx] == INFEASIBLE
        outside |= sealed & ((lateral.abs() > 1.0) | (longitudinal < -0.4))
        self.out_of_region.copy_(outside & ~self.collision)
        target = current_goal(env)
        delta = target[:, :2] - xy
        distance = delta.norm(dim=-1)
        self.heading_error = angle_error(target[:, 2], heading).abs()
        prior_error = angle_error(target[:, 2], self.previous_yaw).abs()
        self.heading_progress = (prior_error - self.heading_error) / math.pi
        self.distance_progress = (target[:, :2] - self.previous_xy).norm(dim=-1) - distance
        final_gate = env.goal_idx + 1 >= env.catalog["goal_count"][task_idx]
        gate_heading = torch.where(final_gate, heading_tolerance_rad, math.radians(40))
        close = (distance < torch.where(final_gate, 0.24, 0.31)) & (self.heading_error < gate_heading)
        allowed = (env.catalog["feasibility"][task_idx] != INFEASIBLE) & ~(self.collision | self.out_of_region)
        forward_xy = torch.stack((heading.cos(), heading.sin()), dim=-1)
        probes = xy[:, None] + forward_xy[:, None] * xy.new_tensor((0.08, 0.16, 0.24, 0.40))[None, :, None]
        gt = torch.stack([_geometry(env, probes[:, j], heading)[0] for j in range(probes.shape[1])], dim=-1)
        self.exit_corridor_clear = (gt[:, :3] > 0.015).all(dim=-1)
        self.actual_traversable.copy_(
            ((gt > 0.015).cumprod(dim=-1) * gt.new_tensor((0.08, 0.16, 0.24, 0.40))).amax(dim=-1) / 0.40
        )
        advance = ~final_gate & close & allowed
        env.goal_idx.add_(advance.long())
        steering = env.action_manager.get_term("ackermann").processed_actions[:, 1]
        handoff = final_gate & close & allowed & self.exit_corridor_clear & (
            (speed >= handoff_speed_mps) & (steering.abs() <= handoff_max_steering_rad)
        )
        self._handoff_steps.copy_(torch.where(handoff, self._handoff_steps + 1, 0))
        goal_forward = torch.stack((target[:, 2].cos(), target[:, 2].sin()), dim=-1)
        passed = ((xy - target[:, :2]) * goal_forward).sum(dim=-1) >= -0.04
        self.success.copy_(handoff & passed & (self._handoff_steps >= handoff_steps))

        false = env.catalog["false_gap"][task_idx]
        false_delta = false[:, :2] - xy
        toward_false = (false_delta * forward_xy).sum(dim=-1) > 0.22
        self.false_selection |= (false[:, 2] > 0) & (false_delta.norm(dim=-1) < 0.52) & toward_false & (speed > 0.06)

        imu = env.scene["imu"]
        yaw = env.catalog["start"][task_idx, 2] + imu.relative_yaw
        ds = env.scene["encoder"].data * env.step_dt
        mid = (yaw + env.odom[:, 2]) / 2
        env.odom[:, 0].add_(ds * mid.cos() + REAR_X * (env.odom[:, 2].cos() - yaw.cos()))
        env.odom[:, 1].add_(ds * mid.sin() + REAR_X * (env.odom[:, 2].sin() - yaw.sin()))
        env.odom[:, 2].copy_(yaw)
        if env.cfg.environment.split == "eval":
            estimate = cached_swept(env).reshape(env.num_envs, -1, 4)[:, 0, 0] * env.cfg.perception.horizon_m
            error = (estimate.clamp_max(0.40) - self.actual_traversable * 0.40).abs()
            self.prediction_error.add_(torch.where(self.fresh, error, 0.0))
            self.prediction_count.add_(self.fresh)
        self.previous_xy.copy_(xy)
        self.previous_yaw.copy_(heading)
        return self.collision


def heading_progress(env):
    signals = task_signals(env)
    return signals.heading_progress / env.step_dt


def goal_progress(env):
    return task_signals(env).distance_progress / env.step_dt


class MixedFrontProgress(rewards.FrontClearanceProgress):
    def __call__(self, env, angle_range_deg, mean_weight, min_weight):
        progress = super().__call__(env, angle_range_deg, mean_weight, min_weight)
        signals = task_signals(env)
        observed_hit = (env.scene["lidar"].data.valid_mask & signals._front_mask).any(dim=-1)
        return torch.where(observed_hit & signals.exit_corridor_clear & (signals.distance_progress > 0.0), progress, 0.0)


def cached_swept(env):
    options = env.cfg.perception
    key = env.common_step_counter
    if getattr(env, "_swept_step", -1) != key:
        env._swept_value = swept_footprint(
            env, options.steering_radians, options.horizon_m, options.samples, options.margin_m
        )
        env._swept_step = key
    return env._swept_value


def swept_observation(env):
    return cached_swept(env)


class TraversableClearanceProgress(rewards.FrontClearanceProgress):
    """Optional delta of observed, body-sized forward travel rather than individual ranges."""

    def __call__(self, env):
        lidar = env.scene["lidar"]
        data = lidar.data
        value = cached_swept(env).reshape(env.num_envs, -1, 4)[:, 0]
        score = value[:, 0] * value[:, 2] * (1 - value[:, 3])
        new_scan = data.scan_sequence != self._last_sequence
        delta = torch.where(new_scan & self._previous_valid & data.scan_ready, score - self._previous_phi, 0.0)
        self._previous_phi.copy_(torch.where(new_scan, score, self._previous_phi))
        self._previous_valid |= data.scan_ready
        self._last_sequence.copy_(data.scan_sequence)
        return delta / env.step_dt
