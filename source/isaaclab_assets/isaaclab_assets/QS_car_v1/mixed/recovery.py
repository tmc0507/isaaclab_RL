"""Waypoint-free QCar recovery with a swept Ackermann handoff check."""

from __future__ import annotations

import math
from functools import partial

import torch
import warp as wp

from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.utils import configclass

from ..qcar_v1_env_cfg import QCarV1SceneCfg, RewardsCfg
from ..sensors.recovery_lidar import RecoveryLidarCfg
from .domain import DomainCfg
from .env import (
    EnvironmentCfg, MixedObservationsCfg, MixedPolicyCfg, MixedPrivilegedCfg, MixedSceneCfg,
    MixedTerminationsCfg, PerceptionCfg, QCarMixedEnv, QCarMixedEnvCfg,
)
from .layouts import BODY, BODY_TOP, BOUNDS, MARGIN, REAR_X
from .perception import candidate_poses
from .recovery_layouts import (
    MIN_REVERSE_M, MIN_TURN_RAD, PREVIEW_M, RECOVERY_TYPES, REVERSE_OUT_TYPES, TURN_TOLERANCE_RAD,
    preview_curves, recovery_layout_bank,
)
from .task import MixedTaskSignals, angle_error, heading_progress, privileged

MAX_SCAN_AGE_S = 0.18


def _fresh_lidar(lidar, max_age):
    scan = lidar.data
    return scan.scan_ready & ((lidar._clock - scan.scan_timestamp) <= max_age + 1e-6)


@configclass
class SafeHandoffCfg:
    enabled: bool = False
    margin_m: float = 0.040
    max_yaw_rate_rad_s: float = 0.30


@wp.kernel(enable_backward=False)
def _sweep_sat(
    samples: wp.array3d(dtype=wp.vec3),
    boxes: wp.array2d(dtype=wp.vec4),
    sizes: wp.array(dtype=wp.vec4),
    active: wp.array2d(dtype=wp.bool),
    body: wp.vec4,
    body_top: float,
    margin: float,
    clearance: wp.array3d(dtype=float),
):
    env, candidate, step = wp.tid()
    pose = samples[env, candidate, step]
    cx, sx = wp.cos(pose[2]), wp.sin(pose[2])
    mid_x = (body[0] + body[1]) / 2.0
    hx, hy = (body[1] - body[0]) / 2.0 + margin, body[3] + margin
    best = float(5.0)
    for i in range(sizes.shape[0]):
        rect, size = boxes[env, i], sizes[i]
        if active[env, i] and rect[2] - size[3] / 2.0 <= body_top + margin:
            dx, dy = rect[0] - pose[0] - mid_x * cx, rect[1] - pose[1] - mid_x * sx
            cb, sb = wp.cos(rect[3]), wp.sin(rect[3])
            cr, sr = wp.abs(cx * cb + sx * sb), wp.abs(sx * cb - cx * sb)
            bx, by = size[1] / 2.0, size[2] / 2.0
            separation = wp.max(
                wp.max(wp.abs(dx * cx + dy * sx) - hx - bx * cr - by * sr,
                       wp.abs(-dx * sx + dy * cx) - hy - bx * sr - by * cr),
                wp.max(wp.abs(dx * cb + dy * sb) - bx - hx * cr - hy * sr,
                       wp.abs(-dx * sb + dy * cb) - by - hx * sr - hy * cr),
            )
            best = wp.min(best, separation)
    clearance[env, candidate, step] = best


class RecoveryTaskSignals(MixedTaskSignals):
    """Evaluate forward continuations for reward and termination, outside the Actor observations."""

    metric_prefix = "Recovery"

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.reverse = torch.zeros_like(self.travel)
        self.exit_heading = self.travel.new_tensor([layout.witness[-1, 2] for layout in env.layouts])
        weights, switches = preview_curves(11)
        if env.cfg.safe_handoff.enabled:
            weights, switches = weights[:1], switches[:1]
            self.reverse_out_depth = self.travel.new_tensor([layout.reverse_out_depth_m for layout in env.layouts])
            self.backed_out = torch.zeros_like(self.collision)
            self.steering_joint_ids, _ = env.scene["robot"].find_joints(
                env.cfg.actions.ackermann.steering_joint_names, preserve_order=True
            )
        self.weights = self.travel.new_tensor(weights)
        self.switches = self.travel.new_tensor(switches)
        self.distance = torch.linspace(0, PREVIEW_M, 37, device=env.device)
        self.sizes = wp.from_torch(env.catalog["shapes"], dtype=wp.vec4)

    def reset(self, env_ids=None):
        ids = slice(None) if env_ids is None else env_ids
        env = self._env
        if env.cfg.safe_handoff.enabled:
            ended = (self.success[ids] | self.collision[ids] | self.out_of_region[ids]
                     | env.termination_manager.time_outs[ids])
            completed = ended & (env.common_step_counter > self._episode_start_step[ids])
            straight = self.success[ids][completed]
            backed_out = self.backed_out[ids][completed]
            slot = self.reverse_out_depth[self.prior_current_layout[ids][completed]] > 0.0
            self.backed_out[ids] = False
        super().reset(env_ids)
        if env.cfg.safe_handoff.enabled:
            env.extras["qcar_completed"]["straight_handoff"] = straight
            env.extras["qcar_completed"]["backed_out"] = backed_out
            env.extras["log"]["Recovery/straight_handoff_rate"] = straight.float()
            if backed_out[slot].numel():
                env.extras["log"]["Recovery/backed_out_rate"] = backed_out[slot].float()
        self.reverse[ids] = 0

    def _forward_sweep(self, env, xy, yaw, boxes, active, margin, device, stream):
        ackermann = env.action_manager.get_term("ackermann")
        curvature = torch.where(
            self.weights[None] >= 0, ackermann._curvature_left[:, None], ackermann._curvature_right[:, None]
        ) * self.weights
        turn = torch.minimum(self.switches[:, None], self.distance)
        forward = candidate_poses(curvature, turn)
        tangent = self.distance - turn
        x = forward[..., 0] + tangent * forward[..., 2].cos()
        y = forward[..., 1] + tangent * forward[..., 2].sin()
        c, s = yaw[:, None, None].cos(), yaw[:, None, None].sin()
        poses = torch.stack((xy[:, None, None, 0] + c * x - s * y, xy[:, None, None, 1] + s * x + c * y,
                             yaw[:, None, None] + forward[..., 2]), dim=-1).contiguous()
        clearance = torch.empty(poses.shape[:-1], device=env.device)
        wp.launch(
            _sweep_sat, dim=tuple(clearance.shape), device=device, stream=stream,
            inputs=[wp.from_torch(poses, dtype=wp.vec3), boxes, self.sizes, active,
                    wp.vec4(*BODY), BODY_TOP, margin, wp.from_torch(clearance)],
        )
        reachable = (clearance > 0.0).cumprod(dim=-1)
        distance = (reachable * self.distance).amax(dim=-1)
        change = angle_error(poses[..., -1, 2], env.catalog["start"][env.layout_idx, 2:3]).abs()
        return distance, change, clearance[:, 0, 0] + margin

    def __call__(
        self, env, heading_tolerance_rad, required_clearance_m, max_scan_age_s,
        handoff_speed_mps, handoff_max_steering_rad, handoff_steps,
    ):
        env.extras.pop("log", None)
        env.extras.pop("qcar_completed", None)
        self.collision.copy_(self._contacts.take())
        scan = self._lidar.data
        self.fresh = _fresh_lidar(self._lidar, max_scan_age_s)
        near = ~scan.valid_mask & (scan.distances == self._lidar.cfg.min_range_m)
        self.known = scan.distances.isfinite() & (scan.valid_mask | near | (scan.distances == self.max_range))
        self.distances = torch.where(self.known & ~near, scan.distances.clamp(0.0, self.max_range), 0.0)
        self._front = None

        robot = env.scene["robot"].data
        xy = robot.root_link_pos_w[:, :2] - env.scene.env_origins[:, :2]
        yaw = robot.heading_w
        exit_yaw = self.exit_heading[env.layout_idx]
        self.heading_error = angle_error(exit_yaw, yaw).abs()
        prior_error = angle_error(exit_yaw, self.previous_yaw).abs()
        self.heading_progress = (prior_error - self.heading_error) / math.pi
        speed = robot.root_link_lin_vel_b[:, 0]
        delta = xy - self.previous_xy
        # Measure reverse at the rear axle, excluding body-center motion from yaw.
        direction = torch.stack((yaw.cos(), yaw.sin()), dim=-1)
        previous_direction = torch.stack((self.previous_yaw.cos(), self.previous_yaw.sin()), dim=-1)
        rear_delta = delta + REAR_X * (direction - previous_direction)
        self.reverse.add_((-(rear_delta * direction).sum(dim=-1)).clamp_min(0.))
        self.previous_xy.copy_(xy)
        self.previous_yaw.copy_(yaw)
        self.travel.add_(rear_delta.norm(dim=-1))
        gear = torch.where(speed.abs() > 0.06, speed.sign(), self.previous_gear)
        self.changes.add_((gear != self.previous_gear) & (self.previous_gear != 0))
        self.previous_gear.copy_(gear)

        self.out_of_region.copy_((xy.abs().amax(dim=-1) > BOUNDS) & ~self.collision)
        settings = env.cfg.safe_handoff
        device = wp.device_from_torch(env.device)
        stream = wp.stream_from_torch(torch.cuda.current_stream(env.device)) if device.is_cuda else None
        boxes = wp.from_torch(env.catalog["poses"][env.layout_idx], dtype=wp.vec4)
        active = wp.from_torch(env.catalog["active"][env.layout_idx])
        margin = settings.margin_m if settings.enabled else MARGIN
        distance, exit_turn, clearance = self._forward_sweep(env, xy, yaw, boxes, active, margin, device, stream)
        self.minimum_clearance.copy_(torch.minimum(self.minimum_clearance, clearance))
        allowed = ~(self.collision | self.out_of_region)
        reversed_enough = self.reverse >= MIN_REVERSE_M
        if settings.enabled:
            depth = self.reverse_out_depth[env.layout_idx]
            slot = depth > 0.0
            outward = torch.stack((exit_yaw.cos(), exit_yaw.sin()), dim=-1)
            retreat = ((xy - self.reset_xy) * outward).sum(dim=-1)
            pointing_in = -self.heading_error.cos()
            overhang = torch.maximum(BODY[0] * pointing_in, BODY[1] * pointing_in)
            overhang += BODY[3] * self.heading_error.sin().abs()
            out_of_slot = retreat >= depth + overhang + margin
            self.backed_out |= slot & out_of_slot & allowed
            ready_to_turn = ~slot | out_of_slot
            straight_distance = distance[:, 0]
            self.exit_corridor_clear = straight_distance >= PREVIEW_M - 1.0e-5
            pose_ready = allowed & reversed_enough & ready_to_turn & self.exit_corridor_clear
            pose_ready &= self.heading_error <= heading_tolerance_rad
            linear_speed = robot.root_link_lin_vel_b[:, :2].norm(dim=-1)
            yaw_rate = robot.root_link_ang_vel_b[:, 2].abs()
            steering = robot.joint_pos[:, self.steering_joint_ids].abs().amax(dim=-1)
            steering_command = env.action_manager.get_term("ackermann").processed_actions[:, 1].abs()
            steering_error = torch.maximum(steering, steering_command)
            settled = (linear_speed <= handoff_speed_mps) & (yaw_rate <= settings.max_yaw_rate_rad_s)
            handoff = pose_ready & self.fresh & settled & (steering_error <= handoff_max_steering_rad)
        else:
            turned = angle_error(yaw, env.catalog["start"][env.layout_idx, 2]).abs()
            candidates = (distance >= PREVIEW_M - 1.0e-5) & (exit_turn >= MIN_TURN_RAD)
            self.exit_corridor_clear = candidates.any(dim=-1)
            handoff = allowed & self.exit_corridor_clear & reversed_enough & (turned >= TURN_TOLERANCE_RAD * 2)
            handoff &= self.fresh & (speed >= -handoff_speed_mps)
        self._handoff_steps.copy_(torch.where(handoff, self._handoff_steps + 1, 0))
        self.success.copy_(handoff & (self._handoff_steps >= handoff_steps))
        return self.collision


@configclass
class RecoveryPolicyCfg(MixedPolicyCfg):
    goal = None


@configclass
class RecoveryObservationsCfg(MixedObservationsCfg):
    policy: RecoveryPolicyCfg = RecoveryPolicyCfg()
    privileged: MixedPrivilegedCfg = MixedPrivilegedCfg(state=ObsTerm(func=privileged, params={"include_goal": False}))


@configclass
class RecoveryRewardsCfg(RewardsCfg):
    heading_progress = RewardsCfg().heading_progress.replace(func=heading_progress)


@configclass
class RecoveryTerminationsCfg(MixedTerminationsCfg):
    collision = MixedTerminationsCfg().collision.replace(func=RecoveryTaskSignals)
    collision.params["max_scan_age_s"] = MAX_SCAN_AGE_S
    collision.params["handoff_steps"] = 3


@configclass
class RecoverySceneCfg(MixedSceneCfg):
    lidar = RecoveryLidarCfg(prim_path=QCarV1SceneCfg().lidar.prim_path, offset=QCarV1SceneCfg().lidar.offset)


@configclass
class QCarRecoveryEnvCfg(QCarMixedEnvCfg):
    scene: RecoverySceneCfg = RecoverySceneCfg(num_envs=16, env_spacing=8.0)
    observations: RecoveryObservationsCfg = RecoveryObservationsCfg()
    rewards: RecoveryRewardsCfg = RecoveryRewardsCfg()
    terminations: RecoveryTerminationsCfg = RecoveryTerminationsCfg()
    safe_handoff: SafeHandoffCfg = SafeHandoffCfg()
    environment: EnvironmentCfg = EnvironmentCfg(
        enabled_types=(*RECOVERY_TYPES, *REVERSE_OUT_TYPES), layout_seed=42, variants_per_type=8,
        evaluation_class="feasible", group_weights=(0.40, 0.23, 0.10, 0.10, 0., 0.17),
        type_weights={"A10": 4.0, "B12": 3.0},
    )
    perception: PerceptionCfg = PerceptionCfg(footprint_aware=False, swept_footprint=False)
    # Raw bin coverage varies in the old log. These ranges approximate it, pending live replay calibration.
    domain: DomainCfg = DomainCfg(lidar_dropout=(0.20, 0.27), lidar_delay_steps=(1, 5))


class QCarRecoveryEnv(QCarMixedEnv):
    build_layout_bank = staticmethod(recovery_layout_bank)

    def __init__(self, cfg: QCarRecoveryEnvCfg, **kwargs):
        options = cfg.safe_handoff
        if options.enabled:
            if not (MARGIN <= options.margin_m < math.inf
                    and 0.0 < options.max_yaw_rate_rad_s < math.inf
                    and 0.0 < cfg.terminations.collision.params["handoff_speed_mps"] < math.inf
                    and 0.0 < cfg.terminations.collision.params["handoff_max_steering_rad"] < math.inf):
                raise ValueError("Invalid straight handoff margin or stability thresholds.")
            self.build_layout_bank = partial(recovery_layout_bank, straight_margin_m=options.margin_m)
        super().__init__(cfg, **kwargs)

    def step(self, action):
        age_limit = self.cfg.terminations.collision.params["max_scan_age_s"]
        ready = _fresh_lidar(self.scene["lidar"], age_limit)
        return super().step(torch.where(ready[:, None], action.to(self.device), 0.0))
