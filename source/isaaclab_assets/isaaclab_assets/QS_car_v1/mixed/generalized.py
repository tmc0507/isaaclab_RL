"""Generalized waypoint-free recovery; continuous Ackermann PPO."""
import math

import torch
import warp as wp

from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.utils import configclass

from ..mdp.task_state import task_signals
from .env import EnvironmentCfg, PerceptionCfg
from .generalized_layouts import HANDOFF_M, HANDOFF_MARGIN, SAMPLE_PAD, TYPES, procedural_bank
from .layouts import BODY, BODY_TOP, BOUNDS, REAR_X
from .measured import QCarMeasuredRecoveryEnvCfg
from .perception import candidate_poses
from .recovery import (
    RecoveryTaskSignals, RecoveryTerminationsCfg, RecoveryRewardsCfg,
    QCarRecoveryEnv, SafeHandoffCfg, _fresh_lidar, _sweep_sat,
)


class GeneralizedSignals(RecoveryTaskSignals):
    metric_prefix = "GeneralizedRecovery"

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.distance = torch.linspace(0., HANDOFF_M, 49, device=env.device)
        self.phi = torch.zeros_like(self.travel)
        self.progress = torch.zeros_like(self.travel)
        self.initialized = torch.zeros_like(self.collision)
        self.steering_joint_ids, _ = env.scene["robot"].find_joints(
            env.cfg.actions.ackermann.steering_joint_names, preserve_order=True
        )

    def reset(self, env_ids=None):
        ids = slice(None) if env_ids is None else env_ids
        super().reset(env_ids)
        self.phi[ids] = 0.
        self.progress[ids] = 0.
        self.initialized[ids] = False

    def __call__(self, env, heading_tolerance_rad, required_clearance_m,
                 max_scan_age_s, handoff_speed_mps, handoff_max_steering_rad, handoff_steps):
        env.extras.pop("log", None)
        env.extras.pop("qcar_completed", None)
        self.collision.copy_(self._contacts.take())
        scan = self._lidar.data
        self.fresh = _fresh_lidar(self._lidar, max_scan_age_s)
        new_scan = scan.scan_sequence != self._last_scan_sequence
        self._last_scan_sequence.copy_(scan.scan_sequence)
        near = ~scan.valid_mask & (scan.distances == self._lidar.cfg.min_range_m)
        self.known = scan.distances.isfinite() & (scan.valid_mask | near | (scan.distances == self.max_range))
        self.distances = torch.where(self.known & ~near, scan.distances.clamp(0., self.max_range), 0.)
        self._front = None
        robot = env.scene["robot"].data
        xy = robot.root_link_pos_w[:, :2] - env.scene.env_origins[:, :2]
        yaw = robot.heading_w
        speed = robot.root_link_lin_vel_b[:, 0]
        direction = torch.stack((yaw.cos(), yaw.sin()), dim=-1)
        prior_direction = torch.stack((self.previous_yaw.cos(), self.previous_yaw.sin()), dim=-1)
        rear_delta = xy - self.previous_xy + REAR_X * (direction - prior_direction)
        self.travel.add_(rear_delta.norm(dim=-1))
        self.reverse.add_((-(rear_delta * direction).sum(dim=-1)).clamp_min(0.))
        gear = torch.where(speed.abs() > 0.06, speed.sign(), self.previous_gear)
        self.changes.add_((gear != self.previous_gear) & (self.previous_gear != 0))
        self.previous_gear.copy_(gear)
        self.previous_xy.copy_(xy)
        self.previous_yaw.copy_(yaw)
        self.out_of_region.copy_((xy.abs().amax(dim=-1) > BOUNDS) & ~self.collision)

        # Ground truth is used only for training reward/termination, never policy input.
        action = env.action_manager.get_term("ackermann")
        weights = xy.new_tensor((0., -0.5, 0.5, -1., 1.))
        k = torch.where(weights[None] >= 0, action._curvature_left[:, None],
                        action._curvature_right[:, None]) * weights
        local = candidate_poses(k, self.distance)
        c, s = yaw[:, None, None].cos(), yaw[:, None, None].sin()
        x, y, a = local.unbind(dim=-1)
        poses = torch.stack((xy[:, None, None, 0] + c*x - s*y,
                             xy[:, None, None, 1] + s*x + c*y,
                             yaw[:, None, None] + a), dim=-1).contiguous()
        clearance = torch.empty(poses.shape[:-1], device=env.device)
        device = wp.device_from_torch(env.device)
        stream = wp.stream_from_torch(torch.cuda.current_stream(env.device)) if device.is_cuda else None
        wp.launch(_sweep_sat, dim=tuple(clearance.shape), device=device, stream=stream,
                  inputs=[wp.from_torch(poses, dtype=wp.vec3),
                          wp.from_torch(env.catalog["poses"][env.layout_idx], dtype=wp.vec4),
                          self.sizes, wp.from_torch(env.catalog["active"][env.layout_idx]),
                          wp.vec4(*BODY), BODY_TOP, HANDOFF_MARGIN + SAMPLE_PAD,
                          wp.from_torch(clearance)])
        valid = (clearance > 0.) & (poses[..., :2].abs().amax(dim=-1) < BOUNDS - 0.30)
        prefix = valid.cumprod(dim=-1)
        distance = (prefix * self.distance).amax(dim=-1)
        self.minimum_clearance.copy_(torch.minimum(self.minimum_clearance,
                                     clearance[:, 0, 0] + HANDOFF_MARGIN + SAMPLE_PAD))
        # Blend straight and curved continuation to avoid a purely straight
        # shaping signal. Straight handoff is intentionally stricter.
        score = (0.7 * distance[:, 0] + 0.3 * distance.amax(dim=-1)) / HANDOFF_M
        self.progress.copy_(torch.where(self.initialized, score - self.phi, 0.))
        self.phi.copy_(score)
        self.initialized.fill_(True)
        self.actual_traversable.copy_(distance[:, 0] / HANDOFF_M)
        self.exit_corridor_clear = distance[:, 0] >= HANDOFF_M - 1e-5
        allowed = ~(self.collision | self.out_of_region)
        handoff = allowed & self.exit_corridor_clear & self.fresh & (self.travel >= 0.08)
        # Preserve the measured V0 settled handoff contract, without its
        # mandatory reverse distance, slot or hidden exit heading.
        handoff &= robot.root_link_lin_vel_b[:, :2].norm(dim=-1) <= handoff_speed_mps
        handoff &= robot.root_link_ang_vel_b[:, 2].abs() <= env.cfg.safe_handoff.max_yaw_rate_rad_s
        actual_steering = robot.joint_pos[:, self.steering_joint_ids].abs().amax(dim=-1)
        handoff &= torch.maximum(actual_steering, action.processed_actions[:, 1].abs()) <= handoff_max_steering_rad
        self._handoff_steps.copy_(torch.where(handoff, self._handoff_steps + new_scan.long(), 0))
        self.success.copy_(handoff & (self._handoff_steps >= handoff_steps))
        return self.collision


def traversability_progress(env):
    return task_signals(env).progress / env.step_dt


@configclass
class GeneralizedRewardsCfg(RecoveryRewardsCfg):
    heading_progress = None
    front_clearance_progress = None
    exit_forward_speed = None
    traversability_progress = RewTerm(func=traversability_progress, weight=30.)
    collision_penalty = RecoveryRewardsCfg().collision_penalty.replace(weight=-100.)
    success_reward = RecoveryRewardsCfg().success_reward.replace(weight=100.)


@configclass
class GeneralizedTerminationsCfg(RecoveryTerminationsCfg):
    collision = RecoveryTerminationsCfg().collision.replace(func=GeneralizedSignals)


@configclass
class QCarGeneralizedRecoveryEnvCfg(QCarMeasuredRecoveryEnvCfg):
    rewards: GeneralizedRewardsCfg = GeneralizedRewardsCfg()
    terminations: GeneralizedTerminationsCfg = GeneralizedTerminationsCfg()
    environment: EnvironmentCfg = EnvironmentCfg(
        enabled_types=TYPES, variants_per_type=16, layout_seed=42,
        evaluation_class="feasible", group_weights=(0.2, 0.2, 0.15, 0.2, 0., 0.25),
    )
    perception: PerceptionCfg = PerceptionCfg(
        footprint_aware=True, swept_footprint=True, horizon_m=0.90, samples=37,
    )
    # Disable only the legacy task logic; inherit the measured hardware profile,
    # including its sensor classes, motor response, noise and delivery delay.
    safe_handoff: SafeHandoffCfg = SafeHandoffCfg(enabled=False)


class QCarGeneralizedRecoveryEnv(QCarRecoveryEnv):
    build_layout_bank = staticmethod(procedural_bank)

    def __init__(self, cfg, **kwargs):
        if cfg.safe_handoff.enabled:
            raise ValueError("Generalized recovery uses its own handoff; leave safe_handoff.enabled=false.")
        super().__init__(cfg, **kwargs)
