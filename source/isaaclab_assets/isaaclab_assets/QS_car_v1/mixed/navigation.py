"""V2 waypoint-free recovery for a forward planner + NMPC.

Privileged geometry and the approximate cost field are used only by reward
and termination. The actor retains the measured onboard observation interface.
"""
import math

import numpy as np
import torch
import warp as wp

from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.utils import configclass

from ..mdp.task_state import task_signals
from .env import EnvironmentCfg, PerceptionCfg
from .generalized import GeneralizedSignals, GeneralizedRewardsCfg, QCarGeneralizedRecoveryEnvCfg, QCarGeneralizedRecoveryEnv
from .generalized_layouts import HANDOFF_MARGIN, SAMPLE_PAD
from .layouts import BODY, BODY_TOP, BOUNDS, REAR_X, RADIUS
from .navigation_layouts import (COST_CAP, GRID, HALF, SIDE, YAW_BINS, HORIZON,
                                 EXIT_RADIUS, MIN_DISPLACEMENT, RETURN_RADIUS, RETURN_ANGLE,
                                 CURVES, TYPES, forward_templates, navigation_bank)
from .recovery import RecoveryTerminationsCfg, _fresh_lidar, _sweep_sat


class NavigationSignals(GeneralizedSignals):
    metric_prefix = "NavigationRecovery"

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.field = torch.as_tensor(
            np.stack([layout.cost_field for layout in env.layouts]),
            device=env.device, dtype=torch.float32)
        self.templates = torch.as_tensor(forward_templates(), device=env.device)
        self.template_curves = torch.as_tensor(
            np.array([(a,b) for a in CURVES for b in CURVES]),
            device=env.device, dtype=torch.float32)
        self.distance = torch.linspace(0., HORIZON, self.templates.shape[1], device=env.device)
        self.cost = torch.zeros_like(self.travel)
        self.cost_delta = torch.zeros_like(self.travel)
        self.nav_delta = torch.zeros_like(self.travel)
        self.switch_event = torch.zeros_like(self.travel)
        self.ever_navigable = torch.zeros_like(self.collision)
        self.max_navigability = torch.zeros_like(self.travel)

    def reset(self, env_ids=None):
        ids = slice(None) if env_ids is None else env_ids
        env = self._env
        completed = ((self.success[ids] | self.collision[ids] | self.out_of_region[ids]
                      | env.termination_manager.time_outs[ids])
                     & (env.common_step_counter > self._episode_start_step[ids]))
        ever = self.ever_navigable[ids][completed].clone()
        best = self.max_navigability[ids][completed].clone()
        super().reset(env_ids)
        env.extras["qcar_completed"]["ever_navigable"] = ever
        env.extras["qcar_completed"]["max_navigability"] = best
        env.extras["log"][f"{self.metric_prefix}/ever_navigable_rate"] = ever.float()
        env.extras["log"][f"{self.metric_prefix}/max_navigability"] = best
        for tensor in (self.cost, self.cost_delta, self.nav_delta, self.switch_event,
                       self.ever_navigable, self.max_navigability):
            tensor[ids] = 0

    def _cost_at(self, xy, yaw):
        # Trilinear interpolation, with periodic yaw. This is a shaping
        # heuristic, not a collision or reachability certificate.
        x, y = (xy / GRID + HALF).unbind(dim=-1)
        z = yaw.remainder(2*math.pi) * YAW_BINS / (2*math.pi)
        i, j, k = x.floor().long(), y.floor().long(), z.floor().long()
        fx, fy, fz = x-i, y-j, z-k
        value = torch.zeros_like(x)
        for dx in (0,1):
            for dy in (0,1):
                for dz in (0,1):
                    ix, iy = i+dx, j+dy
                    valid = (ix >= 0) & (ix < SIDE) & (iy >= 0) & (iy < SIDE)
                    c = self.field[self._env.layout_idx, ix.clamp(0,SIDE-1),
                                   iy.clamp(0,SIDE-1), (k+dz).remainder(YAW_BINS)]
                    c = torch.where(valid, c, COST_CAP)
                    value += c * (fx if dx else 1-fx) * (fy if dy else 1-fy) * (fz if dz else 1-fz)
        return value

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
        changed = (gear != self.previous_gear) & (self.previous_gear != 0)
        self.changes.add_(changed)
        self.previous_gear.copy_(gear)
        self.previous_xy.copy_(xy)
        self.previous_yaw.copy_(yaw)
        self.out_of_region.copy_((xy.abs().amax(dim=-1) > BOUNDS) & ~self.collision)


        action = env.action_manager.get_term("ackermann")
        local = self.templates[None]
        c, s = yaw[:,None,None].cos(), yaw[:,None,None].sin()
        x, y, a = local.unbind(dim=-1)
        poses = torch.stack((xy[:,None,None,0]+c*x-s*y,
                             xy[:,None,None,1]+s*x+c*y,
                             yaw[:,None,None]+a), dim=-1).contiguous()
        clearance = torch.empty(poses.shape[:-1], device=env.device)
        device = wp.device_from_torch(env.device)
        stream = wp.stream_from_torch(torch.cuda.current_stream(env.device)) if device.is_cuda else None
        wp.launch(_sweep_sat, dim=tuple(clearance.shape), device=device, stream=stream,
                  inputs=[wp.from_torch(poses, dtype=wp.vec3),
                          wp.from_torch(env.catalog["poses"][env.layout_idx], dtype=wp.vec4),
                          self.sizes, wp.from_torch(env.catalog["active"][env.layout_idx]),
                          wp.vec4(*BODY), BODY_TOP, HANDOFF_MARGIN+SAMPLE_PAD,
                          wp.from_torch(clearance)])
        valid = (clearance > 0.) & (poses[...,:2].abs().amax(dim=-1) < BOUNDS-.30)
        # Respect actual joint curvature bounds; never certify an unavailable arc.
        live = ((self.template_curves[None] <= action._curvature_left[:,None,None]+1e-6)
                & (self.template_curves[None] >= -action._curvature_right[:,None,None]-1e-6)).all(dim=-1)
        spawn = env.catalog["start"][env.layout_idx]
        from_spawn = (poses[...,:2]-spawn[:,None,None,:2]).norm(dim=-1)
        heading = poses[...,2]-spawn[:,None,None,2]
        revisit = (from_spawn < RETURN_RADIUS) & (torch.atan2(heading.sin(),heading.cos()).abs() < RETURN_ANGLE)
        left = (~revisit).long().cummax(dim=-1).values.bool()
        no_return = ~(left & revisit).any(dim=-1)
        displacement = (poses[:,:,-1,:2]-xy[:,None,:]).norm(dim=-1)
        useful = (from_spawn[:,:,-1] >= EXIT_RADIUS) & (displacement >= MIN_DISPLACEMENT) & no_return & live
        reachable = valid.cumprod(dim=-1)
        distance = (reachable * self.distance).amax(dim=-1)
        safe_options = valid.all(dim=-1) & useful
        self.exit_corridor_clear = safe_options.any(dim=-1)
        # Partial path progress plus diversity, without preferring straight.
        best = torch.where(useful, distance, 0.).amax(dim=-1) / HORIZON
        score = .85*best + .15*safe_options.float().mean(dim=-1)
        self.actual_traversable.copy_(best)
        self.minimum_clearance.copy_(torch.minimum(self.minimum_clearance,
                                     clearance[:,0,0]+HANDOFF_MARGIN+SAMPLE_PAD))
        self.ever_navigable |= self.exit_corridor_clear
        self.max_navigability.copy_(torch.maximum(self.max_navigability, score))

        cost = self._cost_at(xy,yaw)
        # Signed differences: no reward for staying at the same state.
        # Do not award a positive shaping jump on a collision/out-of-region.
        allowed = ~(self.collision | self.out_of_region)
        self.cost_delta.copy_(torch.where(self.initialized & allowed,
                                          (self.cost-cost)/COST_CAP, 0.))
        self.nav_delta.copy_(torch.where(self.initialized & allowed, score-self.phi, 0.))
        self.switch_event.copy_((changed & (self.cost_delta <= 0.)).float())
        self.cost.copy_(cost)
        self.phi.copy_(score)
        self.initialized.fill_(True)
        self.stationary.copy_(torch.where(speed.abs() < .03, self.stationary+env.step_dt, 0.))

        # Settled measured handoff, not a mandatory turn or reverse maneuver.
        handoff = allowed & self.exit_corridor_clear & self.fresh
        handoff &= robot.root_link_lin_vel_b[:,:2].norm(dim=-1) <= handoff_speed_mps
        handoff &= robot.root_link_ang_vel_b[:,2].abs() <= env.cfg.safe_handoff.max_yaw_rate_rad_s
        steering = robot.joint_pos[:,self.steering_joint_ids].abs().amax(dim=-1)
        handoff &= torch.maximum(steering,action.processed_actions[:,1].abs()) <= handoff_max_steering_rad
        self._handoff_steps.copy_(torch.where(handoff,self._handoff_steps+new_scan.long(),0))
        self.success.copy_(handoff & (self._handoff_steps >= handoff_steps))
        return self.collision


def cost_progress(env):
    return task_signals(env).cost_delta / env.step_dt


def nav_progress(env):
    return task_signals(env).nav_delta / env.step_dt


def unnecessary_switch(env):
    return task_signals(env).switch_event / env.step_dt


@configclass
class NavigationRewardsCfg(GeneralizedRewardsCfg):
    traversability_progress = None
    recovery_cost_progress = RewTerm(func=cost_progress, weight=40.)
    navigability_progress = RewTerm(func=nav_progress, weight=5.)
    gear_switch_penalty = RewTerm(func=unnecessary_switch, weight=-.2)


@configclass
class NavigationTerminationsCfg(RecoveryTerminationsCfg):
    collision = RecoveryTerminationsCfg().collision.replace(func=NavigationSignals)


@configclass
class QCarNavigationRecoveryEnvCfg(QCarGeneralizedRecoveryEnvCfg):
    rewards: NavigationRewardsCfg = NavigationRewardsCfg()
    terminations: NavigationTerminationsCfg = NavigationTerminationsCfg()
    environment: EnvironmentCfg = EnvironmentCfg(
        enabled_types=TYPES, variants_per_type=8, layout_seed=42,
        evaluation_class="feasible", group_weights=(.2,.2,.15,.2,0.,.25),
    )
    perception: PerceptionCfg = PerceptionCfg(
        footprint_aware=True, swept_footprint=True, horizon_m=.90, samples=37,
    )

    def __post_init__(self):
        super().__post_init__()
        # Short onboard-only history for delayed scans and motor reversal.
        # This is not a persistent occupancy map.
        self.observations.policy.history_length = 4
        self.observations.policy.flatten_history_dim = True


class QCarNavigationRecoveryEnv(QCarGeneralizedRecoveryEnv):
    build_layout_bank = staticmethod(navigation_bank)
