"""V4.2 local experiment: aligned, clear-front recovery handoff.

Waypoint is a direction command, not an arrival target. Actor observations,
actions and measured hardware remain unchanged. Offline cost and witnesses
are rebuilt for the stricter handoff; the gym task ID remains v4.
"""
import math

import numpy as np
import torch

from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.utils import configclass

from ..mdp.task_state import task_signals
from .goal_recovery import (
    GoalRecoverySignals, GoalRewardsCfg, GoalTerminationsCfg,
    QCarGoalRecoveryEnvCfg, QCarGoalRecoveryEnv,
)
from .navigation_layouts import COST_CAP
from .reorientation_cost import (
    LOCAL_GRID, LOCAL_HALF, LOCAL_SIDE, LOCAL_YAW_BINS,
    LOCAL_RADIUS, BLEND_WIDTH, build_local_cost,
)


from .reorientation_heading import waypoint_alignment, heading_potential
from .reorientation_handoff import handoff_geometry, forward_obstacle_cost
from .reorientation_aligned_layouts import aligned_goal_bank


class ReorientationSignals(GoalRecoverySignals):
    metric_prefix = "WaypointRecovery"

    def __init__(self,cfg,env):
        super().__init__(cfg,env)
        self.waypoint_phi = torch.zeros_like(self.travel)
        self.waypoint_delta = torch.zeros_like(self.travel)
        self.waypoint_cos = torch.zeros_like(self.travel)
        self.front_clearance_m = torch.zeros_like(self.travel)
        self.front_score = torch.zeros_like(self.travel)
        self.front_delta = torch.zeros_like(self.travel)
        self.front_obstacle_cost = torch.zeros_like(self.travel)
        self.ever_aligned = torch.zeros_like(self.collision)
        self.local_field = None
        if env.cfg.local_cost_enabled:
            print(f"[QCar V4] Building fine local cost for {len(env.layouts)} layouts",flush=True)
            fields=[]
            for i,layout in enumerate(env.layouts):
                fields.append(build_local_cost(layout))
                if (i+1)%16==0 or i+1==len(env.layouts):
                    print(f"[QCar V4] Fine cost {i+1}/{len(env.layouts)}",flush=True)
            self.local_field = torch.as_tensor(np.stack(fields),device=env.device,dtype=torch.float32)

    def reset(self,env_ids=None):
        ids = slice(None) if env_ids is None else env_ids
        env = self._env
        completed = ((self.success[ids] | self.collision[ids] | self.out_of_region[ids]
                      | env.termination_manager.time_outs[ids])
                     & (env.common_step_counter > self._episode_start_step[ids]))
        angle = self.waypoint_cos[ids].clamp(-1.,1.).acos()*180./math.pi
        success_angle = angle[completed & self.success[ids]].clone()
        terminal_angle = angle[completed].clone()
        terminal_front = self.front_clearance_m[ids][completed].clone()
        ever_aligned = self.ever_aligned[ids][completed].clone()
        success_front = self.front_clearance_m[ids][completed & self.success[ids]].clone()
        super().reset(env_ids)
        env.extras["qcar_completed"]["final_front_clearance_m"] = terminal_front
        env.extras["qcar_completed"]["ever_aligned"] = ever_aligned
        env.extras["log"][f"{self.metric_prefix}/final_front_clearance_m"] = terminal_front
        env.extras["log"][f"{self.metric_prefix}/ever_aligned_rate"] = ever_aligned.float()
        if success_front.numel():
            env.extras["log"][f"{self.metric_prefix}/success_front_clearance_m"] = success_front
        self.ever_aligned[ids] = False
        for tensor in (self.front_clearance_m, self.front_score, self.front_delta, self.front_obstacle_cost):
            tensor[ids] = 0.
        env.extras["qcar_completed"]["final_waypoint_error_deg"] = terminal_angle
        env.extras["log"][f"{self.metric_prefix}/final_waypoint_error_deg"] = terminal_angle
        if success_angle.numel():
            env.extras["log"][f"{self.metric_prefix}/success_waypoint_error_deg"] = success_angle
            env.extras["log"][f"{self.metric_prefix}/success_aligned_45_rate"] = (success_angle<=45.).float()
        for tensor in (self.waypoint_phi,self.waypoint_delta,self.waypoint_cos):
            tensor[ids]=0.

    def _cost_at(self,xy,yaw):
        coarse = super()._cost_at(xy,yaw)
        if self.local_field is None:
            return coarse
        offset = xy-self._env.catalog["start"][self._env.layout_idx,:2]
        x,y = (offset/LOCAL_GRID+LOCAL_HALF).unbind(dim=-1)
        z = yaw.remainder(2*math.pi)*LOCAL_YAW_BINS/(2*math.pi)
        i,j,k = x.floor().long(),y.floor().long(),z.floor().long()
        fx,fy,fz = x-i,y-j,z-k
        total = torch.zeros_like(coarse)
        support = torch.zeros_like(coarse)
        for dx in (0,1):
            for dy in (0,1):
                for dz in (0,1):
                    ix,iy = i+dx,j+dy
                    inside = (ix>=0)&(ix<LOCAL_SIDE)&(iy>=0)&(iy<LOCAL_SIDE)
                    c = self.local_field[self._env.layout_idx,ix.clamp(0,LOCAL_SIDE-1),
                                         iy.clamp(0,LOCAL_SIDE-1),(k+dz)%LOCAL_YAW_BINS]
                    valid = inside & (c<COST_CAP)
                    w = (fx if dx else 1-fx)*(fy if dy else 1-fy)*(fz if dz else 1-fz)
                    w = w*valid.float()
                    total += w*c
                    support += w
        fine = total/support.clamp_min(1e-6)
        blend = ((LOCAL_RADIUS-offset.abs().amax(dim=-1))/BLEND_WIDTH).clamp(0.,1.)
        blend *= support.clamp(0.,1.)
        return torch.lerp(coarse,fine,blend).clamp(0.,COST_CAP)

    def _handoff_geometry(self, xy, yaw, goal, straight_m, score, allowed, speed, action):
        cosine, front_score, qualified = handoff_geometry(
            xy, yaw, goal, straight_m, self.exit_corridor_clear)
        self.front_delta.copy_(torch.where(self.initialized & allowed,
                                          front_score - self.front_score, 0.))
        self.front_score.copy_(front_score)
        self.front_clearance_m.copy_(straight_m)
        self.front_obstacle_cost.copy_(torch.where(allowed, forward_obstacle_cost(
            straight_m, speed, action.processed_actions[:, 0], action.cfg.max_velocity), 0.))
        self.ever_aligned |= allowed & qualified
        # Continue monitoring progress after ordinary V4 navigability is reached.
        monitor_score = .50 * score + .30 * ((cosine + 1.) / 2.) + .20 * front_score
        return monitor_score, qualified

    def __call__(self,env,heading_tolerance_rad,required_clearance_m,
                 max_scan_age_s,handoff_speed_mps,handoff_max_steering_rad,handoff_steps):
        ready = self.initialized.clone()
        result = super().__call__(env,heading_tolerance_rad,required_clearance_m,
                                  max_scan_age_s,handoff_speed_mps,handoff_max_steering_rad,handoff_steps)
        robot = env.scene["robot"].data
        xy = robot.root_link_pos_w[:,:2]-env.scene.env_origins[:,:2]
        goal = env.catalog["goals"][env.layout_idx,0,:2]
        cosine = waypoint_alignment(xy,robot.heading_w,goal)
        potential = heading_potential(cosine,self.phi)
        allowed = ~(self.collision | self.out_of_region)
        self.waypoint_delta.copy_(torch.where(ready & allowed,potential-self.waypoint_phi,0.))
        self.waypoint_phi.copy_(potential)
        self.waypoint_cos.copy_(cosine)
        return result


def waypoint_heading_progress(env):
    return task_signals(env).waypoint_delta/env.step_dt


def waypoint_alignment_bonus(env):
    # One terminal bonus, never a reward for waiting or approaching the point.
    signals = task_signals(env)
    return signals.success.float()*signals.waypoint_cos.clamp_min(0.)/env.step_dt


def front_clearance_progress(env):
    return task_signals(env).front_delta / env.step_dt


def front_obstacle_penalty(env):
    # Positive magnitude; negative weight applies the penalty once.
    return task_signals(env).front_obstacle_cost


@configclass
class ReorientationRewardsCfg(GoalRewardsCfg):
    waypoint_heading_progress = RewTerm(func=waypoint_heading_progress,weight=20.)
    waypoint_alignment_bonus = RewTerm(func=waypoint_alignment_bonus,weight=30.)
    front_clearance_progress = RewTerm(func=front_clearance_progress,weight=15.)
    front_obstacle_penalty = RewTerm(func=front_obstacle_penalty,weight=-5.)


@configclass
class ReorientationTerminationsCfg(GoalTerminationsCfg):
    collision = GoalTerminationsCfg().collision.replace(func=ReorientationSignals)


@configclass
class QCarReorientationEnvCfg(QCarGoalRecoveryEnvCfg):
    rewards: ReorientationRewardsCfg = ReorientationRewardsCfg()
    terminations: ReorientationTerminationsCfg = ReorientationTerminationsCfg()
    # Disable the fine field only for an ablation; aligned handoff remains active.
    local_cost_enabled: bool = True


class QCarReorientationEnv(QCarGoalRecoveryEnv):
    build_layout_bank = staticmethod(aligned_goal_bank)
