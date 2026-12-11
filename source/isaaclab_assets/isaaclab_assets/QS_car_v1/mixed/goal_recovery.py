"""V3: measured goal-conditioned recovery; goal stays fixed in the map frame."""
import math
import numpy as np
import torch
import warp as wp

from isaaclab.managers import ObservationTermCfg as ObsTerm, RewardTermCfg as RewTerm
from isaaclab.utils import configclass
from .env import EnvironmentCfg
from ..mdp.task_state import task_signals
from .goal_progress import ProgressMonitor
from .recovery import RecoveryPolicyCfg, RecoveryObservationsCfg, RecoveryTerminationsCfg, _fresh_lidar, _sweep_sat
from .navigation import NavigationSignals, NavigationRewardsCfg, QCarNavigationRecoveryEnvCfg, QCarNavigationRecoveryEnv
from .goal_layouts import goal_bank, GOAL_TOL, FORWARD_CAP
from .navigation_layouts import GRID, HALF, SIDE, YAW_BINS, HORIZON, COST_CAP, EXIT_RADIUS, MIN_DISPLACEMENT, RETURN_RADIUS, RETURN_ANGLE, TYPES
from .generalized_layouts import HANDOFF_MARGIN, SAMPLE_PAD
from .layouts import BODY, BODY_TOP, BOUNDS, REAR_X


def relative_goal_features(env):
    """[body x, body y, distance, sin bearing, cos bearing], meters/radians.
    Goal is an external command; pose is dead reckoned from measured sensors.
    """
    target = env.catalog["goals"][env.layout_idx,0,:2]
    delta = target-env.odom[:,:2]
    yaw=env.odom[:,2]
    dx=delta[:,0]*yaw.cos()+delta[:,1]*yaw.sin()
    dy=-delta[:,0]*yaw.sin()+delta[:,1]*yaw.cos()
    distance=torch.hypot(dx,dy)
    bearing=torch.atan2(dy,dx)
    return torch.stack((dx,dy,distance,bearing.sin(),bearing.cos()),dim=-1)


class GoalRecoverySignals(NavigationSignals):
    metric_prefix = "GoalRecovery"

    def __init__(self,cfg,env):
        super().__init__(cfg,env)
        self.forward_field=torch.as_tensor(np.stack([l.forward_field for l in env.layouts]),
                                           device=env.device,dtype=torch.float32)
        self.monitor = ProgressMonitor(env.num_envs, env.step_dt, env.device)
        self.motion_rate = torch.zeros_like(self.travel)

    def reset(self, env_ids=None):
        ids = slice(None) if env_ids is None else env_ids
        super().reset(env_ids)
        self.monitor.reset(ids)
        self.motion_rate[ids] = 0.

    def _forward_at(self,poses):
        i=(poses[...,0]/GRID).round().long()+HALF
        j=(poses[...,1]/GRID).round().long()+HALF
        k=(poses[...,2]*YAW_BINS/(2*math.pi)).round().long().remainder(YAW_BINS)
        valid=(i>=0)&(i<SIDE)&(j>=0)&(j<SIDE)
        value=self.forward_field[self._env.layout_idx[:,None],i.clamp(0,SIDE-1),j.clamp(0,SIDE-1),k]
        return torch.where(valid,value,FORWARD_CAP)

    def _handoff_geometry(self, xy, yaw, goal, straight_m, score, allowed, speed, action):
        # V3 retains its original behavior. V4.2 overrides this hook.
        return score, self.exit_corridor_clear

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
        # Measured encoder + integrated IMU yaw, not ground truth pose, for actor goal.
        imu = env.scene['imu']
        odom_yaw = env.catalog['start'][env.layout_idx,2] + imu.relative_yaw
        ds = env.scene['encoder'].data * env.step_dt
        mid = (odom_yaw + env.odom[:,2])/2
        env.odom[:,0].add_(ds*mid.cos() + REAR_X*(env.odom[:,2].cos()-odom_yaw.cos()))
        env.odom[:,1].add_(ds*mid.sin() + REAR_X*(env.odom[:,2].sin()-odom_yaw.sin()))
        env.odom[:,2].copy_(odom_yaw)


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
        goal = env.catalog['goals'][env.layout_idx,0,:2]
        end = poses[:,:,-1]
        direct = (end[...,:2]-goal[:,None]).norm(dim=-1) <= GOAL_TOL
        useful &= direct | (self._forward_at(end) < FORWARD_CAP)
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
        # Template 0 is the straight-straight path (CURVES[0] == 0).
        # Its contiguous collision-free prefix is already computed by the SAT sweep.
        monitor_score, qualified = self._handoff_geometry(
            xy, yaw, goal, distance[:, 0], score, allowed, speed, action)
        self.monitor.step(xy, yaw, self.travel, cost, monitor_score, allowed & self.fresh, qualified)
        self.motion_rate.copy_(torch.where(allowed, rear_delta.norm(dim=-1) / env.step_dt, 0.))
        self.cost.copy_(cost)
        self.phi.copy_(score)
        self.initialized.fill_(True)
        self.stationary.copy_(torch.where(speed.abs() < .03, self.stationary+env.step_dt, 0.))

        # Settled measured handoff, not a mandatory turn or reverse maneuver.
        handoff = allowed & qualified & self.fresh
        handoff &= robot.root_link_lin_vel_b[:,:2].norm(dim=-1) <= handoff_speed_mps
        handoff &= robot.root_link_ang_vel_b[:,2].abs() <= env.cfg.safe_handoff.max_yaw_rate_rad_s
        steering = robot.joint_pos[:,self.steering_joint_ids].abs().amax(dim=-1)
        handoff &= torch.maximum(steering,action.processed_actions[:,1].abs()) <= handoff_max_steering_rad
        self._handoff_steps.copy_(torch.where(handoff,self._handoff_steps+new_scan.long(),0))
        self.success.copy_(handoff & (self._handoff_steps >= handoff_steps))
        return self.collision


@configclass
class GoalPolicyCfg(RecoveryPolicyCfg):
    goal = ObsTerm(func=relative_goal_features)


@configclass
class GoalObservationsCfg(RecoveryObservationsCfg):
    policy: GoalPolicyCfg = GoalPolicyCfg()


def no_progress_penalty(env):
    return task_signals(env).monitor.stall


def pose_revisit_penalty(env):
    return task_signals(env).monitor.loop


def motion_effort(env):
    return task_signals(env).motion_rate


@configclass
class GoalRewardsCfg(NavigationRewardsCfg):
    # Initial tuning values, not empirically optimized. Reward useful progress
    # in either gear; do not reward speed or penalize necessary gear switches.
    recovery_cost_progress = NavigationRewardsCfg().recovery_cost_progress.replace(weight=60.)
    navigability_progress = NavigationRewardsCfg().navigability_progress.replace(weight=8.)
    stalled_penalty = None
    gear_switch_penalty = None
    no_progress_penalty = RewTerm(func=no_progress_penalty, weight=-1.)
    pose_revisit_penalty = RewTerm(func=pose_revisit_penalty, weight=-1.5)
    motion_effort = RewTerm(func=motion_effort, weight=-.5)
    time_penalty = NavigationRewardsCfg().time_penalty.replace(weight=.35)
    collision_penalty = NavigationRewardsCfg().collision_penalty.replace(weight=-150.)
    success_reward = NavigationRewardsCfg().success_reward.replace(weight=120.)


@configclass
class GoalTerminationsCfg(RecoveryTerminationsCfg):
    collision = RecoveryTerminationsCfg().collision.replace(func=GoalRecoverySignals)


@configclass
class QCarGoalRecoveryEnvCfg(QCarNavigationRecoveryEnvCfg):
    observations: GoalObservationsCfg = GoalObservationsCfg()
    rewards: GoalRewardsCfg = GoalRewardsCfg()
    terminations: GoalTerminationsCfg = GoalTerminationsCfg()
    environment: EnvironmentCfg = EnvironmentCfg(
        enabled_types=TYPES, variants_per_type=8, layout_seed=42,
        evaluation_class="feasible", group_weights=(.25,.15,.10,.25,0.,.25),
        type_weights={"A02":3.,"D08":4.,"F02":4.},
    )


class QCarGoalRecoveryEnv(QCarNavigationRecoveryEnv):
    build_layout_bank = staticmethod(goal_bank)

    def __init__(self,cfg,**kwargs):
        self._goal_markers=None
        super().__init__(cfg,**kwargs)
        # Visual-only marker, no collision and not a LiDAR target. No GUI
        # objects are allocated in headless training/evaluation.
        if self.sim.has_gui():
            import isaaclab.sim as sim_utils
            from isaaclab.markers import VisualizationMarkers, VisualizationMarkersCfg
            self._goal_markers=VisualizationMarkers(VisualizationMarkersCfg(
                prim_path="/Visuals/QCarRecoveryGoals",
                markers={"goal":sim_utils.SphereCfg(radius=.06,
                    visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(.1,.9,.2)))},
            ))
            self._draw_goals()

    def _draw_goals(self):
        if self._goal_markers is not None:
            xyz=self.scene.env_origins.clone()
            xyz[:,:2]+=self.catalog["goals"][self.layout_idx,0,:2]
            xyz[:,2]+=.10
            self._goal_markers.visualize(translations=xyz)

    def step(self,action):
        result=super().step(action)
        self._draw_goals()
        return result
