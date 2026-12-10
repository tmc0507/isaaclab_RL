"""Mixed QCar tasks with a fixed, seed-partitioned layout distribution."""

from __future__ import annotations

import math

import torch

import isaaclab.envs.mdp as mdp
from isaaclab.assets import RigidObjectCollectionCfg
from isaaclab.envs import ManagerBasedRLEnv
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.utils import configclass

from ..mdp import terminations
from ..qcar_v1_env_cfg import ObservationsCfg, QCarV1EnvCfg, QCarV1SceneCfg, RewardsCfg, TerminationsCfg
from .domain import DomainCfg, configure_domain
from .layouts import BOUNDS, GROUP_WEIGHTS, RADIUS, TYPE_IDS
from .perception import footprint_lidar
from .pool import filter_obstacle_contacts, initialize_pool, layout_bank, prepare_pool, reset_layout
from .task import (
    MixedFrontProgress,
    MixedTaskSignals,
    TraversableClearanceProgress,
    goal_progress,
    heading_progress,
    local_goal_command,
    privileged,
    scan_age,
    swept_observation,
)


@configclass
class EnvironmentCfg:
    mode: str = "mixed"
    enabled_groups: tuple[str, ...] = ("A", "B", "C", "D", "E", "F")
    enabled_types: tuple[str, ...] = ()
    group_weights: tuple[float, ...] = GROUP_WEIGHTS
    type_weights: dict[str, float] = {}
    randomize_on_reset: bool = True
    split: str = "train"
    evaluation_class: str = "all"
    layout_seed: int = 42
    variants_per_type: int = 4


@configclass
class PerceptionCfg:
    footprint_aware: bool = True
    swept_footprint: bool = True
    # +/-1 select the live Ackermann curvature limits. Other entries are radians.
    steering_radians: tuple[float, ...] = (0.0, math.pi / 12, -math.pi / 12, 1.0, -1.0)
    horizon_m: float = 0.80
    samples: int = 17
    margin_m: float = 0.020


@configclass
class MixedPolicyCfg(ObservationsCfg.PolicyCfg):
    goal = ObsTerm(func=local_goal_command)
    age = ObsTerm(func=scan_age)
    footprint = ObsTerm(func=footprint_lidar, params={"margin_m": 0.020})
    swept = ObsTerm(func=swept_observation)


@configclass
class MixedPrivilegedCfg(ObsGroup):
    state = ObsTerm(func=privileged)
    enable_corruption: bool = False
    concatenate_terms: bool = True


@configclass
class MixedObservationsCfg:
    policy: MixedPolicyCfg = MixedPolicyCfg()
    privileged: MixedPrivilegedCfg = MixedPrivilegedCfg()


@configclass
class MixedSceneCfg(QCarV1SceneCfg):
    replicate_physics: bool = False
    filter_collisions: bool = False
    front_wall = None
    left_wall = None
    right_wall = None
    obstacles: RigidObjectCollectionCfg | None = None


@configclass
class MixedEventsCfg:
    filter_obstacle_contacts = EventTerm(func=filter_obstacle_contacts, mode="prestartup")
    reset_scene = EventTerm(func=mdp.reset_scene_to_default, mode="reset", params={"reset_joint_targets": True})
    reset_layout = EventTerm(func=reset_layout, mode="reset")


@configclass
class MixedRewardsCfg(RewardsCfg):
    heading_progress = RewTerm(func=heading_progress, weight=RewardsCfg().heading_progress.weight)
    goal_progress = RewTerm(func=goal_progress, weight=4.0)
    front_clearance_progress = RewardsCfg().front_clearance_progress.replace(func=MixedFrontProgress)
    traversable_clearance_progress = RewTerm(func=TraversableClearanceProgress, weight=0.0)


@configclass
class MixedTerminationsCfg(TerminationsCfg):
    collision = TerminationsCfg().collision.replace(func=MixedTaskSignals)
    time_out = DoneTerm(func=terminations.task_time_out, time_out=True)


@configclass
class QCarMixedEnvCfg(QCarV1EnvCfg):
    scene: MixedSceneCfg = MixedSceneCfg(num_envs=16, env_spacing=8.0)
    observations: MixedObservationsCfg = MixedObservationsCfg()
    events: MixedEventsCfg = MixedEventsCfg()
    rewards: MixedRewardsCfg = MixedRewardsCfg()
    terminations: MixedTerminationsCfg = MixedTerminationsCfg()
    environment: EnvironmentCfg = EnvironmentCfg()
    perception: PerceptionCfg = PerceptionCfg()
    domain: DomainCfg = DomainCfg()


class QCarMixedEnv(ManagerBasedRLEnv):
    """Select and certify the bank once. Reset only tensor state during rollouts."""

    build_layout_bank = staticmethod(layout_bank)

    def __init__(self, cfg: QCarMixedEnvCfg, **kwargs):
        options = cfg.environment
        if cfg.scene.env_spacing < 2 * BOUNDS + 1.0:
            raise ValueError("Mixed scenes require enough spacing to keep physical contacts in their own environment.")
        unknown = set(options.enabled_types).difference(TYPE_IDS) | set(options.type_weights).difference(TYPE_IDS)
        if unknown or not set(options.enabled_groups).issubset("ABCDEF"):
            raise ValueError(f"Unknown QCar group or environment type: {unknown or options.enabled_groups}")
        if options.mode not in ("mixed", "single") or len(options.group_weights) != 6:
            raise ValueError("Use mixed or single mode and provide six group weights.")
        if options.mode == "single" and len(options.enabled_types) != 1:
            raise ValueError("Single mode requires exactly one enabled environment type.")
        action = cfg.actions.ackermann
        radius = max(action.wheelbase / math.tan(action.max_steering),
                     action.wheelbase / math.tan(action.max_wheel_steering) + action.front_track_width / 2)
        if radius > RADIUS + 1e-6:
            raise ValueError("The configured Ackermann turning radius exceeds the layout witness radius.")
        selected = tuple(t for t in TYPE_IDS if t[0] in options.enabled_groups and
                         (not options.enabled_types or t in options.enabled_types))
        p = cfg.perception
        if p.samples < 2 or p.horizon_m <= 0.15 or p.margin_m < 0 or not p.steering_radians or p.steering_radians[0] != 0:
            raise ValueError("Swept perception requires a straight candidate first and a positive travel horizon.")
        self.layouts = self.build_layout_bank(selected, options.split, options.layout_seed, options.variants_per_type,
                                              options.evaluation_class)
        self.catalog = prepare_pool(cfg.scene, self.layouts)
        if not p.footprint_aware:
            cfg.observations.policy.footprint = None
        else:
            cfg.observations.policy.footprint.params["margin_m"] = p.margin_m
        if not p.swept_footprint:
            cfg.observations.policy.swept = None
        configure_domain(cfg)
        super().__init__(cfg, **kwargs)

    def load_managers(self):
        initialize_pool(self)
        super().load_managers()

    def _reset_idx(self, env_ids):
        self._swept_step = -1
        super()._reset_idx(env_ids)
