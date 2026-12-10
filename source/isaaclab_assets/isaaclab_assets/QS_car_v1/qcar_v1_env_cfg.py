"""Quanser QCar in a three-wall dead end with batched onboard observations."""

import math

from omni.physx.scripts import physicsUtils
from pxr import Gf

import isaaclab.envs.mdp as mdp
import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.utils import configclass

from .mdp import observations, rewards, terminations
from .mdp.actions import AckermannActionCfg
from .mdp.task_state import QCarTaskSignals, WallContactsCfg
from .mdp.walls import (
    FOOTPRINT_XY_M,
    WALL_NAMES,
    WALL_SIZES,
    filter_wall_segments,
    randomize_u_walls,
    wall_segments_cfg,
)
from .qcar_v1_cfg import (
    FRONT_TRACK,
    LIDAR_MOUNT_POS,
    QCAR_V1_CFG,
    REAR_TRACK,
    REAR_WHEEL_JOINTS,
    REAR_WHEEL_SIGNS,
    STEERING_JOINTS,
    WHEEL_RADIUS,
    WHEELBASE,
)
from .sensors.heading_imu import HeadingImuCfg
from .sensors.rear_encoder import RearEncoderCfg
from .sensors.rotating_lidar import RotatingLidarCfg


def _spawn_ground(prim_path: str, cfg: sim_utils.GroundPlaneCfg, **kwargs):
    # Use a true collision plane to avoid inaccurate small-wheel contacts on a wide cuboid.
    stage = sim_utils.get_current_stage()
    physicsUtils.add_ground_plane(stage, prim_path, "Z", max(cfg.size) / 2, Gf.Vec3f(0), Gf.Vec3f(*cfg.color))
    material_path = f"{prim_path}/PhysicsMaterial"
    cfg.physics_material.func(material_path, cfg.physics_material)
    sim_utils.bind_physics_material(f"{prim_path}/CollisionPlane", material_path, stage=stage)
    return stage.GetPrimAtPath(prim_path)


def _wall(
    name: str, pos: tuple[float, float, float], size: tuple[float, float, float], collidable: bool = True
) -> AssetBaseCfg:
    return AssetBaseCfg(
        prim_path=f"{{ENV_REGEX_NS}}/{name}",
        init_state=AssetBaseCfg.InitialStateCfg(pos=pos),
        spawn=sim_utils.CuboidCfg(
            size=size,
            visible=collidable,
            collision_props=sim_utils.CollisionPropertiesCfg(contact_offset=0.002, collision_enabled=collidable),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.62, 0.65, 0.68)),
        ),
    )


@configclass
class QCarV1SceneCfg(InteractiveSceneCfg):
    ground = AssetBaseCfg(
        prim_path="/World/Ground",
        collision_group=-1,
        spawn=sim_utils.GroundPlaneCfg(
            func=_spawn_ground,
            size=(250.0, 250.0),
            color=(0.28, 0.28, 0.28),
            physics_material=sim_utils.RigidBodyMaterialCfg(static_friction=0.9, dynamic_friction=0.8),
        ),
    )
    front_wall = _wall("FrontWall", (0.85, 0.0, 0.20), WALL_SIZES[0])
    left_wall = _wall("LeftWall", (-0.35, 0.70, 0.20), WALL_SIZES[1])
    right_wall = _wall("RightWall", (-0.35, -0.70, 0.20), WALL_SIZES[2])
    robot = QCAR_V1_CFG.replace(
        prim_path="{ENV_REGEX_NS}/Robot", spawn=QCAR_V1_CFG.spawn.replace(activate_contact_sensors=True)
    )
    lidar = RotatingLidarCfg(
        prim_path="{ENV_REGEX_NS}/Robot/base",
        offset=RotatingLidarCfg.OffsetCfg(pos=LIDAR_MOUNT_POS),
        max_range_m=5.0,
        mesh_prim_paths=[
            RotatingLidarCfg.RaycastTargetCfg(
                prim_expr=f"{{ENV_REGEX_NS}}/{name}", is_shared=True, track_mesh_transforms=False
            )
            for name in WALL_NAMES
        ],
    )
    # No IMU mount is authored in the USD. Identity orientation reports gyro in body axes.
    imu = HeadingImuCfg(
        prim_path="{ENV_REGEX_NS}/Robot/base",
        gyro_z_bias_range_rad_s=(-0.011, -0.003),
        gyro_z_noise_std_rad_s=0.067,
    )
    encoder = RearEncoderCfg(prim_path="{ENV_REGEX_NS}/Robot/base")
    wall_contacts = WallContactsCfg(
        prim_path="{ENV_REGEX_NS}/Robot",
        filter_prim_paths_expr=tuple(f"{{ENV_REGEX_NS}}/{name}/geometry/mesh" for name in WALL_NAMES),
    )
    light = AssetBaseCfg(prim_path="/World/DomeLight", spawn=sim_utils.DomeLightCfg(intensity=1000.0))


@configclass
class QCarV1RandomizedSceneCfg(QCarV1SceneCfg):
    # Parse the segment collision groups for every clone.
    replicate_physics: bool = False
    # Hidden cuboids are the three scalable LiDAR mesh templates.
    front_wall = _wall("FrontWall", (0.85, 0.0, 0.20), WALL_SIZES[0], collidable=False)
    left_wall = _wall("LeftWall", (-0.35, 0.70, 0.20), WALL_SIZES[1], collidable=False)
    right_wall = _wall("RightWall", (-0.35, -0.70, 0.20), WALL_SIZES[2], collidable=False)
    wall_segments = wall_segments_cfg()
    wall_contacts = WallContactsCfg(
        prim_path="{ENV_REGEX_NS}/Robot",
        filter_prim_paths_expr=tuple(segment.prim_path for segment in wall_segments.rigid_objects.values()),
    )


@configclass
class ActionsCfg:
    ackermann = AckermannActionCfg(
        asset_name="robot",
        steering_joint_names=STEERING_JOINTS,
        rear_wheel_joint_names=REAR_WHEEL_JOINTS,
        rear_wheel_signs=REAR_WHEEL_SIGNS,
        wheelbase=WHEELBASE,
        front_track_width=FRONT_TRACK,
        rear_track_width=REAR_TRACK,
        wheel_radius=WHEEL_RADIUS,
    )


@configclass
class ObservationsCfg:
    @configclass
    class PolicyCfg(ObsGroup):
        lidar = ObsTerm(func=observations.lidar_scan)
        encoder = ObsTerm(func=observations.encoder_velocity)
        gyro_z = ObsTerm(func=observations.gyro_z)
        relative_yaw = ObsTerm(func=observations.relative_yaw)
        steering = ObsTerm(func=observations.virtual_steering_command)
        last_action = ObsTerm(func=mdp.last_action, clip=(-1.0, 1.0))
        scan_ready = ObsTerm(func=observations.scan_ready)

    @configclass
    class PrivilegedCfg(ObsGroup):
        linear_velocity_xy = ObsTerm(func=observations.ground_truth_linear_velocity_xy)
        angular_velocity_z = ObsTerm(func=observations.ground_truth_angular_velocity_z)
        steering_positions = ObsTerm(
            func=observations.ground_truth_steering_positions,
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=STEERING_JOINTS, preserve_order=True)},
        )
        heading_error = ObsTerm(func=observations.heading_error_to_exit)
        position_xy = ObsTerm(func=observations.robot_position_local_xy)
        relative_exit_xy = ObsTerm(func=observations.relative_exit_position_body_xy)
        width = ObsTerm(func=observations.environment_width)
        length = ObsTerm(func=observations.environment_length)
        enable_corruption: bool = False
        concatenate_terms: bool = True

    policy: PolicyCfg = PolicyCfg()
    privileged: PrivilegedCfg = PrivilegedCfg()


@configclass
class EventsCfg:
    filter_wall_segments = EventTerm(func=filter_wall_segments, mode="prestartup")
    reset_scene = EventTerm(func=mdp.reset_scene_to_default, mode="reset", params={"reset_joint_targets": True})
    randomize_walls = EventTerm(
        func=randomize_u_walls, mode="reset", params={"width_range_m": (1.0, 1.4), "side_length_range_m": (1.5, 2.0)}
    )


@configclass
class RewardsCfg:
    front_clearance_progress = RewTerm(
        func=rewards.FrontClearanceProgress,
        weight=1.0,
        params={"angle_range_deg": (-20.0, 20.0), "mean_weight": 0.7, "min_weight": 0.3},
    )
    heading_progress = RewTerm(
        func=rewards.HeadingProgress,
        weight=36.0,
    )
    exit_forward_speed = RewTerm(func=rewards.exit_forward_speed, weight=8.0)
    stalled_penalty = RewTerm(
        func=rewards.stalled_penalty, weight=0.75, params={"speed_mps": 0.06, "yaw_rate_rad_s": 0.1}
    )
    safety_zone_penalty = RewTerm(
        func=rewards.lidar_safety_penalty,
        weight=5.0,
        # Bounds in the base frame, rounded outward from the composed collision meshes and ±45° steering sweep.
        params={"safety_factor": 1.1, "footprint_xy_m": FOOTPRINT_XY_M},
    )
    time_penalty = RewTerm(func=rewards.time_penalty, weight=0.5)
    collision_penalty = RewTerm(func=rewards.collision_event_reward, weight=-35.0)
    out_of_region_penalty = RewTerm(func=rewards.out_of_region_penalty, weight=-30.0)
    success_reward = RewTerm(func=rewards.success_event_reward, weight=50.0)


@configclass
class TerminationsCfg:
    collision = DoneTerm(
        func=QCarTaskSignals,
        params={
            "heading_tolerance_rad": math.radians(15.0),
            # No measured thresholds are available. Use the measured front safety envelope and one scan period.
            "required_clearance_m": None,
            "max_scan_age_s": None,
            "handoff_speed_mps": 0.10,
            "handoff_max_steering_rad": math.radians(8.0),
            "handoff_steps": 4,
        },
    )
    out_of_region = DoneTerm(func=terminations.out_of_region)
    success = DoneTerm(func=terminations.success)
    time_out = DoneTerm(func=terminations.task_time_out, time_out=True)


@configclass
class QCarV1EnvCfg(ManagerBasedRLEnvCfg):
    scene: QCarV1RandomizedSceneCfg = QCarV1RandomizedSceneCfg(num_envs=1, env_spacing=6.0)
    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    events: EventsCfg = EventsCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()

    def __post_init__(self) -> None:
        self.decimation = 10
        self.episode_length_s = 20.0
        self.sim.dt = 0.01
        self.sim.render_interval = self.decimation
        self.viewer.eye = (1.8, -2.0, 1.5)
        self.viewer.lookat = (0.0, 0.0, 0.08)
