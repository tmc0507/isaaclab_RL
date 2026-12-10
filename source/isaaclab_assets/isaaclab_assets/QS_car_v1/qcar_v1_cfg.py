"""Articulation and measured simulation geometry for the Quanser QCar."""

from pathlib import Path

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg

STEERING_JOINTS = ["base_hubfl_joint", "base_hubfr_joint"]
REAR_WHEEL_JOINTS = ["base_wheelrl_joint", "base_wheelrr_joint"]
FRONT_WHEEL_JOINTS = ["hubfl_wheelfl_joint", "hubfr_wheelfr_joint"]
REAR_WHEEL_SIGNS = (-1, 1)

# Straight-ahead centers and radius of the four composed tire_collision cylinders.
WHEELBASE = 0.25725
FRONT_TRACK = 0.156912
REAR_TRACK = 0.157312
WHEEL_RADIUS = 0.033
# Zero-angle LiDAR frame relative to base. The optical height is pending real calibration.
LIDAR_MOUNT_POS = (-0.01227, -0.00045, 0.16152)

QCAR_V1_CFG = ArticulationCfg(
    articulation_root_prim_path="/base",
    spawn=sim_utils.UsdFileCfg(
        usd_path=str(Path(__file__).with_name("usd_file") / "Quanser_car.usda"),
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(
            enabled_self_collisions=False,
            solver_position_iteration_count=8,
            solver_velocity_iteration_count=2,
        ),
    ),
    init_state=ArticulationCfg.InitialStateCfg(pos=(0.0, 0.0, 0.005)),
    actuators={
        # Simulation gains and effort caps. The steering speed comes from the composed USD.
        "front_steering": ImplicitActuatorCfg(
            joint_names_expr=STEERING_JOINTS,
            effort_limit_sim=1.0,
            stiffness=5.0,
            damping=0.3,
        ),
        "rear_drive": ImplicitActuatorCfg(
            joint_names_expr=REAR_WHEEL_JOINTS,
            effort_limit_sim=0.22,
            velocity_limit_sim=30.0,
            stiffness=0.0,
            damping=0.05,
        ),
        "front_free": ImplicitActuatorCfg(joint_names_expr=FRONT_WHEEL_JOINTS, stiffness=0.0, damping=0.0),
        "lidar_free": ImplicitActuatorCfg(joint_names_expr=["body_lidar_joint"], stiffness=0.0, damping=0.0),
    },
)
