"""Episode-level sizing of the three walls in the QCar dead end."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch
from pxr import UsdPhysics

import isaaclab.sim as sim_utils
from isaaclab.assets import RigidObjectCfg, RigidObjectCollectionCfg
from isaaclab.utils import configclass

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv

WALL_NAMES = ("FrontWall", "LeftWall", "RightWall")
WALL_SIZES = ((0.10, 1.50, 0.40), (2.40, 0.10, 0.40), (2.40, 0.10, 0.40))
# Composed USD collision bounds in the base frame, including the steering sweep.
FOOTPRINT_XY_M = (-0.201, 0.209, -0.104, 0.104)
_REAR_AXLE_X_M = -0.127632
_USD_STEERING_LIMIT_RAD = math.radians(45.0)
_CONTACT_OFFSET_M = 0.002
_SEGMENT_LENGTH = 0.20
_SEGMENTS_PER_WALL = 10


@configclass
class _WallBodyCfg(sim_utils.RigidBodyPropertiesCfg):
    # Locked bodies can be placed by the GPU tensor API and behave as immovable obstacles.
    disable_gravity: bool = True
    locked_pos_axis: int = 7
    locked_rot_axis: int = 7


def _segment_name(wall: str, index: int) -> str:
    return f"{wall}Segment{index:02d}"


def wall_segments_cfg() -> RigidObjectCollectionCfg:
    assets = {}
    for wall_id, wall in enumerate(WALL_NAMES):
        size = list(WALL_SIZES[wall_id])
        size[1 if wall_id == 0 else 0] = _SEGMENT_LENGTH
        for index in range(_SEGMENTS_PER_WALL):
            name = _segment_name(wall, index)
            assets[name] = RigidObjectCfg(
                prim_path=f"{{ENV_REGEX_NS}}/{name}",
                init_state=RigidObjectCfg.InitialStateCfg(pos=(0.0, 0.0, -1.0)),
                spawn=sim_utils.CuboidCfg(
                    size=tuple(size),
                    rigid_props=_WallBodyCfg(),
                    # Keep the wall effectively static in contacts with the 2.8 kg car.
                    mass_props=sim_utils.MassPropertiesCfg(mass=100.0),
                    collision_props=sim_utils.CollisionPropertiesCfg(contact_offset=_CONTACT_OFFSET_M),
                    visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.62, 0.65, 0.68)),
                ),
            )
    return RigidObjectCollectionCfg(rigid_objects=assets)


def filter_wall_segments(env: ManagerBasedEnv, env_ids: torch.Tensor | None) -> None:
    """Let segments overlap each other and park under the plane without generating contacts."""
    _validate_u_wall_ranges(env)
    stage = env.scene.stage
    group = UsdPhysics.CollisionGroup.Define(stage, "/World/QCarWallSegments")
    ground = UsdPhysics.CollisionGroup.Define(stage, "/World/QCarWallGroundFilter")
    paths = sim_utils.find_matching_prim_paths(f"{env.scene.env_regex_ns}/.*WallSegment.*", stage=stage)
    group.GetCollidersCollectionAPI().CreateIncludesRel().SetTargets(paths)
    ground.GetCollidersCollectionAPI().CreateIncludesRel().SetTargets(["/World/Ground"])
    group.CreateFilteredGroupsRel().SetTargets([group.GetPath(), ground.GetPath()])


def _validate_u_wall_ranges(env: ManagerBasedEnv) -> None:
    """Check a continuous kinematic turn against the smallest sampled U."""
    randomization = env.cfg.events.randomize_walls
    if randomization is None:
        return
    params = randomization.params
    width_range, length_range = params["width_range_m"], params["side_length_range_m"]
    capacity = _SEGMENT_LENGTH * _SEGMENTS_PER_WALL
    for low, high in (width_range, length_range):
        if not _SEGMENT_LENGTH <= low <= high <= capacity:
            raise ValueError(f"QCar wall spans must be ordered and fit the {_SEGMENT_LENGTH:g}–{capacity:g} m pool.")

    scene = env.cfg.scene
    spawn = scene.robot.init_state
    if tuple(spawn.rot) not in ((1.0, 0.0, 0.0, 0.0), (-1.0, 0.0, 0.0, 0.0)):
        raise ValueError("The QCar turn check requires the reset pose to face +X.")
    ackermann = env.cfg.actions.ackermann
    wheel_limit = min(ackermann.max_wheel_steering, _USD_STEERING_LIMIT_RAD)
    radius = max(
        ackermann.wheelbase / math.tan(ackermann.max_steering),
        ackermann.wheelbase / math.tan(wheel_limit) + ackermann.front_track_width / 2,
    )
    x_min, x_max, y_min, y_max = FOOTPRINT_XY_M
    body_radius = math.hypot(
        max(abs(x_min - _REAR_AXLE_X_M), abs(x_max - _REAR_AXLE_X_M)),
        max(abs(y_min), abs(y_max)),
    )

    # Seven alternating forward/reverse arcs turn the car by pi and return the rear axle to its start.
    # The bounding circle covers the whole body even while the steering changes between arcs.
    x = spawn.pos[0] + _REAR_AXLE_X_M
    y = spawn.pos[1]
    xs, ys = [x], [y]
    for arc in range(7):
        a, b = math.pi * arc / 7, math.pi * (arc + 1) / 7
        signed_radius = radius if arc % 2 == 0 else -radius
        if a < math.pi / 2 < b:
            xs.append(x + signed_radius * (1.0 - math.sin(a)))
        x += signed_radius * (math.sin(b) - math.sin(a))
        y += signed_radius * (math.cos(a) - math.cos(b))
        xs.append(x)
        ys.append(y)

    front_x, center_y, _ = scene.front_wall.init_state.pos
    half_thickness = WALL_SIZES[0][0] / 2
    exit_x = front_x + half_thickness - length_range[0]
    front_inside_x = front_x - half_thickness
    margin = body_radius + _CONTACT_OFFSET_M
    if (
        min(xs) - margin <= exit_x
        or max(xs) + margin >= front_inside_x
        or min(ys) - margin <= center_y - width_range[0] / 2
        or max(ys) + margin >= center_y + width_range[0] / 2
    ):
        raise ValueError("The minimum configured U does not contain the QCar reset and swept turn footprint.")


def task_region(env: ManagerBasedEnv) -> torch.Tensor:
    """Return the local [exit x, inside front x, inside right y, inside left y] per environment."""
    if not hasattr(env, "qcar_task_region"):
        scene = env.cfg.scene
        front = scene.front_wall
        front_x, center_y, _ = front.init_state.pos
        half_thickness = front.spawn.size[0] / 2
        randomization = env.cfg.events.randomize_walls
        if randomization is not None:
            width = randomization.params["width_range_m"][0]
            length = randomization.params["side_length_range_m"][0]
            exit_x = front_x + half_thickness - length
            right_y, left_y = center_y - width / 2, center_y + width / 2
        else:
            left, right = scene.left_wall, scene.right_wall
            exit_x = max(side.init_state.pos[0] - side.spawn.size[0] / 2 for side in (left, right))
            right_y = right.init_state.pos[1] + right.spawn.size[1] / 2
            left_y = left.init_state.pos[1] - left.spawn.size[1] / 2
        bounds = (exit_x, front_x - half_thickness, right_y, left_y)
        env.qcar_task_region = torch.tensor(bounds, device=env.device).repeat(env.num_envs, 1)
    return env.qcar_task_region


def randomize_u_walls(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor,
    width_range_m: tuple[float, float],
    side_length_range_m: tuple[float, float],
) -> None:
    """Sample a front width and a common side length, joined on the front edge."""
    segments = env.scene["wall_segments"]
    samples = torch.rand((len(env_ids), 2), device=env.device)
    lower = samples.new_tensor((width_range_m[0], side_length_range_m[0]))
    upper = samples.new_tensor((width_range_m[1], side_length_range_m[1]))
    width, length = (lower + samples * (upper - lower)).unbind(dim=-1)
    front_x, center_y, _ = env.cfg.scene.front_wall.init_state.pos
    side_y = width / 2.0 + WALL_SIZES[1][1] / 2.0
    side_x = front_x + WALL_SIZES[0][0] / 2.0 - length / 2.0
    # Local task region: open end, inside face of the front wall, right and left inside faces.
    front_inside = torch.full_like(length, front_x - WALL_SIZES[0][0] / 2.0)
    half_width = width / 2.0
    task_region(env)[env_ids] = torch.stack(
        (side_x - length / 2.0, front_inside, center_y - half_width, center_y + half_width), dim=-1
    )
    centers = env.scene.env_origins[env_ids, None, :].expand(-1, len(WALL_NAMES), -1).clone()
    centers[:, 0, 0] += front_x
    centers[:, 1:, 0] += side_x[:, None]
    centers[:, :, 1] += center_y
    centers[:, 1, 1] += side_y
    centers[:, 2, 1] -= side_y
    centers[:, :, 2] += WALL_SIZES[0][2] / 2.0

    scales = torch.ones_like(centers)
    scales[:, 0, 1] = width / WALL_SIZES[0][1]
    scales[:, 1, 0] = length / WALL_SIZES[1][0]
    scales[:, 2, 0] = length / WALL_SIZES[2][0]
    env.scene["lidar"].set_mesh_layout(env_ids, slice(len(WALL_NAMES)), centers, scales)

    # PhysX cannot resize GPU colliders during a rollout. Overlap just enough cubes to cover the exact span.
    spans = torch.stack((width, length, length), dim=-1)[:, :, None]
    count = (spans / _SEGMENT_LENGTH).ceil()
    indices = torch.arange(_SEGMENTS_PER_WALL, device=env.device)
    active = indices < count
    fraction = indices / (count - 1.0).clamp_min(1.0) - 0.5
    offsets = torch.where(active, (spans - _SEGMENT_LENGTH) * fraction, 0.0)
    positions = centers[:, :, None, :].expand(-1, -1, _SEGMENTS_PER_WALL, -1).clone()
    positions[:, 0, :, 1] += offsets[:, 0, :]
    positions[:, 1:, :, 0] += offsets[:, 1:, :]
    positions[..., 2] -= (~active).to(positions.dtype)
    # The collection keeps the configuration's object order.
    state = segments.data.default_object_state[env_ids].clone()
    state[:, :, :3] = positions.flatten(1, 2)
    segments.write_object_state_to_sim(state, env_ids=env_ids)
