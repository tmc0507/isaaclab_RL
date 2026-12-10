"""Prepare a fixed pool of identical collider/raycast obstacles and sample it in batches."""

from __future__ import annotations

import math
from collections import Counter
from functools import lru_cache

import numpy as np
import torch
from pxr import UsdPhysics

import isaaclab.sim as sim
from isaaclab.assets import RigidObjectCfg, RigidObjectCollectionCfg

from ..mdp.walls import _WallBodyCfg
from ..sensors.rotating_lidar import RotatingLidarCfg
from .layouts import BOUNDS, GROUP_WEIGHTS, INFEASIBLE, SENSOR_LIMITED, TYPE_IDS, make_layout

MAX_GOALS = 8
PARKED_Z = 6.0


@lru_cache(maxsize=16)
def layout_bank(type_ids: tuple[str, ...], split: str, seed: int, variants: int, evaluation_class: str):
    if split not in ("train", "eval") or variants < 1:
        raise ValueError("A QCar bank requires train/eval split and at least one variant.")
    if evaluation_class not in ("all", "feasible", "sensor_limited", "infeasible"):
        raise ValueError(f"Unknown evaluation class {evaluation_class}.")
    layouts = []
    for variant in range(variants):
        for type_id in type_ids:
            i = TYPE_IDS.index(type_id)
            layout = make_layout(type_id, seed + i * 53 + variant * 1009 + (10000019 if split == "eval" else 0), variant)
            limited = layout.feasibility == SENSOR_LIMITED
            infeasible = layout.feasibility == INFEASIBLE
            if split == "train" and (limited or infeasible):
                continue
            if split == "eval" and not {"all": True, "feasible": not (limited or infeasible),
                                        "sensor_limited": limited, "infeasible": infeasible}[evaluation_class]:
                continue
            if len(layout.goals) > MAX_GOALS or np.abs(layout.witness[:, :2]).max() >= BOUNDS - 0.1:
                raise ValueError(f"Layout {type_id} exceeds task bounds or goal capacity.")
            layouts.append(layout)
    if not layouts:
        raise ValueError("No eligible QCar layouts. Select evaluation mode for sensor-limited or blocked types.")
    return tuple(layouts)


def prepare_pool(scene_cfg, layouts):
    capacity = Counter()
    for layout in layouts:
        capacity |= Counter(o.shape for o in layout.obstacles)
    pool = [shape for shape, count in sorted(capacity.items()) for _ in range(count)]
    names = [f"MixedObstacle{index:03d}" for index in range(len(pool))]
    assets = {}
    for name, (cylinder, sx, sy, sz) in zip(names, pool, strict=True):
        common = dict(
            rigid_props=_WallBodyCfg(),
            mass_props=sim.MassPropertiesCfg(mass=100.0),
            collision_props=sim.CollisionPropertiesCfg(contact_offset=0.002),
            visual_material=sim.PreviewSurfaceCfg(diffuse_color=(0.35, 0.58, 0.65)),
        )
        spawn = sim.MeshCylinderCfg(radius=sx / 2, height=sz, **common) if cylinder else sim.CuboidCfg(
            size=(sx, sy, sz), **common
        )
        assets[name] = RigidObjectCfg(
            prim_path=f"{{ENV_REGEX_NS}}/{name}",
            init_state=RigidObjectCfg.InitialStateCfg(pos=(0, 0, PARKED_Z + len(assets))),
            spawn=spawn,
        )
    scene_cfg.obstacles = RigidObjectCollectionCfg(rigid_objects=assets)
    paths = tuple(asset.prim_path for asset in assets.values())
    scene_cfg.lidar.mesh_prim_paths = [
        RotatingLidarCfg.RaycastTargetCfg(prim_expr=path, is_shared=True, track_mesh_transforms=False) for path in paths
    ]
    scene_cfg.wall_contacts.filter_prim_paths_expr = paths
    slots = {}
    for index, shape in enumerate(pool):
        slots.setdefault(shape, []).append(index)

    poses = np.zeros((len(layouts), len(pool), 4), dtype=np.float32)
    # Locked, inactive objects are parked apart above the car, outside all contact pairs.
    poses[..., 2] = PARKED_Z + np.arange(len(pool))
    active = np.zeros(poses.shape[:2], dtype=bool)
    goals = np.zeros((len(layouts), MAX_GOALS, 3), dtype=np.float32)
    false_gaps = np.zeros((len(layouts), 3), dtype=np.float32)
    for row, layout in enumerate(layouts):
        used = Counter()
        for obj in layout.obstacles:
            slot = slots[obj.shape][used[obj.shape]]
            used[obj.shape] += 1
            poses[row, slot] = (*obj.position, obj.yaw)
            active[row, slot] = True
        goals[row] = layout.goals[-1]
        goals[row, :len(layout.goals)] = layout.goals
        if layout.false_gap is not None:
            false_gaps[row] = (*layout.false_gap[:2], 1.0)
    return dict(
        poses=poses, active=active, shapes=np.asarray(pool, dtype=np.float32),
        start=np.asarray([layout.witness[0] for layout in layouts], dtype=np.float32),
        goals=goals, goal_count=np.asarray([len(layout.goals) for layout in layouts]),
        type_idx=np.asarray([TYPE_IDS.index(layout.type_id) for layout in layouts]),
        feasibility=np.asarray([layout.feasibility for layout in layouts]),
        auto=np.asarray([layout.auto_exit for layout in layouts]), false_gap=false_gaps,
    )


def filter_obstacle_contacts(env, env_ids):
    """Keep overlapping tiles from producing impulses while retaining robot contacts."""
    stage = env.scene.stage
    group = UsdPhysics.CollisionGroup.Define(stage, "/World/QCarMixedObstacleGroup")
    paths = sim.find_matching_prim_paths(f"{env.scene.env_regex_ns}/MixedObstacle.*", stage=stage)
    group.GetCollidersCollectionAPI().CreateIncludesRel().SetTargets(paths)
    group.CreateFilteredGroupsRel().SetTargets([group.GetPath()])


def initialize_pool(env):
    env.catalog = {key: torch.as_tensor(value, device=env.device) for key, value in env.catalog.items()}
    settings = env.cfg.environment
    counts = np.bincount([TYPE_IDS.index(layout.type_id) for layout in env.layouts], minlength=len(TYPE_IDS))
    types = [i for i, count in enumerate(counts) if count]
    group_totals = Counter()
    for i in types:
        type_weight = settings.type_weights.get(TYPE_IDS[i], 1.0)
        if not math.isfinite(type_weight) or type_weight < 0:
            raise ValueError("Type weights must be finite and nonnegative.")
        group_totals[TYPE_IDS[i][0]] += type_weight
    probability = []
    for layout in env.layouts:
        i = TYPE_IDS.index(layout.type_id)
        g = layout.type_id[0]
        group_weight = settings.group_weights[ord(g) - ord("A")]
        if group_weight < 0 or not math.isfinite(group_weight):
            raise ValueError("Group weights must be finite and nonnegative.")
        w = settings.type_weights.get(layout.type_id, 1.0)
        probability.append(group_weight * w / (group_totals[g] * counts[i]) if group_totals[g] else 0.0)
    if not any(p > 0 for p in probability):
        raise ValueError("All eligible QCar layouts have zero sampling probability.")
    env.layout_probability = torch.tensor(probability, device=env.device)
    n = env.num_envs
    env.layout_idx = torch.zeros(n, dtype=torch.long, device=env.device)
    env.goal_idx = torch.zeros_like(env.layout_idx)
    env.odom = torch.zeros(n, 3, device=env.device)
    eligible = (env.layout_probability > 0).nonzero(as_tuple=True)[0]
    env.fixed_layout_idx = eligible[torch.arange(n, device=env.device).remainder(len(eligible))]


def reset_layout(env, env_ids):
    if env.cfg.environment.randomize_on_reset:
        env.layout_idx[env_ids] = torch.multinomial(env.layout_probability, len(env_ids), replacement=True)
    else:
        env.layout_idx[env_ids] = env.fixed_layout_idx[env_ids]
    env.goal_idx[env_ids] = 0
    env._swept_step = -1
    ids = env.layout_idx[env_ids]
    catalog = env.catalog
    start = catalog["start"][ids]
    env.odom[env_ids] = start
    origins = env.scene.env_origins[env_ids]
    robot = env.scene["robot"]
    root = robot.data.default_root_state[env_ids].clone()
    root[:, :3] += origins
    root[:, :2] = origins[:, :2] + start[:, :2]
    root[:, 3:7] = _yaw_quat(start[:, 2])
    robot.write_root_state_to_sim(root, env_ids=env_ids)
    layout = catalog["poses"][ids]
    positions = origins[:, None] + layout[..., :3]
    orientations = _yaw_quat(layout[..., 3])
    objects = env.scene["obstacles"]
    state = objects.data.default_object_state[env_ids].clone()
    state[..., :3] = positions
    state[..., 3:7] = orientations
    objects.write_object_state_to_sim(state, env_ids=env_ids)
    env.scene["lidar"].set_mesh_layout(env_ids, slice(None), positions, torch.ones_like(positions),
                                      orientations, catalog["active"][ids])


def _yaw_quat(yaw):
    q = yaw.new_zeros((*yaw.shape, 4))
    q[..., 0] = (yaw / 2).cos()
    q[..., 3] = (yaw / 2).sin()
    return q
