"""Recovery scenarios with a blocked forward start and a reversing witness."""

from dataclasses import replace
from functools import lru_cache
from math import ceil, cos, pi, sin
from random import Random

import numpy as np

from .layouts import (
    BOUNDS, MULTIPOINT, RADIUS, REAR_X, TYPE_IDS, Layout, box, corner, dead_end, footprint_clearance, gaps, route,
    transform, wall,
)

RECOVERY_TYPES = ("A02", "A07", "A11", "A12", "B01", "B02", "C09", "D12")
REVERSE_OUT_TYPES = ("A10", "B12", "F05")
PREVIEW_M = 0.90
PREVIEW_STEERING_M = (0.35, 0.60, PREVIEW_M)
MIN_REVERSE_M = 0.12
MIN_TURN_RAD = pi / 3
TURN_TOLERANCE_RAD = pi / 12


def preview_curves(count):
    """Normalized steering curvatures and lengths of the initial turning segment."""
    turns = np.linspace(-1, 1, count)
    turns = turns[turns != 0]
    return np.r_[0, np.tile(turns, len(PREVIEW_STEERING_M))], np.r_[0, np.repeat(PREVIEW_STEERING_M, len(turns))]


def preview_paths(pose, count=17):
    weights, switches = preview_curves(count)
    length = np.linspace(0., PREVIEW_M, 37)[None, :]
    turn = np.minimum(length, switches[:, None])
    k = weights[:, None] / RADIUS
    angle = k * turn
    x = turn * np.sinc(angle / pi) + (length - turn) * np.cos(angle)
    y = turn * angle / 2 * np.sinc(angle / (2 * pi)) ** 2 + (length - turn) * np.sin(angle)
    x += REAR_X * (1 - np.cos(angle))
    y -= REAR_X * np.sin(angle)
    px, py, yaw = pose
    return np.stack((px + x * cos(yaw) - y * sin(yaw), py + x * sin(yaw) + y * cos(yaw), yaw + angle), axis=-1)


def forward_preview(pose, obstacles, start_yaw=None, count=17):
    paths = preview_paths(pose, count=count)
    clear = (footprint_clearance(paths.reshape(-1, 3), obstacles).reshape(paths.shape[:2]) > 0).all(axis=1)
    if start_yaw is not None:
        relative = paths[:, -1, 2] - start_yaw
        change = np.abs(np.arctan2(np.sin(relative), np.cos(relative)))
        # The exit segment may turn either way, provided it continues out of the blocked heading.
        clear &= change >= MIN_TURN_RAD
    return bool(clear.any())


@lru_cache(maxsize=1)
def _two_arc_paths():
    steering = np.linspace(-1, 1, 5) / RADIUS
    paths = [
        route((REAR_X, 0., 0.), [(length, first), (PREVIEW_M - length, second)])[0]
        for length in np.arange(0.15, 0.76, 0.10)
        for first in steering for second in steering
    ]
    return np.concatenate(paths), np.r_[0, np.cumsum([len(path) for path in paths[:-1]])]


def can_drive_forward_from_spawn(pose, obstacles):
    """Reject starts passable with a straight, one-turn or two-arc forward probe."""
    if forward_preview(pose, obstacles):
        return True
    samples, offsets = _two_arc_paths()
    px, py, yaw = pose
    x, y, angle = samples.T
    world = np.stack((px + x * cos(yaw) - y * sin(yaw), py + x * sin(yaw) + y * cos(yaw), yaw + angle), axis=-1)
    minimum = np.minimum.reduceat(footprint_clearance(world, obstacles), offsets)
    return bool((minimum > 0.).any())


def _scenario(type_id, rng):
    group, index = type_id[0], int(type_id[1:])
    if group == "B":
        obstacles, canonical, moves, *_ = corner(index, rng)
        # Nose points toward the outside of the elbow. Return to the entry line before turning.
        depth = rng.uniform(0.38, 0.52)
        outward = rng.uniform(0.18, 0.42) * (-1 if index == 1 else 1)
        detour = [(depth, outward / RADIUS)]
    else:
        source = index if group == "A" else rng.choice((1, 7, 11, 12))
        obstacles, canonical, moves, *_ = dead_end(source, rng)
        front = max(o.position[0] for o in obstacles)
        if group == "C":
            closing = [o for o in obstacles if abs(o.position[0] - front) < 1e-6]
            half_width = max(abs(o.position[1]) + o.size[0] / 2 for o in closing)
            obstacles = [o for o in obstacles if o not in closing]
            obstacles += gaps(front, [(rng.uniform(-0.05, 0.05), rng.uniform(0.13, 0.19))],
                              -half_width, half_width)
        if group == "D":
            # Individual boxes block the front and both flanks, leaving the mouth behind the car.
            obstacles = [
                box(front, y, 0.28, 0.20, 0.24, rng.uniform(-0.12, 0.12))
                for y in (-0.42, -0.21, 0.0, 0.21, 0.42)
            ] + [
                box(x + rng.uniform(-0.025, 0.025), y, 0.20, 0.20, 0.24, rng.uniform(-0.13, 0.13))
                for x in (-0.52, -0.28, -0.04, 0.20, 0.44, 0.68) for y in (-0.61, 0.61)
            ]
        approach = front - (0.51 if group == "D" else 0.40)
        detour = [(approach - 0.12, 0.0),
                  (0.12, rng.uniform(-0.45, 0.45) / RADIUS)]
    _, parked = route(canonical, detour)
    bx, by, heading = parked[-1]
    rear = (bx + REAR_X * cos(heading), by + REAR_X * sin(heading), heading)
    reverse = [(-d, curvature) for d, curvature in reversed(detour)]
    return tuple(obstacles), rear, reverse + moves


def _reverse_out_scenario(type_id, rng):
    """Build a slot narrower than the car is long, with a turning bay behind it."""
    mouth = rng.uniform(0.15, 0.30)
    front = mouth + rng.uniform(0.86, 1.50)
    width = rng.uniform(0.34, 0.395)
    thickness = 0.16 if type_id == "B12" else 0.07
    side = (width + thickness) / 2
    side_starts = (mouth, mouth + rng.uniform(0.0, 0.13))
    obstacles = []
    for y, begin in zip((-side, side), side_starts, strict=True):
        if type_id == "B12":
            length = 0.24
            count = ceil((front - begin) / length)
            centers = np.linspace(begin + length / 2, front - length / 2, count)
            obstacles += [box(x, y, length, thickness, 0.24) for x in centers]
        else:
            obstacles += wall((begin, y), (front, y), thickness=thickness)

    if type_id == "F05":
        obstacles += gaps(front, [(0.0, rng.uniform(0.12, 0.17))], -side, side)
    else:
        obstacles += wall((front, -side), (front, side), thickness=thickness)

    turn_x = mouth - rng.uniform(0.46, 0.61)
    if type_id == "F05":
        bay_half_width = rng.uniform(0.61, 0.77)
        obstacles += [
            obstacle for y in (-bay_half_width, bay_half_width)
            for obstacle in wall((turn_x - 1.68, y), (mouth - 0.12, y))
        ]
        arc = pi * RADIUS / 3
        turn = [(-arc, -1 / RADIUS), (arc, 1 / RADIUS), (-arc, -1 / RADIUS)]
    else:
        obstacles += wall((turn_x - 1.64, 0.52), (mouth - 0.12, 0.52))
        if type_id == "B12":
            obstacles += wall((turn_x - 1.32, -1.43), (mouth - 0.14, -1.43), height=0.24)
        turn = [(-pi * RADIUS, -1 / RADIUS)]

    spawn_x = front - rng.uniform(0.38, 0.48)
    spawn_y = rng.uniform(-0.015, 0.015)
    canonical = (spawn_x + REAR_X, spawn_y, 0.0)
    approach = (0.10, rng.uniform(-0.45, 0.45) / RADIUS)
    _, parked = route(canonical, [approach])
    x, y, heading = parked[-1]
    start = (x + REAR_X * cos(heading), y + REAR_X * sin(heading), heading)
    moves = [(-approach[0], approach[1]), (turn_x - canonical[0], 0.0), *turn, (0.25, 0.0)]
    return tuple(obstacles), start, moves, x - mouth


def make_recovery_layout(type_id, seed, straight_margin_m=None):
    if type_id not in (*RECOVERY_TYPES, *REVERSE_OUT_TYPES):
        raise ValueError(f"{type_id} is not a QCar recovery scenario.")
    rng = Random(seed)
    for _ in range(120):
        if type_id in REVERSE_OUT_TYPES:
            obstacles, start, moves, depth = _reverse_out_scenario(type_id, rng)
        else:
            obstacles, start, moves = _scenario(type_id, rng)
            depth = 0.0
        witness, ends = route(start, moves)
        if np.abs(witness[:, :2]).max() >= BOUNDS - 0.2:
            continue
        if footprint_clearance(witness, obstacles).min() <= 0:
            continue
        if can_drive_forward_from_spawn(witness[0], obstacles):
            continue
        if straight_margin_m is not None:
            straight = preview_paths(witness[-1], count=11)[0]
            if footprint_clearance(straight, obstacles, straight_margin_m).min() <= 0.0:
                continue
        elif not any(forward_preview(pose, obstacles, witness[0, 2], count=11)
                     for pose in (*witness[-65::8], witness[-1])):
            continue
        layout = Layout(type_id, obstacles, witness, tuple(1 if d > 0 else -1 for d, _ in moves),
                        (ends[-1],), MULTIPOINT, True, reverse_out_depth_m=depth)
        mirror = 1 if type_id in ("B01", "B02") else rng.choice((-1, 1))
        return transform(layout, rng.uniform(-pi, pi), mirror)
    raise ValueError(f"Cannot certify a QCar recovery layout {type_id} at seed {seed}.")


@lru_cache(maxsize=8)
def recovery_layout_bank(type_ids, split, seed, variants, evaluation_class, straight_margin_m=None):
    if split not in ("train", "eval") or variants < 1 or evaluation_class not in ("all", "feasible"):
        raise ValueError("Recovery requires train/eval, a positive variant count and feasible layouts.")
    eligible = (*RECOVERY_TYPES, *REVERSE_OUT_TYPES)
    selected = tuple(type_id for type_id in type_ids if type_id in eligible)
    if not selected or len(selected) != len(type_ids):
        raise ValueError(f"Select recovery layouts from {eligible}.")
    return tuple(make_recovery_layout(type_id, seed + TYPE_IDS.index(type_id) * 53 + i * 1009
                                      + (10000019 if split == "eval" else 0), straight_margin_m)
                 for i in range(variants) for type_id in selected)
