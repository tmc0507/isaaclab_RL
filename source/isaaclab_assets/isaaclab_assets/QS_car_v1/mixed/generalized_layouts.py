"""Offline procedural recovery bank and bounded Ackermann lattice search.

A witness proves a sampled route exists, not that it is optimal or that a
failed search proves infeasibility. All sizes come from a finite mesh palette
so the existing PhysX/Warp obstacle pool does not grow with the bank size.
"""
from functools import lru_cache
from heapq import heappop, heappush
from math import cos, pi, sin
from random import Random

import numpy as np

from .layouts import (
    BOUNDS, DIRECT, MARGIN, MULTIPOINT, REAR_X, RADIUS, REPOSITION,
    Layout, TYPE_IDS, box, footprint_clearance, route, transform, wall,
)

# The same goal and conservative sampling margin are used by the runtime.
HANDOFF_M = 1.20
HANDOFF_MARGIN = 0.04
SAMPLE_PAD = 0.025
TYPES = ("A01", "A02", "A03", "A07", "B01", "B02", "C05", "C09",
         "D06", "D08", "F01", "F02", "F10")
STEP = 0.20


def local_path(distance, curvature):
    return route((REAR_X, 0., 0.), [(distance, curvature)])[0]


def world_paths(local, pose):
    x, y, yaw = pose
    c, s = cos(yaw), sin(yaw)
    return np.stack((x + c * local[..., 0] - s * local[..., 1],
                     y + s * local[..., 0] + c * local[..., 1],
                     yaw + local[..., 2]), axis=-1)


def clear_paths(paths, obstacles, margin):
    shape = paths.shape[:-1]
    flat = paths.reshape(-1, 3)
    clear = footprint_clearance(flat, obstacles, margin + SAMPLE_PAD).reshape(shape)
    inside = (np.abs(paths[..., :2]) < BOUNDS - 0.30).all(axis=-1)
    return (clear > 0.) & inside


@lru_cache(maxsize=1)
def _primitives():
    actions = tuple((gear * STEP, k / RADIUS)
                    for gear in (1, -1) for k in (0., -0.5, 0.5, -1., 1.))
    return actions, np.stack([local_path(*a) for a in actions])


@lru_cache(maxsize=1)
def _straight():
    return local_path(HANDOFF_M, 0.)


def straight_score(pose, obstacles):
    path = world_paths(_straight(), pose)
    ok = clear_paths(path, obstacles, HANDOFF_MARGIN)
    # Only count the contiguous prefix; never count space beyond an obstacle.
    return float(np.cumprod(ok).sum() - 1) / (len(ok) - 1) if ok[0] else 0.


def _key(pose, gear):
    x, y, yaw = pose
    return (round(x / 0.08), round(y / 0.08),
            round((yaw % (2*pi)) / (pi/12)) % 24, gear)


def search_recovery(start, obstacles, max_nodes=450, first_gear=0):
    """Bounded best-first state lattice. Return (base poses, gears), or None.

    The heuristic is not admissible; this is a feasibility witness generator,
    not an optimal Hybrid A* implementation. No path means UNKNOWN.
    """
    start = np.asarray(start, dtype=float)
    if straight_score(start, obstacles) >= 1.0:
        return None  # Already recoverable, not a training episode.
    actions, local = _primitives()
    # Each node: pose, cost, parent, incoming action, gear.
    nodes = [(start, 0., -1, -1, 0)]
    best = {_key(start, 0): 0.}
    queue = [(0., 0)]
    for _ in range(max_nodes):
        if not queue:
            break
        _, index = heappop(queue)
        pose, cost, parent, _, gear = nodes[index]
        if cost > best.get(_key(pose, gear), float("inf")) + 1e-8:
            continue
        if parent >= 0 and straight_score(pose, obstacles) >= 1.0:
            chain, gears = [], []
            while nodes[index][2] >= 0:
                _, _, prev, action, g = nodes[index]
                chain.append(world_paths(local[action], nodes[prev][0])[1:])
                gears.append(g)
                index = prev
            return np.concatenate([start[None], *reversed(chain)]), tuple(reversed(gears))
        paths = world_paths(local, pose)
        valid = clear_paths(paths, obstacles, HANDOFF_MARGIN).all(axis=-1)
        for a in np.flatnonzero(valid):
            distance, curvature = actions[a]
            g = 1 if distance > 0 else -1
            if parent < 0 and first_gear and g != first_gear:
                continue
            endpoint = paths[a, -1]
            new_cost = cost + abs(distance) + (0.08 if gear and g != gear else 0.)
            key = _key(endpoint, g)
            if new_cost >= best.get(key, float("inf")):
                continue
            best[key] = new_cost
            nodes.append((endpoint, new_cost, index, int(a), g))
            score = straight_score(endpoint, obstacles)
            heappush(queue, (new_cost + 1.5 * (1.0 - score), len(nodes)-1))
    return None


def _obstacles(type_id, rng):
    """Continuous relative poses, finite shape palette; no fixed exit pose."""
    group = type_id[0]
    obs = []
    front = rng.uniform(0.36, 0.90)
    if group == "A":
        width_range = {"A02": (0.40, 0.78), "A03": (1.10, 1.90)}.get(type_id, (0.65, 1.50))
        half = rng.uniform(*width_range) / 2
        lo, hi = -half + rng.uniform(-0.05, 0.05), half + rng.uniform(-0.05, 0.05)
        left, right = rng.uniform(-1.25, -0.25), rng.uniform(-1.25, -0.25)
        skew = rng.uniform(-0.20, 0.20) if type_id == "A07" else 0.
        obs += wall((front, lo), (front, hi))
        obs += wall((left, lo + skew), (front, lo))
        obs += wall((right, hi - skew), (front, hi))
    elif group == "B":
        side = 1 if type_id == "B01" else -1
        obs += wall((front, -side * 0.85), (front, side * rng.uniform(0.30, 0.65)))
        obs += wall((-rng.uniform(0.4, 1.2), side * 0.30), (front, side * 0.30))
        # Block the rear in a substantial fraction of corner layouts.
        obs += wall((-rng.uniform(0.29, 0.48), -0.24), (-0.38, 0.24))
    elif group == "C":
        gap = rng.uniform(0.10, 0.36)
        offset = rng.uniform(-0.20, 0.20)
        obs += wall((front, -0.95), (front, offset-gap/2))
        obs += wall((front, offset+gap/2), (front, 0.95))
        if rng.random() < 0.65:
            obs += wall((-0.8, 0.40), (front, 0.40))
    else:
        # A front obstruction ensures meaningful recovery candidates. Add
        # clutter in arbitrary relative positions, not a pre-scripted U.
        obs.append(box(front, rng.uniform(-0.08, 0.08), 0.32, 0.32, 0.40,
                       rng.uniform(-pi, pi)))
        if type_id in ("D08", "F02") or rng.random() < 0.40:
            obs.append(box(-rng.uniform(0.40, 0.58), rng.uniform(-0.08, 0.08),
                           0.32, 0.32, 0.40, rng.uniform(-0.3, 0.3)))
        for _ in range(rng.randint(3, 8)):
            x, y = rng.uniform(-1.65, 1.65), rng.uniform(-1.45, 1.45)
            sx, sy = rng.choice(((0.16, 0.16), (0.32, 0.32), (0.64, 0.16)))
            obs.append(box(x, y, sx, sy, 0.40, rng.uniform(-pi, pi)))
    return tuple(obs)


def make_procedural_layout(type_id, seed, attempts=80):
    if type_id not in TYPES:
        raise ValueError(f"Unsupported procedural recovery family: {type_id}")
    rng = Random(seed)
    for _ in range(attempts):
        obstacles = _obstacles(type_id, rng)
        start = np.array((rng.uniform(-0.08, 0.08), rng.uniform(-0.08, 0.08),
                          rng.uniform(-0.30, 0.30)))
        if footprint_clearance(start[None], obstacles, HANDOFF_MARGIN + SAMPLE_PAD)[0] <= 0:
            continue
        if straight_score(start, obstacles) >= 1.0:
            continue
        # Randomize search preference, not success requirements.
        first = rng.choice((1, -1, 0))
        result = search_recovery(start, obstacles, first_gear=first)
        if result is None and first:
            result = search_recovery(start, obstacles)
        if result is None:
            continue
        path, gears = result
        kind = MULTIPOINT if len(set(gears)) > 1 else (DIRECT if gears[0] > 0 else REPOSITION)
        item = Layout(type_id, obstacles, path, gears, (tuple(path[-1]),), kind, True)
        return transform(item, rng.uniform(-pi, pi), rng.choice((-1, 1)))
    raise ValueError(f"No certified recovery witness for {type_id}, seed={seed}; search result UNKNOWN")


@lru_cache(maxsize=8)
def procedural_bank(type_ids, split, seed, variants, evaluation_class):
    if split not in ("train", "eval") or variants < 1 or evaluation_class not in ("all", "feasible"):
        raise ValueError("Procedural recovery requires train/eval and feasible layouts.")
    if not type_ids or not set(type_ids).issubset(TYPES):
        raise ValueError(f"Select families from {TYPES}")
    # Seed partitions do not constitute held-out geometry; select different
    # enabled_types explicitly for a held-out-family experiment.
    offset = 1000000007 if split == "eval" else 0
    layouts = []
    for family in type_ids:
        for i in range(variants):
            layouts.append(make_procedural_layout(family, seed + offset + 1000003 * TYPE_IDS.index(family) + 1009*i))
    return tuple(layouts)
