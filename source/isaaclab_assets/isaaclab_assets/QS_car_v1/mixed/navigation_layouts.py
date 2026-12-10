"""V2 local forward reachability and approximate multi-goal lattice cost.

The lattice is a shaping heuristic, NOT a collision certificate. Exact
continuous sampled witnesses and the runtime swept footprint check are separate.
"""
from collections import Counter
from dataclasses import dataclass, replace
from functools import lru_cache
from heapq import heappop, heappush
from math import pi
from random import Random

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra

from .layouts import (BOUNDS, DIRECT, MULTIPOINT, REPOSITION, Layout, TYPE_IDS,
                      RADIUS, footprint_clearance, transform)
from .generalized_layouts import (_obstacles, clear_paths, local_path, world_paths,
                                  HANDOFF_MARGIN, SAMPLE_PAD, TYPES)

# A local exit region, not a waypoint or a commanded heading.
HORIZON = 1.80
EXIT_RADIUS = 1.20
MIN_DISPLACEMENT = 1.00
RETURN_RADIUS = 0.25
RETURN_ANGLE = pi / 6
GRID = 0.12
YAW_BINS = 24
HALF = 25
SIDE = 2 * HALF + 1
COST_CAP = 8.0
STEP = 0.30
CURVES = np.array((0., -0.5, 0.5, -1., 1.)) / RADIUS


@dataclass(frozen=True)
class NavigationLayout(Layout):
    cost_field: np.ndarray | None = None


def wrap(a):
    return (a + pi) % (2 * pi) - pi


@lru_cache(maxsize=1)
def forward_templates():
    """25 continuous two-arc forward paths, each 1.8 m."""
    paths = []
    for k1 in CURVES:
        first = local_path(HORIZON / 2, k1)
        for k2 in CURVES:
            second = world_paths(local_path(HORIZON / 2, k2), first[-1])
            paths.append(np.concatenate((first, second[1:])))
    return np.stack(paths).astype(np.float32)


def forward_options(pose, obstacles, spawn):
    paths = world_paths(forward_templates(), pose)
    # Never hand back a path that simply drives into the original stuck pose.
    revisit = ((np.linalg.norm(paths[..., :2] - spawn[:2], axis=-1) < RETURN_RADIUS)
               & (np.abs(wrap(paths[..., 2] - spawn[2])) < RETURN_ANGLE))
    # Allow departure from the spawn itself; forbid returning after leaving.
    left = np.maximum.accumulate(~revisit, axis=-1)
    no_return = ~(left & revisit).any(axis=-1)
    endpoint = paths[:, -1, :2]
    useful = ((np.linalg.norm(endpoint - spawn[:2], axis=-1) >= EXIT_RADIUS)
              & (np.linalg.norm(endpoint - np.asarray(pose)[:2], axis=-1) >= MIN_DISPLACEMENT)
              & no_return)
    valid = np.zeros(len(paths), dtype=bool)
    if useful.any():
        valid[useful] = clear_paths(paths[useful], obstacles, HANDOFF_MARGIN).all(axis=-1)
    return valid


def grid_index(pose):
    x, y, yaw = pose
    return (int(round(x / GRID)) + HALF, int(round(y / GRID)) + HALF,
            int(round((yaw % (2*pi)) * YAW_BINS / (2*pi))) % YAW_BINS)


def lookup(field, pose):
    i, j, k = grid_index(pose)
    return float(field[i, j, k]) if 0 <= i < SIDE and 0 <= j < SIDE else COST_CAP


def shifted(array, dx, dy, heading):
    """At each source cell, read the offset destination; outside is false."""
    out = np.zeros(array.shape[:2], dtype=bool)
    x0, x1 = max(0, -dx), min(SIDE, SIDE-dx)
    y0, y1 = max(0, -dy), min(SIDE, SIDE-dy)
    if x0 < x1 and y0 < y1:
        out[x0:x1, y0:y1] = array[x0+dx:x1+dx, y0+dy:y1+dy, heading]
    return out


@lru_cache(maxsize=1)
def graph_offsets():
    # Curvatures chosen so 0.30 m gives integer heading-bin changes.
    ks = np.arange(-2, 3) * (2*pi/YAW_BINS) / STEP
    assert max(abs(ks)) <= 1/RADIUS
    result = []
    for gear in (1, -1):
        for k in ks:
            local = local_path(gear * STEP, k)
            by_heading = []
            for h in range(YAW_BINS):
                path = world_paths(local, (0., 0., h*2*pi/YAW_BINS))
                offsets = np.rint(path[:, :2] / GRID).astype(int)
                angles = np.rint(path[:, 2] * YAW_BINS / (2*pi)).astype(int) % YAW_BINS
                samples = list(dict.fromkeys(zip(offsets[:, 0], offsets[:, 1], angles)))
                by_heading.append((samples, (int(offsets[-1,0]), int(offsets[-1,1]), int(angles[-1]))))
            result.append((gear, by_heading))
    return result


def build_cost_field(obstacles, spawn, witness=None):
    """Reverse Dijkstra over a quantized SE(2) graph, from many forward exits.

    Grid snapping and a bounded local domain make this approximate. No
    unreachable lattice cell is treated as proof of physical infeasibility.
    """
    coords = (np.arange(SIDE) - HALF) * GRID
    headings = np.arange(YAW_BINS) * (2*pi/YAW_BINS)
    x, y, a = np.meshgrid(coords, coords, headings, indexing="ij")
    poses = np.stack((x, y, a), axis=-1)
    flat = poses.reshape(-1, 3)
    clearance = np.concatenate([
        footprint_clearance(flat[i:i+4096], obstacles, HANDOFF_MARGIN + SAMPLE_PAD)
        for i in range(0, len(flat), 4096)
    ]).reshape(x.shape)
    free = clearance > 0.
    near_spawn = ((np.hypot(x-spawn[0], y-spawn[1]) < RETURN_RADIUS)
                  & (np.abs(wrap(a-spawn[2])) < RETURN_ANGLE))
    edges = []
    for gear, headings_offsets in graph_offsets():
        valid = np.empty_like(free)
        for h, (samples, _) in enumerate(headings_offsets):
            ok = free[..., h].copy()
            for dx, dy, target_h in samples:
                ok &= shifted(free, dx, dy, target_h)
            valid[..., h] = ok
        edges.append((gear, headings_offsets, valid))

    # Six forward primitives ending outside the local stuck region.
    # Exclude the original blocked pose from intermediate destinations.
    reach = free & (np.hypot(x-spawn[0], y-spawn[1]) >= EXIT_RADIUS)
    for _ in range(round(HORIZON / STEP)):
        nxt = np.zeros_like(free)
        for gear, offsets, valid in edges:
            if gear < 0:
                continue
            for h, (_, (dx, dy, target_h)) in enumerate(offsets):
                nxt[..., h] |= valid[..., h] & shifted(reach & ~near_spawn, dx, dy, target_h)
        reach = nxt
    goals = np.flatnonzero(reach.ravel())
    if not len(goals) and witness is None:
        return np.full(free.shape, COST_CAP, dtype=np.float32)
    src, dst = [], []
    for _, offsets, valid in edges:
        for h, (_, (dx, dy, target_h)) in enumerate(offsets):
            i, j = np.nonzero(valid[..., h])
            src.append(np.ravel_multi_index((i, j, np.full_like(i, h)), free.shape))
            dst.append(np.ravel_multi_index((i+dx, j+dy, np.full_like(i, target_h)), free.shape))
    src, dst = np.concatenate(src), np.concatenate(dst)
    graph = coo_matrix((np.full(len(src), STEP), (dst, src)),
                       shape=(free.size, free.size)).tocsr()
    graph.data[:] = STEP  # duplicate quantized edges are not extra distance
    if witness is None:
        cost = dijkstra(graph, directed=True, indices=goals, min_only=True)
    else:
        # A verified continuous witness can cross a narrow gap missed by the
        # snapped lattice. Seed its sampled poses with remaining path length.
        # This repairs the shaping heuristic, not the collision checker.
        length = np.linalg.norm(np.diff(witness[:, :2], axis=0), axis=1)
        remaining = np.r_[np.cumsum(length[::-1])[::-1], 0.]
        anchors = {int(i): 0. for i in goals}
        for pose, value in zip(witness, remaining):
            i, j, k = grid_index(pose)
            if 0 <= i < SIDE and 0 <= j < SIDE:
                index = np.ravel_multi_index((i,j,k), free.shape)
                anchors[index] = min(anchors.get(index, COST_CAP), float(value))
        # Add a virtual source to the reverse graph with weighted seed edges.
        # Explicit zero weights are valid in SciPy sparse graphs.
        g = graph.tocoo()
        indices = np.array(list(anchors), dtype=np.int64)
        augmented = coo_matrix(
            (np.r_[g.data, list(anchors.values())],
             (np.r_[g.row, np.full(len(indices), free.size)], np.r_[g.col, indices])),
            shape=(free.size+1, free.size+1)).tocsr()
        cost = dijkstra(augmented, directed=True, indices=free.size)[:-1]
    return np.minimum(cost, COST_CAP).reshape(free.shape).astype(np.float32)


@lru_cache(maxsize=2)
def recovery_primitives(short=False):
    # A 0.30 m minimum stroke is too long for a car blocked at both ends.
    # Pad shorter paths by repeating their endpoint for batched SAT checks.
    lengths = (0.10, 0.20, STEP) if short else (STEP,)
    actions = [(g, k, d) for g in (1, -1) for d in lengths for k in CURVES]
    paths = [local_path(g*d, k) for g,k,d in actions]
    n = max(map(len, paths))
    padded = np.stack([np.concatenate((p, np.repeat(p[-1:], n-len(p), axis=0))) for p in paths])
    return actions, padded, tuple(map(len, paths))


def search_witness(start, obstacles, field, max_nodes=600, short=False):
    """Continuous-pose search; the coarse cost is guidance, not a veto."""
    actions, paths, counts = recovery_primitives(short)

    def key(pose, gear):
        if not short:
            return (*grid_index(pose), gear)
        x,y,yaw = pose
        return (round(x/.05), round(y/.05),
                round((yaw % (2*pi))/(pi/36)) % 72, gear)

    nodes = [(np.asarray(start), 0., -1, -1, 0)]
    best = {key(start, 0): 0.}
    queue = [(lookup(field, start), 0)]
    for _ in range(max_nodes):
        if not queue:
            break
        _, i = heappop(queue)
        pose, cost, parent, _, gear = nodes[i]
        if cost > best.get(key(pose, gear), np.inf) + 1e-8:
            continue
        if parent >= 0 and forward_options(pose, obstacles, start).any():
            chain, gears = [], []
            while nodes[i][2] >= 0:
                _, _, prev, action, g = nodes[i]
                chain.append(world_paths(paths[action,:counts[action]], nodes[prev][0])[1:])
                gears.append(g)
                i = prev
            return np.concatenate((np.asarray(start)[None], *reversed(chain))), tuple(reversed(gears))
        world = world_paths(paths, pose)
        valid = clear_paths(world, obstacles, HANDOFF_MARGIN).all(axis=-1)
        for a in np.flatnonzero(valid):
            g, _, d = actions[a]
            endpoint = world[a,-1]
            value = cost + d + (0.08 if gear and g != gear else 0.)
            k = key(endpoint, g)
            if value >= best.get(k, np.inf):
                continue
            best[k] = value
            nodes.append((endpoint, value, i, int(a), g))
            heappush(queue, (value + lookup(field, endpoint), len(nodes)-1))
    return None


def make_layout(type_id, seed, attempts=100):
    rng = Random(seed)
    rejected = Counter()
    for _ in range(attempts):
        obstacles = _obstacles(type_id, rng)
        start = np.array((rng.uniform(-.08,.08), rng.uniform(-.08,.08), rng.uniform(-.30,.30)))
        item = NavigationLayout(type_id, obstacles, start[None], (), (tuple(start),), DIRECT, True)
        item = transform(item, rng.uniform(-pi,pi), rng.choice((-1,1)))
        start, obstacles = item.witness[0], item.obstacles
        if footprint_clearance(start[None], obstacles, HANDOFF_MARGIN+SAMPLE_PAD)[0] <= 0:
            rejected['spawn_clearance'] += 1
            continue
        if forward_options(start, obstacles, start).any():
            rejected['already_forward'] += 1
            continue  # Already navigable under the exact local proxy.
        field = build_cost_field(obstacles, start)
        initial_cost = lookup(field, start)
        if initial_cost <= 1e-5:
            rejected['lattice_forward'] += 1
            continue  # Conservative filter for already navigable cases.
        # COST_CAP is unknown. Do not discard tight layouts solely because
        # a 12 cm lattice cannot resolve their initial maneuver.
        result = None if initial_cost >= COST_CAP else search_witness(start, obstacles, field)
        if result is None:
            result = search_witness(start, obstacles, field, max_nodes=900, short=True)
        if result is None:
            rejected['witness_unknown'] += 1
            continue
        path, gears = result
        if initial_cost >= COST_CAP or any(lookup(field, p) >= COST_CAP for p in path):
            field = build_cost_field(obstacles, start, witness=path)
        kind = MULTIPOINT if len(set(gears)) > 1 else (DIRECT if gears[0] > 0 else REPOSITION)
        return replace(item, witness=path, gears=gears, goals=(tuple(path[-1]),),
                       feasibility=kind, cost_field=field)
    raise ValueError(f"V2: no certified layout for {type_id}, seed={seed}; rejected={dict(rejected)}")


@lru_cache(maxsize=4)
def navigation_bank(type_ids, split, seed, variants, evaluation_class):
    if split not in ("train","eval") or variants < 1 or evaluation_class not in ("all","feasible"):
        raise ValueError("V2 needs a feasible train/eval bank")
    if not type_ids or not set(type_ids).issubset(TYPES):
        raise ValueError(f"Select V2 families from {TYPES}")
    offset = 2000000011 if split == "eval" else 0
    return tuple(make_layout(t, seed+offset+1000003*TYPE_IDS.index(t)+1009*i)
                 for t in type_ids for i in range(variants))
