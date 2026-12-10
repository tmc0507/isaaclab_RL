"""Seeded obstacle layouts and swept Ackermann witnesses generated before simulation."""

from __future__ import annotations

from dataclasses import dataclass, replace
from math import atan2, ceil, cos, hypot, pi, sin, tan
from random import Random

import numpy as np


REAR_X = -0.127632
BODY = (-0.201, 0.209, -0.104, 0.104)
BODY_TOP = 0.20
RADIUS = 0.25725 / tan(pi / 6) + 0.156912 / 2
MARGIN = 0.026
BOUNDS = 3.4
GROUP_WEIGHTS = (0.20, 0.25, 0.20, 0.15, 0.05, 0.15)
TYPE_NAMES = (
    ("Standard U", "Narrow U", "Wide U", "Short U", "Asymmetric U", "Offset U", "Angled U",
     "Trapezoidal Dead-end", "U with Obstacle", "U with Narrow Exit", "Curved Dead-end", "Irregular Dead-end"),
    ("Narrow Left Corner", "Narrow Right Corner", "Acute Corner", "Obtuse Corner", "L Corridor",
     "S Corridor", "Z Corridor", "Hairpin Turn", "T Junction", "Reposition Required", "Multi-point Turn",
     "Narrow Parking Escape", "Offset Passage", "Wrong Initial Heading"),
    ("Narrow Wall Gap", "Wide Wall Gap", "Borderline Gap", "Multiple Wall Gaps", "Broken U Wall",
     "Discontinuous Corridor", "Pillar Barrier", "Staggered Pillars", "False Opening", "Angled Gap",
     "Multiple Candidate Exits", "Thin Obstacles", "Fence Barrier", "Partial Wall Opening"),
    ("Table Legs", "Chair Legs", "Multiple Tables", "Multiple Chairs", "Table and Chair", "Boxes",
     "Cylinders", "Rotated Boxes", "Furniture Corridor", "Cluttered Room", "Shelf Legs",
     "Furniture Dead-end", "Narrow Doorway", "Offset Doorway"),
    ("Under-table Clearance", "Under-chair Clearance", "Low Obstacle", "Overhanging Obstacle",
     "Suspended Obstacle", "Variable-height Wall", "Partial-height Barrier", "Occluded Obstacle",
     "Sparse Returns", "Mixed Visibility"),
    ("Random Wall Layout", "Random Obstacle Layout", "Mixed Wall and Furniture", "Random Dead-end",
     "Random Narrow Passage", "Multiple Dead-ends", "Local Maze", "Complex Escape",
     "Multiple Maneuvers", "Procedural Mixed"),
)
TYPE_IDS = tuple(f"{group}{i:02d}" for group, names in zip("ABCDEF", TYPE_NAMES) for i in range(1, len(names) + 1))
DIRECT, MULTIPOINT, REPOSITION, INFEASIBLE, SENSOR_LIMITED = range(5)


@dataclass(frozen=True)
class Obstacle:
    position: tuple[float, float, float]
    size: tuple[float, float, float]
    yaw: float = 0.0
    cylinder: bool = False

    @property
    def shape(self) -> tuple:
        return self.cylinder, *self.size


@dataclass(frozen=True)
class Layout:
    type_id: str
    obstacles: tuple[Obstacle, ...]
    witness: np.ndarray
    gears: tuple[int, ...]
    goals: tuple[tuple[float, float, float], ...]
    feasibility: int
    auto_exit: bool
    false_gap: tuple[float, float, float] | None = None
    reverse_out_depth_m: float = 0.0


def box(x, y, sx, sy, h=0.40, yaw=0.0, bottom=0.0, cylinder=False):
    return Obstacle((x, y, bottom + h / 2), (sx, sy, h), yaw, cylinder)


def wall(a, b, height=0.40, thickness=0.07, gap=0.0):
    """Tile a segment with fixed mesh sizes, placing the last tile at the exact endpoint."""
    ax, ay = a
    bx, by = b
    length = hypot(bx - ax, by - ay)
    size = next((size for size in (0.64, 0.32, 0.16, 0.08, 0.04) if size <= length + 1e-8), None)
    if size is None:
        return []
    count = max(1, ceil((length - gap) / (size + gap) - 1e-8))
    distance = np.linspace(size / 2, length - size / 2, count) if count > 1 else (length / 2,)
    angle = atan2(by - ay, bx - ax)
    return [box(ax + d * cos(angle), ay + d * sin(angle), size, thickness, height, angle) for d in distance]


def route(start, maneuvers):
    """Integrate exact constant-curvature arcs at rear axle, returning sampled base poses."""
    x, y, angle = start
    path = [(x + REAR_X * -cos(angle), y + REAR_X * -sin(angle), angle)]
    junctions = []
    for distance, curvature in maneuvers:
        steps = ceil(abs(distance) / 0.025)
        for index in range(1, steps + 1):
            travel = distance * index / steps
            heading = angle + curvature * travel
            if curvature:
                nx = x + (sin(heading) - sin(angle)) / curvature
                ny = y + (cos(angle) - cos(heading)) / curvature
            else:
                nx, ny = x + travel * cos(angle), y + travel * sin(angle)
            path.append((nx - REAR_X * cos(heading), ny - REAR_X * sin(heading), heading))
        x, y, angle = nx, ny, heading
        junctions.append(path[-1])
    return np.asarray(path), junctions


def gaps(x, openings, bottom=-1.05, top=1.05, height=0.4, yaw=0.0):
    spans = list(zip((bottom, *(center + width / 2 for center, width in openings)),
                     (*(center - width / 2 for center, width in openings), top)))
    return [item for lo, hi in spans for item in wall(
        (x - lo * sin(yaw), lo * cos(yaw)), (x - hi * sin(yaw), hi * cos(yaw)), height
    )]


def furniture(x, y, chair=False, tabletop=True, clear=True, yaw=0.0):
    sx, sy = (0.42, 0.46) if chair else (0.64, 0.48)
    z = (0.24 if clear else 0.174)
    obstacles = [box(x + dx * cos(yaw) - dy * sin(yaw), y + dx * sin(yaw) + dy * cos(yaw),
                     0.08, 0.08, 0.24, yaw)
                 for dx in (-sx / 2 + 0.04, sx / 2 - 0.04)
                 for dy in (-sy / 2 + 0.04, sy / 2 - 0.04)]
    if tabletop:
        obstacles.append(box(x, y, sx, sy, 0.04, yaw, bottom=z))
    return obstacles


def dead_end(i, rng):
    width = {2: 1.04, 3: 1.96, 6: 1.27, 8: 1.29, 10: 1.39}.get(i, rng.uniform(1.13, 1.37))
    a = width / 2
    back = 0.93 + rng.uniform(-0.02, 0.08)
    mouth = -0.56 if i == 4 else rng.uniform(-1.10, -0.84)
    lower_end = mouth - 0.32 if i == 5 else mouth
    left_mouth_y = a + (0.26 if i == 7 else -0.17 if i == 8 else 0)
    right_mouth_y = -a + (0.17 if i == 8 else 0)
    side_points = [[(mouth, left_mouth_y), (back, a)], [(lower_end, right_mouth_y), (back, -a)]]
    if i in (11, 12):
        side_points[0][1:1] = [(-0.35, a + 0.11), (0.25, a + (0.20 if i == 11 else 0.08))]
        side_points[1][1:1] = [(0.22, -a - (0.11 if i == 11 else 0.04))]
    obstacles = wall((back, -a), (back, a))
    obstacles += [item for side in side_points for p, q in zip(side, side[1:]) for item in wall(p, q)]
    if i == 9:
        obstacles.append(box(back - 0.16, a - 0.11, 0.20, 0.20, 0.24))
    if i == 10:
        obstacles += gaps(mouth + 0.04, [(0.0, 0.40)], -a, a)
    if i == 12:
        obstacles += wall((back - 0.17, -a), (back, -a + 0.16))
    offset = 0.09 if i == 6 else 0.0
    start = (0.0 if i == 3 else REAR_X, -RADIUS if i == 3 else offset, 0.0)
    if i == 3:
        arcs = [(pi * RADIUS, 1 / RADIUS)]
    else:
        strokes = 9 if i == 2 else 7
        arcs = [(pi * RADIUS / strokes * (-1)**step, (-1)**step / RADIUS) for step in range(strokes)]
    return obstacles, start, arcs + [(-mouth + 0.22, 0.0)], True, None, DIRECT if i == 3 else MULTIPOINT


def corner(i, rng):
    if i in (10, 11, 12, 14):
        obstacles, start, moves, _, _, _ = dead_end({10: 6, 11: 2, 12: 10, 14: 5}[i], rng)
        if i == 10:
            start = (start[0] + 0.19, start[1], start[2])
            moves = [(-0.19, 0.0), *moves]
        if i == 12:
            obstacles += [box(0.72, 0.49, 0.28, 0.20, 0.24)]
        if i == 14:
            start = (start[0], start[1], -0.20)
            moves = [(0.20 * RADIUS, 1 / RADIUS), *moves]
        return obstacles, start, moves, False, None, MULTIPOINT if i == 11 else REPOSITION

    degrees = {1: 90, 2: -90, 3: 125, 4: 55, 5: 90, 6: 45,
               7: -55, 8: 165, 9: 90, 13: 35}[i]
    if i in (3, 4, 6, 7, 8, 13):
        degrees += rng.uniform(-3, 3)
    r = 0.58 + rng.uniform(0.0, 0.05)
    radians = degrees * pi / 180
    turn = (abs(radians) * r, (1 if degrees > 0 else -1) / r)
    moves = [(0.50, 0.0), turn, (0.58, 0.0)]
    if i in (6, 7, 13):
        moves += [(turn[0], -turn[1]), (0.55, 0.0)]
    path, _ = route((REAR_X, 0, 0), moves)
    # Construct each side from offset samples of the certified driving line.
    step = 12 if i != 8 else 8
    samples = np.concatenate((path[::step], path[-1:]), axis=0)
    samples[-1, :2] += 0.22 * np.array([cos(samples[-1, 2]), sin(samples[-1, 2])])
    samples[0, 0] -= 0.27
    obstacles = []
    for side in (-1, 1):
        offset = side * (0.36 + (0.06 if i in (5, 6, 8) else 0.0))
        xy = samples[:, :2] + offset * np.stack((-np.sin(samples[:, 2]), np.cos(samples[:, 2])), axis=-1)
        for segment, (a, b) in enumerate(zip(xy, xy[1:])):
            if i == 9 and side == -1 and segment == 3:
                continue
            obstacles.extend(wall(a, b))
    return obstacles, (REAR_X, 0.0, 0.0), moves, False, None, DIRECT


def gap_case(i, rng):
    width = {1: 0.16, 2: rng.uniform(0.34, 0.51), 3: 0.215, 14: 0.18}.get(i, 0.36)
    evaluation = i in (1, 3, 7, 13, 14)
    center = 0.34 if i in (4, 9, 11) else 0.0
    x = 1.23
    walls = [item for y in (-1.05, 1.05) for item in wall((-0.45, y), (2.25, y))]
    false_gap = (x, -0.30, 0.0) if i in (4, 9, 11) else None
    if i in (4, 9, 11):
        walls += gaps(x, [(-0.30, 0.14 if i == 9 else 0.19), (center, width)])
        if i == 11:
            walls = [item for y in (-1.05, 1.05) for item in wall((-0.45, y), (2.25, y))]
            walls += gaps(x, [(-0.70, 0.33), (-0.16, 0.15), (center, width)])
            false_gap = (x, -0.16, 0.0)
    elif i in (7, 8, 13):
        radius, spacing = (0.08, 0.30) if i == 7 else (0.055, 0.16)
        for y in np.arange(-1.0, 1.041, spacing):
            if i == 8 and abs(y) < 0.30:
                continue
            walls.append(box(x + (0.21 if i == 8 and y > 0 else 0), float(y),
                             2 * radius, 2 * radius, 0.40, cylinder=True))
        if i in (7, 13):
            for y in (-1.03, 1.03):
                walls.append(box(x, y, 0.18, 0.14, 0.40))
    elif i == 5:
        pieces, start, moves, auto, false, feasible = dead_end(1, rng)
        return [o for j, o in enumerate(pieces) if j not in (1, 4)], start, moves, auto, false, feasible
    elif i == 6:
        walls = [item for y in (-0.42, 0.42) for item in wall((-0.38, y), (2.27, y), gap=0.12)]
    elif i == 12:
        walls += [box(0.77, 0.24, 0.04, 0.04), box(1.0, -0.23, 0.04, 0.04)]
    else:
        walls += gaps(x, [(0.0, width)], yaw=0.55 if i == 10 else 0.0)
        if i == 14:
            walls.append(box(x, 0.0, 0.28, 0.40, 0.12, bottom=0.17))
    heading = -0.30 if i == 10 else 0.0
    turn = [(0.30 * RADIUS, 1 / RADIUS)] if i == 10 else []
    return walls, (REAR_X, center + (0.024 if i == 10 else 0), heading), turn + [(1.98, 0.0)], False, false_gap, INFEASIBLE if evaluation else DIRECT


def furniture_case(i, rng):
    if i in (13, 14):
        return gap_case(2 if i == 13 else 10, rng)
    if i == 12:
        _, start, moves, _, _, feasible = dead_end(1, rng)
        obstacles = [box(0.83, y, 0.28, 0.20, 0.24) for y in (-0.42, -0.21, 0, 0.21, 0.42)]
        obstacles += [box(x, y, 0.20, 0.20, 0.24) for x in (-0.50, -0.23, 0.04, 0.31, 0.58) for y in (-0.62, 0.62)]
        return obstacles, start, moves, True, None, feasible
    obstacles = []
    if i in (1, 2, 3, 4, 5, 9, 10, 11):
        sites = {
            1: [(1.0, 0.0, False)], 2: [(1.0, 0.0, True)],
            3: [(0.67, 0.61, False), (1.51, -0.62, False)],
            4: [(0.55, -0.49, True), (1.30, 0.53, True), (1.63, -0.52, True)],
            5: [(0.69, 0.61, False), (1.39, -0.51, True)],
            9: [(0.58, 0.58, False), (1.43, -0.58, False), (1.64, 0.54, True)],
            10: [(0.65, -0.57, True), (1.39, 0.60, False)],
            11: [(0.65, 0.54, False), (1.45, 0.54, False)],
        }[i]
        obstacles.extend(item for x, y, chair in sites for item in furniture(
            x, y, chair, tabletop=i not in (1, 2), yaw=0.0 if i in (1, 2) else rng.uniform(-0.27, 0.27)
        ))
    if i in (6, 7, 8, 10, 11):
        for index in range(5):
            x = 0.28 + index * rng.uniform(0.31, 0.37)
            y = rng.uniform(0.32, 0.72) * (-1)**index
            size = rng.choice((0.16, 0.20, 0.28))
            obstacles.append(box(x, y, size, size if i == 7 else 0.20, rng.choice((0.24, 0.40)),
                                 rng.uniform(0.25, 0.8) if i == 8 else 0.0, cylinder=i == 7))
    if i == 11:
        obstacles += [box(x, 0.54, 0.64, 0.48, 0.04, bottom=h) for x in (0.65, 1.45)
                      for h in (0.32, 0.53)]
    return obstacles, (REAR_X, 0, 0), [(2.06, 0)], False, None, DIRECT


def limited_case(i, rng, restricted):
    obstacles, start, moves, _, _, _ = furniture_case(6, rng)
    if i in (1, 2):
        obstacles = furniture(0.95, 0.0, chair=i == 2, clear=not restricted)
    if i == 3:
        obstacles.append(box(1.02, 0.0, 0.20, 0.28, 0.09))
    if i in (4, 5):
        obstacles.append(box(1.05, 0.04, 0.32, 0.42, 0.07, bottom=0.174))
        if i == 4:
            obstacles.append(box(1.05, 0.29, 0.20, 0.14, 0.24))
    if i in (6, 7):
        obstacles += wall((0.38, -0.39), (1.43, -0.39), height=0.10) + wall((0.54, 0.39), (1.51, 0.39))
        if i == 7:
            obstacles.append(box(0.95, 0.26, 0.16, 0.28, 0.08))
    if i == 8:
        obstacles += [box(0.54, 0.38, 0.28, 0.20), box(0.94, 0.54, 0.24, 0.28)]
    if i == 9:
        obstacles += [box(0.50, -0.22, 0.04, 0.04), box(1.07, 0.22, 0.04, 0.04)]
    if i == 10:
        obstacles += [box(1.11, -0.02, 0.28, 0.20, 0.10), box(0.51, 0.31, 0.16, 0.16)]
    limited = i in (3, 4, 5, 6, 7, 8, 9, 10) or restricted
    return obstacles, start, moves, False, None, SENSOR_LIMITED if limited else DIRECT


def mixed_case(i, rng):
    if i in (1, 6, 7, 9):
        obstacles, start, moves, auto, false, feasibility = corner({1: 13, 6: 9, 7: 6, 9: 7}[i], rng)
    elif i in (2, 3, 5, 8):
        obstacles, start, moves, auto, false, feasibility = (
            gap_case(9 if i == 8 else 2, rng) if i in (5, 8) else furniture_case(10, rng)
        )
    else:
        obstacles, start, moves, auto, false, feasibility = dead_end(rng.choice((1, 5, 7, 9, 12)), rng)
    side = 1 if rng.random() < 0.5 else -1
    for index in range({1: 2, 2: 3, 3: 2, 6: 4, 7: 3, 8: 2, 9: 2, 10: 4}.get(i, 1)):
        x = rng.uniform(-0.55, 1.45)
        y = side * rng.uniform(0.97, 1.50)
        if i == 1:
            obstacles.append(box(x, y, 0.64, 0.07, 0.40, rng.uniform(-0.65, 0.65)))
        else:
            obstacles.append(box(x, y, rng.choice((0.16, 0.28)), 0.20, rng.choice((0.24, 0.40)),
                                 rng.uniform(-0.5, 0.5)))
    if i == 3:
        obstacles += wall((0.25, -1.03), (1.78, -1.03))
    if i in (6, 7):
        for x0, x1 in ((-0.9, -0.13), (0.45, 1.30)):
            obstacles += wall((x0, -1.40), (x1, -1.40))
            obstacles += wall((x0, -1.40), (x0, -0.75)) + wall((x1, -1.40), (x1, -0.75))
    return obstacles, start, moves, auto, false, feasibility


def footprint_clearance(poses: np.ndarray, obstacles: tuple[Obstacle, ...], margin=MARGIN) -> np.ndarray:
    """Separating-axis lower bound for signed clearance, with a box enclosing each cylinder."""
    solids = [o for o in obstacles if o.position[2] - o.size[2] / 2 <= BODY_TOP + margin]
    if not solids:
        return np.full(len(poses), BOUNDS)
    dims = np.array([o.size[:2] for o in solids]) / 2
    box_angles = np.array([o.yaw for o in solids])
    yaw = poses[:, 2:3]
    center = poses[:, :2] + 0.5 * (BODY[0] + BODY[1]) * np.column_stack((np.cos(yaw[:, 0]), np.sin(yaw[:, 0])))
    diff = np.array([o.position[:2] for o in solids])[None] - center[:, None]
    hx, hy = (BODY[1] - BODY[0]) / 2 + margin, BODY[3] + margin
    cx, sx = np.cos(yaw), np.sin(yaw)
    cb, sb = np.cos(box_angles), np.sin(box_angles)
    cr, sr = abs(np.cos(yaw - box_angles)), abs(np.sin(yaw - box_angles))
    dx, dy = diff[:, :, 0], diff[:, :, 1]
    separation = np.maximum.reduce((
        abs(dx * cx + dy * sx) - hx - dims[:, 0] * cr - dims[:, 1] * sr,
        abs(-dx * sx + dy * cx) - hy - dims[:, 0] * sr - dims[:, 1] * cr,
        abs(dx * cb + dy * sb) - dims[:, 0] - hx * cr - hy * sr,
        abs(-dx * sb + dy * cb) - dims[:, 1] - hx * sr - hy * cr,
    ))
    return separation.min(axis=1)


def make_layout(type_id: str, seed: int, variant: int = 0) -> Layout:
    if type_id not in TYPE_IDS:
        raise ValueError(f"Unknown QCar environment type {type_id}.")
    rng = Random(seed)
    group, index = type_id[0], int(type_id[1:])
    builder = dict(A=dead_end, B=corner, C=gap_case, D=furniture_case, E=limited_case, F=mixed_case)[group]
    for _ in range(60):
        args = (index, rng, variant % 2 == 1) if group == "E" else (index, rng)
        obstacles, start, moves, auto, false, feasibility = builder(*args)
        path, junctions = route(start, moves)
        clearances = footprint_clearance(path, tuple(obstacles))
        if clearances[0] <= 0:
            continue
        if feasibility not in (INFEASIBLE, SENSOR_LIMITED) and clearances.min() <= 0.0:
            continue
        # Bound the missed motion between samples by the margin in the SAT footprint test.
        if any(abs(k) > 1 / RADIUS + 1e-8 for _, k in moves):
            raise ValueError("Witness curvature exceeds the QCar steering envelope.")
        goals = (junctions[-1],)
        if not auto and len(junctions) >= 3 and all(distance > 0 for distance, _ in moves):
            goals = tuple(junctions[i] for i in range(1, len(junctions), 2))
            if goals[-1] != junctions[-1]:
                goals += (junctions[-1],)
        item = Layout(type_id, tuple(obstacles), path, tuple(1 if d > 0 else -1 for d, _ in moves),
                      goals, feasibility, auto, false)
        mirror = 1 if type_id in ("B01", "B02") else rng.choice((-1, 1))
        return transform(item, rng.uniform(-pi, pi), mirror)
    raise ValueError(f"Could not certify a collision-free spawn and witness for {type_id}, seed {seed}.")


def transform(layout: Layout, yaw: float, mirror: int) -> Layout:
    def xy(x, y):
        return x * cos(yaw) - mirror * y * sin(yaw), x * sin(yaw) + mirror * y * cos(yaw)

    def pose(p):
        return (*xy(p[0], p[1]), yaw + mirror * p[2])

    obstacles = tuple(replace(o, position=(*xy(*o.position[:2]), o.position[2]), yaw=yaw + mirror * o.yaw)
                      for o in layout.obstacles)
    return replace(layout, obstacles=obstacles, witness=np.array([pose(p) for p in layout.witness]),
                   goals=tuple(pose(p) for p in layout.goals),
                   false_gap=None if layout.false_gap is None else pose(layout.false_gap))
