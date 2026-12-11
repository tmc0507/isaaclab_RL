"""V4.2 aligned recovery bank, derived locally from V3 goal_layouts.py.

A continuous sampled witness must reach a heading-aligned, clear-front pose
with a forward continuation toward the waypoint. Lattice cost is a heuristic.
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

from .layouts import BOUNDS, DIRECT, MULTIPOINT, REPOSITION, TYPE_IDS, footprint_clearance, transform, wall
from .generalized_layouts import _obstacles, clear_paths, local_path, world_paths, HANDOFF_MARGIN, SAMPLE_PAD, TYPES
from .navigation_layouts import (NavigationLayout, GRID, HALF, SIDE, YAW_BINS, STEP,
    COST_CAP, HORIZON, EXIT_RADIUS, MIN_DISPLACEMENT, RETURN_RADIUS, RETURN_ANGLE,
    CURVES, wrap, grid_index, lookup, shifted, graph_offsets, forward_templates)

from .reorientation_handoff import FRONT_REQUIRED_M, numpy_heading_ok

GOAL_TOL = .24
FORWARD_CAP = 30.
GOAL_MIN = 2.
GOAL_MAX = 3.2

@dataclass(frozen=True)
class GoalLayout(NavigationLayout):
    forward_field: np.ndarray | None = None


def goal_obstacles(type_id, rng):
    # Narrow U and explicit front/rear traps; do not require an impossible turn
    # inside a corridor. All accepted layouts still need a sampled witness.
    if type_id == "A02":
        half = rng.uniform(.44, .66)/2
        front = rng.uniform(.38,.80)
        return tuple(wall((front,-half),(front,half)) +
                     wall((-rng.uniform(.65,1.35),-half),(front,-half)) +
                     wall((-rng.uniform(.65,1.35),half),(front,half)))
    if type_id in ("D08","F02"):
        front = rng.uniform(.36,.58)
        rear = -rng.uniform(.36,.58)
        half = rng.uniform(.26,.55)
        offset = rng.uniform(-.10,.10) if type_id=="D08" else rng.uniform(-.22,.22)
        rear_half = half if type_id=="D08" else rng.uniform(.22,.48)
        return tuple(wall((front,-half),(front,half)) +
                     wall((rear,offset-rear_half),(rear,offset+rear_half)))
    return _obstacles(type_id,rng)


def forward_lookup(field, poses):
    poses = np.asarray(poses)
    i = np.rint(poses[...,0]/GRID).astype(int)+HALF
    j = np.rint(poses[...,1]/GRID).astype(int)+HALF
    k = np.rint(poses[...,2]*YAW_BINS/(2*pi)).astype(int)%YAW_BINS
    valid = (i>=0)&(i<SIDE)&(j>=0)&(j<SIDE)
    return np.where(valid,field[i.clip(0,SIDE-1),j.clip(0,SIDE-1),k],FORWARD_CAP)


def forward_options(pose, obstacles, spawn, goal, forward_field):
    paths = world_paths(forward_templates(),pose)
    revisit = ((np.linalg.norm(paths[...,:2]-spawn[:2],axis=-1)<RETURN_RADIUS)
               & (np.abs(wrap(paths[...,2]-spawn[2]))<RETURN_ANGLE))
    no_return = ~(np.maximum.accumulate(~revisit,axis=-1)&revisit).any(axis=-1)
    end = paths[:,-1]
    # A forward continuation must lead to the commanded goal in the proxy,
    # not just to any open space. A direct arrival also qualifies.
    direct = np.linalg.norm(end[:,:2]-goal[:2],axis=-1)<=GOAL_TOL
    useful = ((np.linalg.norm(end[:,:2]-spawn[:2],axis=-1)>=EXIT_RADIUS)
              & (np.linalg.norm(end[:,:2]-np.asarray(pose)[:2],axis=-1)>=MIN_DISPLACEMENT)
              & no_return & (direct | (forward_lookup(forward_field,end)<FORWARD_CAP)))
    valid = np.zeros(len(paths),dtype=bool)
    if useful.any():
        valid[useful] = clear_paths(paths[useful],obstacles,HANDOFF_MARGIN).all(axis=-1)
    return valid


def straight_clear(poses, obstacles):
    """Exact sampled straight footprint sweep, batched to bound RAM."""
    poses = np.asarray(poses).reshape(-1, 3)
    path = local_path(FRONT_REQUIRED_M, 0.)
    result = np.empty(len(poses), dtype=bool)
    for i in range(0, len(poses), 256):
        p = poses[i:i+256]
        c, s = np.cos(p[:, 2:3]), np.sin(p[:, 2:3])
        x, y, a = path.T
        world = np.stack((p[:, 0:1] + c*x - s*y,
                          p[:, 1:2] + s*x + c*y,
                          p[:, 2:3] + np.broadcast_to(a, (len(p), len(a)))), axis=-1)
        result[i:i+len(p)] = clear_paths(world, obstacles, HANDOFF_MARGIN).all(axis=-1)
    return result


def aligned_options(pose, obstacles, spawn, goal, forward_field):
    if not bool(numpy_heading_ok(pose, goal)):
        return False
    if not straight_clear(np.asarray(pose)[None], obstacles)[0]:
        return False
    return bool(forward_options(pose, obstacles, spawn, goal, forward_field).any())


def build_fields(obstacles, spawn, goal, witness=None):
    coords = (np.arange(SIDE)-HALF)*GRID
    headings = np.arange(YAW_BINS)*(2*pi/YAW_BINS)
    x,y,a = np.meshgrid(coords,coords,headings,indexing="ij")
    flat = np.stack((x,y,a),axis=-1).reshape(-1,3)
    free = np.concatenate([footprint_clearance(flat[i:i+4096],obstacles,HANDOFF_MARGIN+SAMPLE_PAD)
                           for i in range(0,len(flat),4096)]).reshape(x.shape)>0
    free &= (np.abs(x)<BOUNDS-.30)&(np.abs(y)<BOUNDS-.30)
    near = (np.hypot(x-spawn[0],y-spawn[1])<RETURN_RADIUS)&(np.abs(wrap(a-spawn[2]))<RETURN_ANGLE)
    edges=[]
    src,dst,fs,fd=[],[],[],[]
    for gear,offsets in graph_offsets():
        valid=np.empty_like(free)
        for h,(samples,(dx,dy,target_h)) in enumerate(offsets):
            ok=free[...,h].copy()
            for sx,sy,sh in samples:
                ok &= shifted(free,sx,sy,sh)
            valid[...,h]=ok
            i,j=np.nonzero(ok)
            u=np.ravel_multi_index((i,j,np.full_like(i,h)),free.shape)
            v=np.ravel_multi_index((i+dx,j+dy,np.full_like(i,target_h)),free.shape)
            src.append(u); dst.append(v)
            if gear>0:
                fs.append(u); fd.append(v)
        edges.append((gear,offsets,valid))
    def graph(ss,dd):
        u,v=np.concatenate(ss),np.concatenate(dd)
        g=coo_matrix((np.full(len(u),STEP),(v,u)),shape=(free.size,free.size)).tocsr()
        g.data[:]=STEP
        return g
    targets=np.flatnonzero((free & (np.hypot(x-goal[0],y-goal[1])<=GOAL_TOL)).ravel())
    if not len(targets):
        return np.full(free.shape,COST_CAP,np.float32),np.full(free.shape,FORWARD_CAP,np.float32)
    fwd=dijkstra(graph(fs,fd),directed=True,indices=targets,min_only=True)
    fwd=np.minimum(fwd,FORWARD_CAP).reshape(free.shape).astype(np.float32)
    reach=free & (fwd<FORWARD_CAP) & (np.hypot(x-spawn[0],y-spawn[1])>=EXIT_RADIUS)
    for _ in range(round(HORIZON/STEP)):
        nxt=np.zeros_like(free)
        for gear,offsets,valid in edges:
            if gear<0: continue
            for h,(_, (dx,dy,th)) in enumerate(offsets):
                nxt[...,h] |= valid[...,h]&shifted(reach&~near,dx,dy,th)
        reach=nxt
    # The coarse cost must point to aligned handoff poses, not the old V4 exits.
    # Reach is a forward lattice proxy; straight clearance is sampled exactly.
    candidates = np.flatnonzero(reach.ravel() & numpy_heading_ok(flat, goal))
    seeds = candidates[straight_clear(flat[candidates], obstacles)]
    g=graph(src,dst)
    if witness is None:
        cost=dijkstra(g,directed=True,indices=seeds,min_only=True) if len(seeds) else np.full(free.size,COST_CAP)
    else:
        lengths=np.linalg.norm(np.diff(witness[:,:2],axis=0),axis=1)
        remaining=np.r_[np.cumsum(lengths[::-1])[::-1],0.]
        anchors={int(i):0. for i in seeds}
        for pose,value in zip(witness,remaining):
            i,j,k=grid_index(pose)
            if 0<=i<SIDE and 0<=j<SIDE and free[i,j,k]:
                idx=np.ravel_multi_index((i,j,k),free.shape)
                anchors[idx]=min(anchors.get(idx,COST_CAP),float(value))
        g=g.tocoo()
        ids=np.array(list(anchors),dtype=np.int64)
        aug=coo_matrix((np.r_[g.data,list(anchors.values())],
                        (np.r_[g.row,np.full(len(ids),free.size)],np.r_[g.col,ids])),
                       shape=(free.size+1,free.size+1)).tocsr()
        cost=dijkstra(aug,directed=True,indices=free.size)[:-1]
    return np.minimum(cost,COST_CAP).reshape(free.shape).astype(np.float32),fwd


@lru_cache(maxsize=2)
def recovery_primitives(short=False):
    # A 0.30 m minimum stroke is too long for a car blocked at both ends.
    # Pad shorter paths by repeating their endpoint for batched SAT checks.
    lengths = (0.05, 0.10, 0.20, STEP) if short else (STEP,)
    actions = [(g, k, d) for g in (1, -1) for d in lengths for k in CURVES]
    paths = [local_path(g*d, k) for g,k,d in actions]
    n = max(map(len, paths))
    padded = np.stack([np.concatenate((p, np.repeat(p[-1:], n-len(p), axis=0))) for p in paths])
    return actions, padded, tuple(map(len, paths))


def search_witness(start, obstacles, field, goal, forward_field, max_nodes=600, short=False):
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
    def heuristic(pose):
        # Extra direction guidance when the snapped field is capped/ambiguous.
        delta = np.asarray(goal)[:2] - pose[:2]
        error = abs(wrap(np.arctan2(delta[1], delta[0]) - pose[2]))
        return lookup(field, pose) + .25 * error

    queue = [(heuristic(start), 0)]
    for _ in range(max_nodes):
        if not queue:
            break
        _, i = heappop(queue)
        pose, cost, parent, _, gear = nodes[i]
        if cost > best.get(key(pose, gear), np.inf) + 1e-8:
            continue
        if parent >= 0 and aligned_options(pose, obstacles, start, goal, forward_field):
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
            heappush(queue, (value + heuristic(endpoint), len(nodes)-1))
    return None


def make_layout(type_id, seed, attempts=120):
    rng=Random(seed)
    rejected=Counter()
    for _ in range(attempts):
        obstacles=goal_obstacles(type_id,rng)
        jitter=.04 if type_id=="A02" else .08
        start=np.array((rng.uniform(-jitter,jitter),rng.uniform(-jitter,jitter),rng.uniform(-.20,.20)))
        item=GoalLayout(type_id,obstacles,start[None],(),(tuple(start),),DIRECT,True)
        item=transform(item,rng.uniform(-pi,pi),rng.choice((-1,1)))
        start,obstacles=item.witness[0],item.obstacles
        if footprint_clearance(start[None],obstacles,HANDOFF_MARGIN+SAMPLE_PAD)[0]<=0:
            rejected["spawn"]+=1
            continue
        bearing=rng.uniform(-pi,pi)
        radius=rng.uniform(GOAL_MIN,GOAL_MAX)
        goal=start[:2]+radius*np.array((np.cos(bearing),np.sin(bearing)))
        if np.abs(goal).max()>min(BOUNDS-.45,HALF*GRID-.15):
            rejected["goal_bounds"]+=1
            continue
        field,fwd=build_fields(obstacles,start,goal)
        if forward_lookup(fwd,start)<FORWARD_CAP or forward_options(start,obstacles,start,goal,fwd).any():
            rejected["already_forward"]+=1
            continue
        initial=lookup(field,start)
        if initial<=1e-5:
            rejected["lattice_handoff"]+=1
            continue
        result=search_witness(start,obstacles,field,goal,fwd) if initial<COST_CAP else None
        if result is None:
            result=search_witness(start,obstacles,field,goal,fwd,max_nodes=2400,short=True)
        if result is None:
            rejected["witness_unknown"]+=1
            continue
        path,gears=result
        # Always anchor the aligned witness, including the fine local field later.
        field,fwd=build_fields(obstacles,start,goal,witness=path)
        if not aligned_options(path[-1], obstacles, start, goal, fwd):
            rejected["aligned_witness_invalid"]+=1
            continue
        kind=MULTIPOINT if len(set(gears))>1 else (DIRECT if gears[0]>0 else REPOSITION)
        return replace(item,witness=path,gears=gears,goals=((float(goal[0]),float(goal[1]),0.),),
                       feasibility=kind,cost_field=field,forward_field=fwd)
    raise ValueError(f"V4.2 no aligned clear-front witness: {type_id}, seed={seed}, rejected={dict(rejected)}")


@lru_cache(maxsize=4)
def aligned_goal_bank(type_ids,split,seed,variants,evaluation_class):
    if split not in ("train","eval") or variants<1 or evaluation_class not in ("all","feasible"):
        raise ValueError("V4.2 needs a feasible train/eval bank")
    if not type_ids or not set(type_ids).issubset(TYPES):
        raise ValueError(f"Select V4.2 families from {TYPES}")
    offset=3000000019 if split=="eval" else 0
    result = []
    for t in type_ids:
        for i in range(variants):
            item = make_layout(t, seed+offset+1000003*TYPE_IDS.index(t)+1009*i)
            result.append(item)
            print(f"[QCar V4.2] Aligned witness {t} {i+1}/{variants}", flush=True)
    return tuple(result)
