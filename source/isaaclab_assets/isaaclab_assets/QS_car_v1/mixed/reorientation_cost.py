"""V4 fine local recovery cost, preserving the V3 layout and forward planner.

The local lattice is a training heuristic, not a continuous collision proof.
Its boundary is anchored to the V3 field and its interior to the sampled
recovery witness. The policy does not observe the field or the witness.
"""
from functools import lru_cache
from math import pi

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra

from .layouts import BOUNDS, RADIUS, REAR_X, footprint_clearance
from .generalized_layouts import HANDOFF_MARGIN, SAMPLE_PAD, local_path, world_paths
from .navigation_layouts import COST_CAP, GRID, HALF, SIDE, YAW_BINS

LOCAL_GRID = .05
LOCAL_HALF = 16
LOCAL_SIDE = 2 * LOCAL_HALF + 1
LOCAL_YAW_BINS = 72
LOCAL_RADIUS = LOCAL_HALF * LOCAL_GRID
BLEND_WIDTH = .20
LENGTHS = (.05, .10, .20, .30)


def shifted(array, dx, dy, heading):
    out = np.zeros(array.shape[:2], dtype=bool)
    x0, x1 = max(0, -dx), min(LOCAL_SIDE, LOCAL_SIDE-dx)
    y0, y1 = max(0, -dy), min(LOCAL_SIDE, LOCAL_SIDE-dy)
    if x0 < x1 and y0 < y1:
        out[x0:x1,y0:y1] = array[x0+dx:x1+dx,y0+dy:y1+dy,heading]
    return out


@lru_cache(maxsize=1)
def local_offsets():
    """Integer heading changes with curvature within the physical limit."""
    angle = 2*pi/LOCAL_YAW_BINS
    result = []
    for gear in (1, -1):
        for length in LENGTHS:
            n = int(np.floor(length / RADIUS / angle + 1e-9))
            turns = sorted({0, -n, n, -(n//2), n//2})
            for turn in turns:
                path = local_path(gear*length, turn*angle/length)
                offsets = []
                for h in range(LOCAL_YAW_BINS):
                    p = world_paths(path, (0.,0.,h*angle))
                    xy = np.rint(p[:,:2]/LOCAL_GRID).astype(int)
                    yaw = np.rint(p[:,2]/angle).astype(int)%LOCAL_YAW_BINS
                    samples = tuple(dict.fromkeys(zip(xy[:,0],xy[:,1],yaw)))
                    offsets.append((samples,(int(xy[-1,0]),int(xy[-1,1]),int(yaw[-1]))))
                result.append((length, offsets))
    return tuple(result)


def coarse_lookup(field, x, y, yaw):
    i = np.rint(x/GRID).astype(int)+HALF
    j = np.rint(y/GRID).astype(int)+HALF
    k = np.rint(yaw*YAW_BINS/(2*pi)).astype(int)%YAW_BINS
    valid = (i>=0)&(i<SIDE)&(j>=0)&(j<SIDE)
    return np.where(valid, field[i.clip(0,SIDE-1),j.clip(0,SIDE-1),k], COST_CAP)


def build_local_cost(layout):
    """A 1.6 m square patch centered on the initial base pose.

    Reverse Dijkstra with forward and reverse short strokes. The coarse field
    remains the fallback outside the patch and wherever fine support is absent.
    """
    spawn = np.asarray(layout.witness[0], dtype=float)
    coords = (np.arange(LOCAL_SIDE)-LOCAL_HALF)*LOCAL_GRID
    angles = np.arange(LOCAL_YAW_BINS)*2*pi/LOCAL_YAW_BINS
    x,y,a = np.meshgrid(coords+spawn[0],coords+spawn[1],angles,indexing="ij")
    flat = np.stack((x,y,a),axis=-1).reshape(-1,3)
    free = np.concatenate([
        footprint_clearance(flat[i:i+4096],layout.obstacles,HANDOFF_MARGIN+SAMPLE_PAD)
        for i in range(0,len(flat),4096)
    ]).reshape(x.shape)>0
    free &= (np.abs(x)<BOUNDS-.30)&(np.abs(y)<BOUNDS-.30)
    size = free.size
    # Anchor boundary to the coarse field; do not seed every interior coarse
    # zero, which would reproduce the coarse field's false shortcuts.
    coarse = coarse_lookup(layout.cost_field,x,y,a)
    border = np.maximum(np.abs(x-spawn[0]),np.abs(y-spawn[1])) >= LOCAL_RADIUS-.15-1e-9
    anchor = np.full(size,COST_CAP,dtype=np.float64)
    ids = np.flatnonzero((free & border & (coarse<COST_CAP)).ravel())
    anchor[ids] = coarse.ravel()[ids]
    # Continuous witness samples include the 5 cm recovery strokes found by V3.
    # Anchor remaining rear-axle travel, without making witness poses mandatory.
    witness = np.asarray(layout.witness,dtype=float)
    rear = witness[:,:2]+REAR_X*np.stack((np.cos(witness[:,2]),np.sin(witness[:,2])),axis=-1)
    lengths = np.linalg.norm(np.diff(rear,axis=0),axis=1)
    remaining = np.r_[np.cumsum(lengths[::-1])[::-1],0.]
    for p,cost in zip(witness,remaining):
        i,j = np.rint((p[:2]-spawn[:2])/LOCAL_GRID).astype(int)+LOCAL_HALF
        k = int(round(p[2]*LOCAL_YAW_BINS/(2*pi)))%LOCAL_YAW_BINS
        if 0<=i<LOCAL_SIDE and 0<=j<LOCAL_SIDE and free[i,j,k]:
            idx = np.ravel_multi_index((i,j,k),free.shape)
            anchor[idx] = min(anchor[idx],cost)
    ids = np.flatnonzero(anchor<COST_CAP)
    if not len(ids):
        return np.full(free.shape,COST_CAP,dtype=np.float32)
    keys,weights = [],[]
    for length, offsets in local_offsets():
        for h,(samples,(dx,dy,th)) in enumerate(offsets):
            if dx==0 and dy==0 and th==h:
                continue
            ok = free[...,h].copy()
            for sx,sy,sh in samples:
                ok &= shifted(free,sx,sy,sh)
            i,j = np.nonzero(ok)
            if not len(i):
                continue
            u = np.ravel_multi_index((i,j,np.full_like(i,h)),free.shape)
            v = np.ravel_multi_index((i+dx,j+dy,np.full_like(i,th)),free.shape)
            # Reverse edge for Dijkstra from handoff/anchor to predecessor.
            keys.append(v.astype(np.int64)*size+u)
            weights.append(np.full(len(u),length,dtype=np.float32))
    if keys:
        key = np.concatenate(keys)
        w = np.concatenate(weights)
        order = np.argsort(key)
        key,w = key[order],w[order]
        first = np.r_[0,np.flatnonzero(key[1:]!=key[:-1])+1]
        # Sparse COO would SUM duplicate edges. Keep the shortest instead.
        w = np.minimum.reduceat(w,first)
        key = key[first]
        row,col = key//size,key%size
    else:
        row=col=np.empty(0,dtype=np.int64)
        w=np.empty(0,dtype=np.float32)
    graph = coo_matrix((np.r_[w,anchor[ids]],
                        (np.r_[row,np.full(len(ids),size)],np.r_[col,ids])),
                       shape=(size+1,size+1)).tocsr()
    cost = dijkstra(graph,directed=True,indices=size)[:-1]
    return np.minimum(cost,COST_CAP).reshape(free.shape).astype(np.float32)
