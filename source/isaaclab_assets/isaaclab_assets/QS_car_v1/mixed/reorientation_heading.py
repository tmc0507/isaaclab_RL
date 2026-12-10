"""Pure Torch waypoint direction shaping, independent of Isaac Sim."""
import torch


def waypoint_alignment(xy, yaw, goal):
    delta = goal-xy
    bearing = torch.atan2(delta[:,1],delta[:,0])-yaw
    # Bearing is undefined at the waypoint. No arrival bonus is intended.
    cosine = torch.where(delta.norm(dim=-1)>.05,bearing.cos(),0.)
    return cosine.clamp(-1.,1.)


def heading_potential(cosine, navigability):
    # A nonzero floor gives a direction signal while trapped. A signed
    # difference of this potential, not a per-step alignment bonus, is used.
    return (.35+.65*navigability.clamp(0.,1.))*(1.+cosine)


