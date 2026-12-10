"""Training-only progress and pose-revisit monitor; no actor inputs."""
import math
import torch


class ProgressMonitor:
    def __init__(self, n, dt, device):
        self.dt = dt
        self.length = math.ceil(4.0 / dt) + 1
        self.slots = torch.arange(self.length, device=device)
        self.cursor = 0
        self.ready = torch.zeros(n, dtype=torch.bool, device=device)
        self.cost_ref = torch.zeros(n, device=device)
        self.nav_ref = torch.zeros_like(self.cost_ref)
        self.age = torch.zeros_like(self.cost_ref)
        self.stall = torch.zeros_like(self.cost_ref)
        self.loop = torch.zeros_like(self.cost_ref)
        self.history = torch.zeros(n, self.length, 4, device=device)
        self.valid = torch.zeros(n, self.length, dtype=torch.bool, device=device)

    def reset(self, ids):
        self.ready[ids] = False
        self.valid[ids] = False
        for t in (self.cost_ref, self.nav_ref, self.age, self.stall, self.loop):
            t[ids] = 0.

    def step(self, xy, yaw, travel, cost, nav, active, navigable):
        first = active & ~self.ready
        cost_gain = active & self.ready & (cost <= self.cost_ref - .06)
        nav_gain = active & self.ready & (nav >= self.nav_ref + .025)
        self.cost_ref.copy_(torch.where(first | cost_gain, cost, self.cost_ref))
        self.nav_ref.copy_(torch.where(first | nav_gain, nav, self.nav_ref))
        improved = first | cost_gain | nav_gain
        self.ready |= active
        self.age.copy_(torch.where(improved | (active & navigable), 0.,
                                   self.age + active.float() * self.dt))
        # Penalize lack of task progress, not low speed or necessary gear changes.
        self.stall.copy_((active & ~navigable).float() * ((self.age - 3.) / 2.).clamp(0., 1.))
        # Returning to a similar pose after actual travel, without recent progress.
        lag = ((self.cursor - self.slots) % self.length) * self.dt
        close = (self.history[..., :2] - xy[:, None]).norm(dim=-1) < .07
        angle = self.history[..., 2] - yaw[:, None]
        aligned = torch.atan2(angle.sin(), angle.cos()).abs() < math.radians(10.)
        moved = travel[:, None] - self.history[..., 3] >= .18
        revisit = (self.valid & close & aligned & moved & (lag >= 1.)).any(dim=-1)
        self.loop.copy_((active & ~navigable & (self.age >= 2.) & revisit).float())
        self.history[:, self.cursor] = torch.cat((xy, yaw[:, None], travel[:, None]), dim=-1)
        self.valid[:, self.cursor] = active & ~navigable
        self.cursor = (self.cursor + 1) % self.length
