"""Read the shared terminal masks in priority order."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab.envs.mdp import time_out

from .task_state import task_signals

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def out_of_region(env: ManagerBasedRLEnv) -> torch.Tensor:
    return task_signals(env).out_of_region


def success(env: ManagerBasedRLEnv) -> torch.Tensor:
    return task_signals(env).success


def task_time_out(env: ManagerBasedRLEnv) -> torch.Tensor:
    signals = task_signals(env)
    return time_out(env) & ~(signals.collision | signals.out_of_region | signals.success)
