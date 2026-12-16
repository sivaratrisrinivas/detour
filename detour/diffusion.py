"""Gaussian diffusion over the route image, with the model predicting the
clean route directly (x0-prediction), and a deterministic DDIM sampler.

Route values: +1 on the route, -1 elsewhere. The sampler returns the model's
guess of the clean route at every step, which is what the page animates:
early guesses can light up several roads at once.
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F


def alpha_bar(t: torch.Tensor) -> torch.Tensor:
    """Cosine schedule, t in [0, 1]."""
    s = 0.008
    f = torch.cos((t + s) / (1 + s) * math.pi / 2) ** 2
    f0 = math.cos(s / (1 + s) * math.pi / 2) ** 2
    return (f / f0).clamp(1e-5, 0.9999)


def training_loss(model, route01: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
    """route01: (B,1,H,W) in {0,1}; cond: (B,3,H,W) streets/start/end."""
    B = route01.shape[0]
    x0 = route01 * 2 - 1
    t = torch.rand(B, device=route01.device)
    ab = alpha_bar(t)[:, None, None, None]
    xt = ab.sqrt() * x0 + (1 - ab).sqrt() * torch.randn_like(x0)
    logits = model(torch.cat([xt, cond], 1), t)
    # Route pixels are rare; weight them up so the model doesn't learn "all off".
    pos = route01.mean().clamp(min=1e-3)
    w = torch.where(route01 > 0.5, 0.5 / pos, 0.5 / (1 - pos))
    return F.binary_cross_entropy_with_logits(logits, route01, weight=w)


def ddim_timesteps(steps: int) -> np.ndarray:
    return np.linspace(1.0, 0.0, steps + 1)


@torch.no_grad()
def sample(model, cond: torch.Tensor, steps: int = 25, seed: int = 0, keep_trajectory: bool = False,
           steer=None):
    """Returns (final probability map (B,H,W), list of per-step probability maps).

    model: a torch module or any callable (x, t) -> logits.
    steer: optional callable logits -> logits applied at every step, used for
    training-free guidance (e.g. pushing logits down on main roads).
    """
    B, _, H, W = cond.shape
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(B, 1, H, W, generator=g)
    ts = ddim_timesteps(steps)
    traj = []
    prob = None
    for i in range(steps):
        t, t_next = float(ts[i]), float(ts[i + 1])
        tt = torch.full((B,), t)
        logits = model(torch.cat([x, cond], 1), tt)
        if steer is not None:
            logits = steer(logits)
        prob = torch.sigmoid(logits)
        x0 = prob * 2 - 1
        ab = alpha_bar(torch.tensor(t))
        ab_next = alpha_bar(torch.tensor(t_next)) if t_next > 0 else torch.tensor(1.0)
        eps = (x - ab.sqrt() * x0) / (1 - ab).sqrt()
        x = ab_next.sqrt() * x0 + (1 - ab_next).sqrt() * eps
        if keep_trajectory:
            traj.append(prob[:, 0].clone())
    return prob[:, 0], traj
