"""A small U-Net that looks at the street image plus a noisy route image and
predicts the clean route (as logits, one per pixel).

Input channels: [noisy route, streets, start dot, end dot] at 64x64.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def timestep_embedding(t: torch.Tensor, dim: int) -> torch.Tensor:
    """t in [0, 1] (float), sinusoidal embedding."""
    half = dim // 2
    freqs = torch.exp(-math.log(10000.0) * torch.arange(half, dtype=torch.float32, device=t.device) / half)
    args = (t.float() * 1000.0)[:, None] * freqs[None]
    return torch.cat([torch.sin(args), torch.cos(args)], dim=-1)


class ResBlock(nn.Module):
    def __init__(self, cin: int, cout: int, tdim: int):
        super().__init__()
        self.n1 = nn.GroupNorm(8, cin)
        self.c1 = nn.Conv2d(cin, cout, 3, padding=1)
        self.t = nn.Linear(tdim, cout)
        self.n2 = nn.GroupNorm(8, cout)
        self.c2 = nn.Conv2d(cout, cout, 3, padding=1)
        self.skip = nn.Conv2d(cin, cout, 1) if cin != cout else nn.Identity()

    def forward(self, x, temb):
        h = self.c1(F.silu(self.n1(x)))
        h = h + self.t(temb)[:, :, None, None]
        h = self.c2(F.silu(self.n2(h)))
        return h + self.skip(x)


class Attention(nn.Module):
    def __init__(self, ch: int, heads: int = 4):
        super().__init__()
        self.n = nn.GroupNorm(8, ch)
        self.qkv = nn.Conv2d(ch, ch * 3, 1)
        self.out = nn.Conv2d(ch, ch, 1)
        self.heads = heads

    def forward(self, x):
        B, C, H, W = x.shape
        q, k, v = self.qkv(self.n(x)).reshape(B, 3, self.heads, C // self.heads, H * W).unbind(1)
        attn = torch.softmax(torch.einsum("bhcn,bhcm->bhnm", q, k) / math.sqrt(C // self.heads), dim=-1)
        h = torch.einsum("bhnm,bhcm->bhcn", attn, v).reshape(B, C, H, W)
        return x + self.out(h)


class RouteUNet(nn.Module):
    def __init__(self, base: int = 32, mults=(1, 2, 4, 4), attn_levels=(2, 3), in_ch: int = 4):
        super().__init__()
        tdim = base * 4
        self.tdim = base
        self.temb = nn.Sequential(nn.Linear(base, tdim), nn.SiLU(), nn.Linear(tdim, tdim))
        self.inp = nn.Conv2d(in_ch, base, 3, padding=1)
        chs = [base * m for m in mults]
        self.down = nn.ModuleList()
        self.down_attn = nn.ModuleList()
        self.pool = nn.ModuleList()
        prev = base
        for i, ch in enumerate(chs):
            self.down.append(ResBlock(prev, ch, tdim))
            self.down_attn.append(Attention(ch) if i in attn_levels else nn.Identity())
            self.pool.append(nn.Conv2d(ch, ch, 3, stride=2, padding=1) if i < len(chs) - 1 else nn.Identity())
            prev = ch
        self.mid1 = ResBlock(prev, prev, tdim)
        self.mid_attn = Attention(prev)
        self.mid2 = ResBlock(prev, prev, tdim)
        self.up = nn.ModuleList()
        self.up_attn = nn.ModuleList()
        for i, ch in reversed(list(enumerate(chs))):
            self.up.append(ResBlock(prev + ch, ch, tdim))
            self.up_attn.append(Attention(ch) if i in attn_levels else nn.Identity())
            prev = ch
        self.outn = nn.GroupNorm(8, prev)
        self.out = nn.Conv2d(prev, 1, 3, padding=1)

    def forward(self, x, t):
        temb = self.temb(timestep_embedding(t, self.tdim))
        h = self.inp(x)
        skips = []
        for blk, at, pool in zip(self.down, self.down_attn, self.pool):
            h = at(blk(h, temb))
            skips.append(h)
            h = pool(h)
        h = self.mid2(self.mid_attn(self.mid1(h, temb)), temb)
        for blk, at in zip(self.up, self.up_attn):
            s = skips.pop()
            if h.shape[-1] != s.shape[-1]:
                h = F.interpolate(h, size=s.shape[-2:], mode="nearest")
            h = at(blk(torch.cat([h, s], 1), temb))
        return self.out(F.silu(self.outn(h)))


def n_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())
