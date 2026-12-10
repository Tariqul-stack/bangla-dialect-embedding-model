"""
State Space Model (SSM) mixers: Mamba-1, Mamba-2 and Mamba-3 style layers.

All three are written in pure PyTorch so they run on any device (CPU, T4,
Apple Silicon). When ``use_cuda_kernels=True`` and the ``mamba-ssm`` package
is installed, the official CUDA layers are used instead for Mamba-1/Mamba-2.

Implementation notes
--------------------
* ``Mamba1Mixer`` — selective scan (S6) from Gu & Dao (2023): per-channel
  diagonal A (d_inner x d_state), input-dependent dt, B, C. The recurrence is
  computed exactly with a sequential scan over the sequence.
* ``Mamba2Mixer`` — SSD layer from Dao & Gu (2024): one scalar A per head,
  shared B/C (ngroups = 1), gated RMSNorm before the output projection. The
  scan is computed exactly in its quadratic "dual" (attention-like) form,
  which is efficient for the short sequences used here (L <= 512).
* ``Mamba3Mixer`` — Mamba-3 style layer (Lahoti et al., 2025) built on SSD:
    1. trapezoidal (generalised) discretisation with a learned,
       input-dependent mixing coefficient lambda,
    2. complex-valued state transitions, implemented as data-dependent
       rotary embeddings (RoPE) on B and C,
    3. RMS normalisation of B and C ("BC-norm").
  For a controlled comparison it keeps the same short causal convolution as
  Mamba-2 (the paper removes it) and does not use the MIMO variant.

The exact sequential recurrences used as ground truth are in
``tests/test_ssm.py``.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


# ─────────────────────────────────────────────────────────────────────────────
# Optional CUDA kernels
# ─────────────────────────────────────────────────────────────────────────────
def _cuda_mamba_layers():
    """Return (Mamba, Mamba2) classes from mamba-ssm, or (None, None)."""
    try:
        from mamba_ssm import Mamba, Mamba2  # type: ignore
        return Mamba, Mamba2
    except Exception:  # ImportError or a broken CUDA build
        return None, None


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────
class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_f = x.float()
        x_f = x_f * torch.rsqrt(x_f.pow(2).mean(-1, keepdim=True) + self.eps)
        return (x_f * self.weight.float()).to(x.dtype)


def segsum(x: torch.Tensor) -> torch.Tensor:
    """
    Stable segment sum.  x: (..., T)  ->  (..., T, T) with
        out[..., i, j] = sum_{k=j+1..i} x[..., k]   for i >= j
                       = -inf                       for i <  j
    so that exp(out) is the lower-triangular decay matrix of an SSM.
    """
    T = x.size(-1)
    x = x.unsqueeze(-1).expand(*x.shape, T)                       # (..., T, T)
    strict = torch.tril(torch.ones(T, T, dtype=torch.bool, device=x.device), -1)
    x = x.masked_fill(~strict, 0.0)
    out = torch.cumsum(x, dim=-2)
    lower = torch.tril(torch.ones(T, T, dtype=torch.bool, device=x.device), 0)
    return out.masked_fill(~lower, float("-inf"))


def _init_dt_bias(n: int, dt_min: float = 1e-3, dt_max: float = 1e-1) -> torch.Tensor:
    """Mamba initialisation: dt ~ LogUniform(dt_min, dt_max), stored as inverse-softplus."""
    dt = torch.exp(torch.rand(n) * (math.log(dt_max) - math.log(dt_min)) + math.log(dt_min))
    dt = dt.clamp(min=1e-4)
    return dt + torch.log(-torch.expm1(-dt))


class _CausalConv(nn.Module):
    """Depthwise causal 1-D convolution over the sequence dimension."""

    def __init__(self, channels: int, kernel: int):
        super().__init__()
        self.conv = nn.Conv1d(channels, channels, kernel, groups=channels, padding=kernel - 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:        # (B, L, C)
        L = x.size(1)
        return self.conv(x.transpose(1, 2))[..., :L].transpose(1, 2)


def _rotate_pairs(x: torch.Tensor, angle: torch.Tensor) -> torch.Tensor:
    """Rotate consecutive pairs of the last dim of x by `angle` (RoPE)."""
    x1, x2 = x[..., 0::2], x[..., 1::2]
    cos, sin = torch.cos(angle), torch.sin(angle)
    out = torch.stack((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1)
    return out.flatten(-2)


# ─────────────────────────────────────────────────────────────────────────────
# Mamba-1 (S6 selective scan)
# ─────────────────────────────────────────────────────────────────────────────
class Mamba1Mixer(nn.Module):
    def __init__(self, d_model: int, d_state: int = 16, d_conv: int = 4, expand: int = 2, **_):
        super().__init__()
        self.d_inner = expand * d_model
        self.d_state = d_state
        self.dt_rank = math.ceil(d_model / 16)

        self.in_proj = nn.Linear(d_model, 2 * self.d_inner, bias=False)
        self.conv = _CausalConv(self.d_inner, d_conv)
        self.x_proj = nn.Linear(self.d_inner, self.dt_rank + 2 * d_state, bias=False)
        self.dt_proj = nn.Linear(self.dt_rank, self.d_inner, bias=False)
        self.dt_bias = nn.Parameter(_init_dt_bias(self.d_inner))

        A = torch.arange(1, d_state + 1, dtype=torch.float32).repeat(self.d_inner, 1)
        self.A_log = nn.Parameter(torch.log(A))                   # (d_inner, N)
        self.D = nn.Parameter(torch.ones(self.d_inner))
        self.out_proj = nn.Linear(self.d_inner, d_model, bias=False)

    def forward(self, u: torch.Tensor) -> torch.Tensor:
        x, z = self.in_proj(u).chunk(2, dim=-1)                   # (B, L, Di)
        x = F.silu(self.conv(x))

        dt, Bm, Cm = torch.split(self.x_proj(x), [self.dt_rank, self.d_state, self.d_state], dim=-1)
        dt = F.softplus(self.dt_proj(dt) + self.dt_bias)          # (B, L, Di)
        A = -torch.exp(self.A_log.float())                        # (Di, N)

        dA = torch.exp(dt.unsqueeze(-1) * A)                      # (B, L, Di, N)
        dBx = (dt * x).unsqueeze(-1) * Bm.unsqueeze(2)            # (B, L, Di, N)

        h = torch.zeros_like(dA[:, 0])
        ys = []
        for t in range(u.size(1)):                                # exact recurrence
            h = dA[:, t] * h + dBx[:, t]
            ys.append(torch.einsum("bdn,bn->bd", h, Cm[:, t]))
        y = torch.stack(ys, dim=1) + x * self.D

        return self.out_proj(y * F.silu(z))


# ─────────────────────────────────────────────────────────────────────────────
# Mamba-2 (SSD)
# ─────────────────────────────────────────────────────────────────────────────
class Mamba2Mixer(nn.Module):
    def __init__(self, d_model: int, d_state: int = 64, d_conv: int = 4, expand: int = 2,
                 headdim: int = 64, **_):
        super().__init__()
        self.d_inner = expand * d_model
        if self.d_inner % headdim != 0:
            raise ValueError(f"d_inner={self.d_inner} must be divisible by headdim={headdim}")
        self.d_state = d_state
        self.headdim = headdim
        self.nheads = self.d_inner // headdim

        # z, x, B, C, dt  (ngroups = 1)
        self.in_proj = nn.Linear(d_model, 2 * self.d_inner + 2 * d_state + self.nheads, bias=False)
        self.conv = _CausalConv(self.d_inner + 2 * d_state, d_conv)
        self.dt_bias = nn.Parameter(_init_dt_bias(self.nheads))
        self.A_log = nn.Parameter(torch.log(torch.empty(self.nheads).uniform_(1, 16)))
        self.D = nn.Parameter(torch.ones(self.nheads))
        self.norm = RMSNorm(self.d_inner)
        self.out_proj = nn.Linear(self.d_inner, d_model, bias=False)

    def _split(self, u):
        z, xBC, dt = torch.split(
            self.in_proj(u), [self.d_inner, self.d_inner + 2 * self.d_state, self.nheads], dim=-1)
        xBC = F.silu(self.conv(xBC))
        x, Bm, Cm = torch.split(xBC, [self.d_inner, self.d_state, self.d_state], dim=-1)
        dt = F.softplus(dt + self.dt_bias)                        # (B, L, H)
        return z, x, Bm, Cm, dt

    def forward(self, u: torch.Tensor) -> torch.Tensor:
        Bsz, L, _ = u.shape
        z, x, Bm, Cm, dt = self._split(u)
        A = -torch.exp(self.A_log.float())                        # (H,)
        x = x.view(Bsz, L, self.nheads, self.headdim)             # (B, L, H, P)

        decay = torch.exp(segsum((dt * A).transpose(1, 2)))       # (B, H, L, L)
        scores = torch.einsum("bln,bsn->bls", Cm, Bm)             # (B, L, L)
        M = scores.unsqueeze(1) * decay                           # (B, H, L, L)
        y = torch.einsum("bhls,bshp->blhp", M, x * dt.unsqueeze(-1))
        y = y + x * self.D.view(1, 1, -1, 1)

        y = self.norm(y.reshape(Bsz, L, self.d_inner) * F.silu(z))
        return self.out_proj(y)


# ─────────────────────────────────────────────────────────────────────────────
# Mamba-3 style (trapezoidal + complex/RoPE + BC-norm), built on SSD
# ─────────────────────────────────────────────────────────────────────────────
class Mamba3Mixer(nn.Module):
    def __init__(self, d_model: int, d_state: int = 64, d_conv: int = 4, expand: int = 2,
                 headdim: int = 64, **_):
        super().__init__()
        if d_state % 2 != 0:
            raise ValueError("Mamba3Mixer needs an even d_state (states are rotated in pairs)")
        self.d_inner = expand * d_model
        if self.d_inner % headdim != 0:
            raise ValueError(f"d_inner={self.d_inner} must be divisible by headdim={headdim}")
        self.d_state = d_state
        self.headdim = headdim
        self.nheads = self.d_inner // headdim
        self.n_angles = d_state // 2

        # z, x, B, C, dt, lambda, theta
        self.in_proj = nn.Linear(
            d_model,
            2 * self.d_inner + 2 * d_state + 2 * self.nheads + self.n_angles,
            bias=False,
        )
        self.conv = _CausalConv(self.d_inner + 2 * d_state, d_conv)
        self.B_norm = RMSNorm(d_state)
        self.C_norm = RMSNorm(d_state)
        self.dt_bias = nn.Parameter(_init_dt_bias(self.nheads))
        self.lam_bias = nn.Parameter(torch.zeros(self.nheads))   # sigmoid(0) = 0.5 → trapezoid
        self.A_log = nn.Parameter(torch.log(torch.empty(self.nheads).uniform_(1, 16)))
        self.D = nn.Parameter(torch.ones(self.nheads))
        self.norm = RMSNorm(self.d_inner)
        self.out_proj = nn.Linear(self.d_inner, d_model, bias=False)

    def forward(self, u: torch.Tensor) -> torch.Tensor:
        Bsz, L, _ = u.shape
        H, P = self.nheads, self.headdim
        z, xBC, dt, lam, theta = torch.split(
            self.in_proj(u),
            [self.d_inner, self.d_inner + 2 * self.d_state, H, H, self.n_angles],
            dim=-1,
        )
        xBC = F.silu(self.conv(xBC))
        x, Bm, Cm = torch.split(xBC, [self.d_inner, self.d_state, self.d_state], dim=-1)
        Bm, Cm = self.B_norm(Bm), self.C_norm(Cm)

        dt = F.softplus(dt + self.dt_bias)                        # (B, L, H)
        lam = torch.sigmoid(lam + self.lam_bias)                  # (B, L, H)
        A = -torch.exp(self.A_log.float())                        # (H,)
        x = x.view(Bsz, L, H, P)

        # Complex transition = rotation by a data-dependent, cumulative angle.
        angle = torch.cumsum(dt.unsqueeze(-1) * theta.unsqueeze(2), dim=1)   # (B, L, H, N/2)
        B_rot = _rotate_pairs(Bm.unsqueeze(2), angle)                         # (B, L, H, N)
        C_rot = _rotate_pairs(Cm.unsqueeze(2), angle)

        # Previous-step input (B_{t-1} x_{t-1}, in its own rotated frame t-1)
        # enters the state at step t.
        B_prev_rot = F.pad(B_rot, (0, 0, 0, 0, 1, 0))[:, :-1]
        x_prev = F.pad(x, (0, 0, 0, 0, 1, 0))[:, :-1]

        dA = dt * A                                                # (B, L, H)
        gamma = lam * dt                                           # weight on current input
        beta = (1.0 - lam) * dt * torch.exp(dA)                    # weight on previous input
        beta = beta.masked_fill(
            torch.arange(L, device=u.device).view(1, L, 1) == 0, 0.0)

        decay = torch.exp(segsum(dA.transpose(1, 2)))              # (B, H, L, L)
        s_cur = torch.einsum("blhn,bshn->bhls", C_rot, B_rot) * decay
        s_prev = torch.einsum("blhn,bshn->bhls", C_rot, B_prev_rot) * decay
        y = (torch.einsum("bhls,bshp->blhp", s_cur, x * gamma.unsqueeze(-1))
             + torch.einsum("bhls,bshp->blhp", s_prev, x_prev * beta.unsqueeze(-1)))
        y = y + x * self.D.view(1, 1, -1, 1)

        y = self.norm(y.reshape(Bsz, L, self.d_inner) * F.silu(z))
        return self.out_proj(y)


# ─────────────────────────────────────────────────────────────────────────────
# Residual block + factory
# ─────────────────────────────────────────────────────────────────────────────
MIXERS = {"mamba1": Mamba1Mixer, "mamba2": Mamba2Mixer, "mamba3": Mamba3Mixer}


def build_mixer(architecture: str, d_model: int, d_state: int, d_conv: int, expand: int,
                headdim: int, use_cuda_kernels: bool = False) -> nn.Module:
    if architecture not in MIXERS:
        raise ValueError(f"Unknown SSM architecture '{architecture}'. Choose from {list(MIXERS)}")
    if use_cuda_kernels:
        Mamba, Mamba2 = _cuda_mamba_layers()
        if architecture == "mamba1" and Mamba is not None:
            return Mamba(d_model=d_model, d_state=d_state, d_conv=d_conv, expand=expand)
        if architecture == "mamba2" and Mamba2 is not None:
            return Mamba2(d_model=d_model, d_state=d_state, d_conv=d_conv, expand=expand,
                          headdim=headdim)
        print(f"[ssm] CUDA kernel for {architecture} unavailable — using pure-PyTorch layer.")
    return MIXERS[architecture](d_model=d_model, d_state=d_state, d_conv=d_conv,
                                expand=expand, headdim=headdim)


class SSMBlock(nn.Module):
    """Pre-norm residual block:  x + Dropout(Mixer(LayerNorm(x)))."""

    def __init__(self, architecture: str, d_model: int, d_state: int = 16, d_conv: int = 4,
                 expand: int = 2, headdim: int = 64, dropout: float = 0.1,
                 use_cuda_kernels: bool = False):
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.mixer = build_mixer(architecture, d_model, d_state, d_conv, expand, headdim,
                                 use_cuda_kernels)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.dropout(self.mixer(self.norm(x)))
