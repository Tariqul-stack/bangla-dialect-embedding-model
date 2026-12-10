"""
Check that the parallel (quadratic / SSD) SSM implementations match the exact
sequential recurrences they are meant to compute.

Run:  python -m pytest tests -q
"""

import torch
import torch.nn.functional as F

from src.models.ssm import Mamba1Mixer, Mamba2Mixer, Mamba3Mixer, _rotate_pairs

torch.manual_seed(0)
B, L, D = 2, 12, 32


def _mamba2_reference(m: Mamba2Mixer, u):
    z, x, Bm, Cm, dt = m._split(u)
    A = -torch.exp(m.A_log)
    x = x.view(B, L, m.nheads, m.headdim)
    h = torch.zeros(B, m.nheads, m.headdim, m.d_state)
    ys = []
    for t in range(L):
        a = torch.exp(dt[:, t] * A)                                       # (B, H)
        h = a[..., None, None] * h + (dt[:, t, :, None] * x[:, t])[..., None] * Bm[:, t, None, None, :]
        ys.append(torch.einsum("bhpn,bn->bhp", h, Cm[:, t]))
    y = torch.stack(ys, 1) + x * m.D.view(1, 1, -1, 1)
    y = m.norm(y.reshape(B, L, m.d_inner) * F.silu(z))
    return m.out_proj(y)


def _mamba3_reference(m: Mamba3Mixer, u):
    H, P = m.nheads, m.headdim
    z, xBC, dt, lam, theta = torch.split(
        m.in_proj(u), [m.d_inner, m.d_inner + 2 * m.d_state, H, H, m.n_angles], dim=-1)
    xBC = F.silu(m.conv(xBC))
    x, Bm, Cm = torch.split(xBC, [m.d_inner, m.d_state, m.d_state], dim=-1)
    Bm, Cm = m.B_norm(Bm), m.C_norm(Cm)
    dt = F.softplus(dt + m.dt_bias)
    lam = torch.sigmoid(lam + m.lam_bias)
    A = -torch.exp(m.A_log)
    x = x.view(B, L, H, P)
    angle = torch.zeros(B, H, m.n_angles)
    h = torch.zeros(B, H, P, m.d_state)
    prev_in = torch.zeros(B, H, P, m.d_state)
    ys = []
    for t in range(L):
        angle = angle + dt[:, t, :, None] * theta[:, t, None, :]
        Bt = _rotate_pairs(Bm[:, t, None, :].expand(B, H, -1), angle)       # (B, H, N)
        Ct = _rotate_pairs(Cm[:, t, None, :].expand(B, H, -1), angle)
        a = torch.exp(dt[:, t] * A)                                       # (B, H)
        cur_in = x[:, t, :, :, None] * Bt[:, :, None, :]                   # (B, H, P, N)
        gamma = (lam[:, t] * dt[:, t])[..., None, None]
        beta = ((1 - lam[:, t]) * dt[:, t] * a)[..., None, None]
        h = a[..., None, None] * h + gamma * cur_in + beta * prev_in
        prev_in = cur_in
        ys.append(torch.einsum("bhpn,bhn->bhp", h, Ct))
    y = torch.stack(ys, 1) + x * m.D.view(1, 1, -1, 1)
    y = m.norm(y.reshape(B, L, m.d_inner) * F.silu(z))
    return m.out_proj(y)


def test_mamba2_matches_recurrence():
    m = Mamba2Mixer(D, d_state=8, headdim=16).double()
    u = torch.randn(B, L, D, dtype=torch.float64)
    torch.testing.assert_close(m(u), _mamba2_reference(m, u))


def test_mamba3_matches_recurrence():
    m = Mamba3Mixer(D, d_state=8, headdim=16).double()
    with torch.no_grad():                          # make rotation non-trivial
        m.in_proj.weight.mul_(5)
    u = torch.randn(B, L, D, dtype=torch.float64)
    torch.testing.assert_close(m(u), _mamba3_reference(m, u))


def test_architectures_are_different():
    u = torch.randn(B, L, D)
    outs = []
    for cls in (Mamba1Mixer, Mamba2Mixer, Mamba3Mixer):
        torch.manual_seed(1)
        outs.append(cls(D, d_state=8, headdim=16)(u))
    assert not torch.allclose(outs[0], outs[1])
    assert not torch.allclose(outs[1], outs[2])


def test_causal():
    """Output at position t must not depend on inputs after t."""
    for cls in (Mamba1Mixer, Mamba2Mixer, Mamba3Mixer):
        m = cls(D, d_state=8, headdim=16)
        u = torch.randn(1, L, D)
        u2 = u.clone()
        u2[:, 6:] = torch.randn(1, L - 6, D)
        torch.testing.assert_close(m(u)[:, :6], m(u2)[:, :6])


def test_long_sequence_is_finite():
    for cls in (Mamba1Mixer, Mamba2Mixer, Mamba3Mixer):
        m = cls(D, d_state=8, headdim=16)
        y = m(torch.randn(2, 256, D))
        assert torch.isfinite(y).all()
