""" Is an attractor of the mean field chaotic? The largest Lyapunov exponent, from twin
trajectories, and the return map of the rate's peaks.

The exponent is Benettin's: each system runs beside a copy of itself a distance d0 away in the
full state (p, S, z), the separation renormalised to d0 every `renorm` steps, and the exponent
is the mean log growth per unit time. Both copies step through the model's own update, so there
is no tangent map to keep in step with the equations (the tangent-space code this replaces went
stale when the synaptic filter came in, and was deleted 2026-12-02). One exponent only: enough
to tell chaos (> 0) from a cycle or a torus (~0) or a fixed point (< 0, its leading mu); the
second, which would tell a torus from a cycle, needs the tangent map back.

Measured 2026-12-22 on E-I f5.w_EI.w_EE around its Hopf-Hopf point (w_EI, w_EE ~ 1311.6, 1264.7;
T 20 s after 10 s, renorm 10 ms): +4.5 to +6.4 /s on the strip where both pairs are unstable,
the same within the spread of its halves at dt = 0.1 and 0.05; ~0 on the cycles beside it;
-11.9 /s at a stable fixed point whose leading mu is -12.06 /s. """

from __future__ import annotations

import copy

import torch

import rdme.analysis as an
import rdme.equations as eq
from rdme.mean_field import RDMNetwork


def _twin(mf: RDMNetwork) -> RDMNetwork:
    """ A batch of 2B systems: mf's B (one system counts as B = 1), then copies of them, in the
    same state. The mirror of RDMNetwork.select: the per-system tensors concatenated, not
    rebuilt, so the copies share mf's age grid. """
    obj = copy.copy(mf)
    obj.grid_shape, obj.grid_axes = (), {}
    obj.N = list(mf.N)
    for key in RDMNetwork._PER_SYSTEM:
        x = getattr(mf, key)
        x = x if mf.B is not None else x.unsqueeze(0)
        setattr(obj, key, torch.cat([x, x]).clone())
    return obj


def largest_lyapunov(mf: RDMNetwork, T: int, renorm: int, d0: float = 1e-8,
                     record: bool = False) -> dict:
    """ The largest Lyapunov exponent of each system of mf (one, or a flat batch) from its
    current state -- equilibrate first: a transient counts towards the average. T steps,
    renormalised every `renorm` (T a multiple of it). The copy starts with z nudged by 1e-6
    relative, then d0 off in the norm of flatten_state; mf itself is not moved.

    Returns "lam" (*b,) 1/ms, as leading_root's mu; "halves" (2, *b) the same over the first
    and second half, whose spread says how converged it is; "log_growth" (T/renorm, *b) each
    interval's ln(d/d0); with `record`, "m" (*b, T, M) the reference copy's overlaps. """
    if T % renorm:
        raise ValueError(f"T = {T} is not a multiple of renorm = {renorm}")
    tw = _twin(mf)
    n = 1 if mf.B is None else mf.B
    A, B = slice(0, n), slice(n, 2 * n)
    z = tw.z.clone()                    # the state is made of inference tensors: no in-place
    z[B] = z[B] * (1 + 1e-6)
    tw.z = z

    def dist() -> torch.Tensor:
        x = tw.flatten_state(tw.p, tw.S, tw.z)
        return (x[B] - x[A]).norm(dim=-1)

    def rescale(f: torch.Tensor) -> None:
        for k in ("p", "S", "z"):
            x = getattr(tw, k).clone()
            x[B] = x[A] + (x[B] - x[A]) * f.reshape((-1,) + (1,) * (x.dim() - 1))
            setattr(tw, k, x)
        tw.m = tw.p[..., 0].clone()

    rescale(d0 / dist())
    logs, ms = [], []
    for _ in range(T // renorm):
        m = tw.trajectory(T=renorm, pb=False)["m"]
        if record:
            ms.append(m[A])
        d = dist()
        logs.append(torch.log(d / d0).cpu())
        rescale(d0 / d)
    L = torch.stack(logs)                                    # (K, n)
    K, h, dt = L.shape[0], L.shape[0] // 2, mf.dt
    one = (lambda x: x[..., 0]) if mf.B is None else (lambda x: x)
    out = {"lam": one(L.sum(0) / (K * renorm * dt)),
           "halves": one(torch.stack([L[:h].sum(0) / (h * renorm * dt),
                                      L[h:].sum(0) / ((K - h) * renorm * dt)])),
           "log_growth": one(L)}
    if record:
        out["m"] = torch.cat(ms, -2)[0] if mf.B is None else torch.cat(ms, -2)
    return out


def peak_return_map(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """ The heights of the strict local maxima of x (T,) above its mean, as pairs (h_n, h_n+1):
    one point on a cycle with one peak a period, k points on k peaks, a closed curve on a
    torus, a spread or folded set under chaos. """
    a, b, c = x[:-2], x[1:-1], x[2:]
    h = b[(b > a) & (b >= c) & (b > x.mean())]
    return h[:-1], h[1:]


def peaks(x: torch.Tensor) -> list[torch.Tensor]:
    """ The peak heights of each row of x (B, T), one per cycle (analysis.cycle_peaks), in
    order. """
    return [an.cycle_peaks(r)["peak"].float() for r in x.double().cpu()]


RENORM = 10.0   # ms between renormalisations of the twin's separation (summary)


def summary(mf: RDMNetwork, t_lyap: float, dt: float) -> dict:
    """ What the classes need, run on from mf's state: the largest Lyapunov exponent over
    t_lyap ms, "lam" (B,) and its halves "lam_halves" (B, 2), in 1/ms; and the r_E peak
    heights over the same stretch, "peaks" (a list of (n,)). """
    o = largest_lyapunov(mf, T=eq.n_steps(t_lyap, dt, name="t_lyap"),
                         renorm=eq.n_steps(RENORM, dt, name="renorm"), record=True)
    return dict(lam=o["lam"], lam_halves=o["halves"].T,
                peaks=peaks(o["m"][..., 0] / dt * 1e3))
