""" Stability of the mean field: its fixed points, their linear stability, their bifurcations
along a 1-D cut of parameter space, and the attractor a run reaches.

Each section answers one question:

  Fixed points            where are they?  Newton (any M) and scalar bracketing (M = 1), generic
                          over a residual G(m) = m - F(m); F itself is equations.fp_overlap_map.
  Linear stability        is a fixed point stable, and how does it lose stability?
                          The characteristic equation of the one-step map: count_unstable for
                          the number of unstable eigenvalues, leading_root for the leading one
                          (mu and frequency), char_roots for any root by Newton, whatever the
                          degeneracy; jacobian_eigvals (dense) as the oracle they are tested
                          against.
  Bifurcations on a cut   where along a 1-D cut do the fixed points change, and how? scan_cut
                          for the fixed points and their stability on a grid, find_bifurcations
                          for the saddle-nodes (bisected on the count) and the crossings of the
                          unit circle -- Hopf, period-doubling, branch point -- (by Newton on
                          the characteristic equation).
  Attractors              what does a run actually reach? classify_attractor,
                          on trajectories from batched runs; resolve_settling
                          for the runs too slow near a bifurcation to have got there;
                          attractor_class for the classes of the paper. Not a bifurcation
                          question: a cycle growing into bursts, or one coexisting with a
                          stable fixed point, is invisible to the fixed points.

Devices (RTX 4070 SUPER): batched work belongs on the GPU.
  - Newton over a batch (2026-11-19): 81 systems x 36 starts took 78 s on the CPU; 27 x 36 took
    0.4 s on the GPU. A chunk iterates until its slowest row converges, so the rows run in
    chunks of NEWTON_CHUNK, which halve on out-of-memory (run_chunked).
  - The characteristic equation (2026-12-11, dt = 0.1): count_unstable 20 / 35 ms per system
    (E1 / E-I) on the GPU against 270 / 650 ms on the CPU; leading_root 0.4 / 0.5 s against
    2.2 / 11 s. Warm-started from a neighbour's root (2026-12-22, E-I): 0.13 s against 1.7 s
    cold on the GPU (dt = 0.1), 0.8 s against 7.7 s on the CPU (dt = 0.2); scan_cut with
    `leading` ~0.7 s per cell on the GPU, fixed points and counts included.
Every function runs on the device of the tensors (or the model) it is given; the scan helpers
take the device as an argument. """

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from itertools import pairwise

import torch

import rdme.analysis as an
import rdme.equations as eq
import rdme.hazards as hzd

# Memory
# ~~~~~~
#
# Batched Newton is chunked for SPEED first: a chunk iterates until its slowest row converges, so
# one big chunk makes every row pay for the worst one. Fig. 5 cut, 81 systems x 144 starts =
# 11664 rows, Q = 2231, RTX 4070 SUPER (2026-11-19): all at once 17.8 s and 7.8 GiB; chunks of
# 512 / 256 / 128 / 64 / 32 rows 3.9 / 2.6 / 3.5 / 6.0 / 11.3 s, at 0.8 / 0.6 / 0.5 GiB. Below
# ~128 the per-call overhead wins. Out-of-memory is then the rare case, and halving handles it.

NEWTON_CHUNK = 256

def run_chunked(fn: Callable[[slice], torch.Tensor], n: int,
                chunk: int | None = None) -> tuple[torch.Tensor, int]:
    """ fn over the rows [0, n) in chunks, concatenated along the first axis, and the chunk size
    that worked. Starts at `chunk` (default: all n at once) and halves it on
    torch.OutOfMemoryError, emptying the CUDA cache before retrying the failed slice; a chunk
    of one row that still does not fit re-raises. """
    chunk = n if chunk is None else max(1, min(chunk, n))
    out, i = [], 0
    while i < n:
        sl = slice(i, min(i + chunk, n))
        try:
            out.append(fn(sl))
        except torch.OutOfMemoryError:
            if chunk == 1:
                raise
            torch.cuda.empty_cache()
            chunk = max(1, chunk // 2)
            continue
        i = sl.stop
    return torch.cat(out), chunk


# Fixed points
# ~~~~~~~~~~~~
#
# Model-agnostic: everything here takes a residual G(m) = m - F(m), (M,) -> (M,), and never asks
# what produced it. The overlaps live in [0, 1], and the solvers clamp to it.

def fp_guess_lattice(M: int,
                     n_per_axis: int = 5,
                     lo: float = 0.0,
                     hi: float = 1.0,
                     device: str | torch.device = 'cpu',
                     dtype: torch.dtype = torch.float64,
                     ) -> torch.Tensor:    # (n_per_axis**M, M) starting points
    """ A regular lattice of Newton starting points covering the overlap box [lo, hi]^M.

    The endpoints are shrunk inwards by half a cell: m = 0 and m = 1 are the edges of the
    physical range, where the hazard is most nearly degenerate, and a Newton step from
    exactly there tends to be thrown straight back out by the clamp. n_per_axis**M grows
    fast, but M is one or two for every model here. """
    step = (hi - lo) / (2 * n_per_axis)
    axis = torch.linspace(lo + step, hi - step, n_per_axis, device=device, dtype=dtype)
    return torch.stack(torch.meshgrid(*([axis] * M), indexing='ij'), dim=-1).reshape(-1, M)


def overlap_ceiling(mf) -> float:
    """ The largest overlap any population of `mf` can sustain: dt/t_abs, the dead-time
    ceiling in overlaps, or 1 with no dead time. The box Newton starts should cover. """
    t = float(mf.t_abs.min())
    return 1.0 if t == 0.0 else min(1.0, mf.dt / t)


def default_guesses(mf, n_per_axis: int | None = None) -> torch.Tensor:
    """ The Newton starts RDMNetwork.fixed_points uses for one system with M > 1: a lattice
    over the physical box [0, overlap_ceiling]^M (12 per axis for M = 2), plus the
    reduced_guesses where they apply. """
    n = n_per_axis if n_per_axis is not None else (12 if mf.M == 2 else 5)
    lat = fp_guess_lattice(mf.M, n, 0.0, overlap_ceiling(mf), device=mf.device, dtype=mf.dtype)
    return torch.cat([lat, reduced_guesses(mf)])


def reduced_guesses(mf, n_grid: int = 4001) -> torch.Tensor:
    """ For one M = 2 system with w(I→I) = 0: a Newton start inside every sign change of
    G_E(m_E, F_I(m_E)) on a fine m_E grid, (R, 2).

    With no I→I coupling I's input reads E's rate alone, so r_I = F_I(r_E) and the fixed-point
    problem is one-dimensional: these starts reach every fixed point up to the grid's
    resolution, as bracketing does for M = 1. A Newton lattice alone missed the saddle and the
    unstable focus of the w(I→I) = 0 E-I family (2026-11-19). Empty when it does not apply. """
    if mf.M != 2 or float(mf.w[..., 1, 1].abs().max()) != 0.0:
        return torch.empty(0, mf.M, device=mf.device, dtype=mf.dtype)
    mE = torch.linspace(0.0, overlap_ceiling(mf), n_grid, device=mf.device, dtype=mf.dtype)
    z  = torch.stack([mE, torch.zeros_like(mE)], -1)
    mI = (z - mf.fp_residual(z))[:, 1]             # F_I, which reads m_E only
    g  = mf.fp_residual(torch.stack([mE, mI], -1))[:, 0]
    i  = ((g[:-1] * g[1:]) <= 0).nonzero().flatten()
    return torch.stack([0.5 * (mE[i] + mE[i + 1]), 0.5 * (mI[i] + mI[i + 1])], -1)


def newton_step(residual: Callable[..., torch.Tensor],
                m: torch.Tensor,             # (M,) current iterate
                params: tuple = (),          # extra positional args for the residual
                lo: float = 0.0,
                hi: float = 1.0,
                damping: float = 1.0,
                ls_max: int = 0,
                ls_beta: float = 0.5,
                ridge: float = 1e-12,
                ) -> torch.Tensor:        # (M,) next iterate
    """ One damped Newton step on a single point, with optional backtracking.

    The step is clamped back into the box [lo, hi] -- the overlaps are firing rates and
    F maps [0,1]^M into (0,1]^M, so an iterate outside the box carries no information
    and only risks overflowing the hazard.

    Backtracking (ls_max > 0) halves the step while the residual norm fails to improve on
    the undamped one. It is written with torch.where over a *fixed* number of trials rather
    than a while loop, so the whole step stays vmap-safe at the cost of ls_max extra
    residual evaluations; the cost is why it is off by default.

    `ridge` is added to the Jacobian diagonal so that a singular Jacobian yields a large
    but finite step instead of raising -- an exception inside vmap would take down the
    whole sweep, while a large step is caught by the non-finite guard in `newton_iterate`
    and by the clamp. """
    res = (lambda x: residual(x, *params)) if params else residual
    f = res(m)
    jac = torch.func.jacfwd(res)(m)
    eye = torch.eye(m.shape[-1], device=m.device, dtype=m.dtype)
    delta = torch.linalg.solve(jac + ridge * eye, f)

    f_norm = torch.linalg.vector_norm(f)
    best = torch.clamp(m - damping * delta, lo, hi)
    best_norm = torch.linalg.vector_norm(res(best))

    alpha = damping
    for _ in range(ls_max):
        alpha = alpha * ls_beta
        trial = torch.clamp(m - alpha * delta, lo, hi)
        trial_norm = torch.linalg.vector_norm(res(trial))
        # only backtrack while the best step so far is still worse than where we started
        take = (best_norm >= f_norm) & (trial_norm < best_norm)
        best = torch.where(take, trial, best)
        best_norm = torch.where(take, trial_norm, best_norm)

    return best


def newton_iterate(residual: Callable[..., torch.Tensor],
                   m0: torch.Tensor,       # (K, M) batch of initial guesses
                   params: tuple = (),     # extra residual args, each with a leading K axis
                   max_iter: int = 200,
                   tol: float = 1e-10,
                   lo: float = 0.0,
                   hi: float = 1.0,
                   damping: float = 1.0,
                   ls_max: int = 0,
                   ls_beta: float = 0.5,
                   ) -> torch.Tensor:      # (K, M) iterates, converged or not
    """ Run Newton from K starting points at once, without filtering.

    The K trajectories are vmapped, while the stopping test sits outside the vmap: the
    iteration halts once *every* trajectory has stopped moving, which costs a few wasted
    steps on the fast ones and keeps the whole loop free of data-dependent control flow.
    Trajectories that leave the finite range are frozen at their last good iterate and
    filtered out downstream by their residual.

    Every entry of `params` is mapped over its leading axis together with m0's, so K is
    really "number of Newton trajectories" -- a sweep of B parameter sets from K0 starting
    points each flattens into K = B*K0 rows, solved simultaneously. """
    assert m0.dim() == 2, "m0 must be (K, M); use m0.unsqueeze(-1) for scalar problems"
    m = torch.clamp(m0.clone(), lo, hi)

    step = torch.vmap(lambda mi, *pi: newton_step(residual, mi, pi, lo, hi, damping, ls_max, ls_beta))

    for _ in range(max_iter):
        m_next = step(m, *params)
        stuck = ~torch.isfinite(m_next).all(dim=-1, keepdim=True)
        m_next = torch.where(stuck, m, m_next)
        if torch.linalg.vector_norm(m_next - m, dim=-1).max() < tol:
            m = m_next
            break
        m = m_next

    return m


def newton_roots(residual: Callable[..., torch.Tensor],
                 m0: torch.Tensor,       # (K, M) batch of initial guesses
                 params: tuple = (),     # extra residual args, each with a leading K axis
                 max_iter: int = 200,
                 tol: float = 1e-10,
                 res_tol: float | None = None,
                 merge_tol: float = 1e-6,
                 lo: float = 0.0,
                 hi: float = 1.0,
                 damping: float = 1.0,
                 ls_max: int = 0,
                 ls_beta: float = 0.5,
                 ) -> torch.Tensor:      # (R, M) deduplicated roots
    """ Newton from K starting points, keeping only the converged, distinct roots.

    A trajectory counts as a root when |G(m)| < res_tol (defaulting to a loose multiple of
    `tol`: the step size and the residual are different scales, and demanding the residual
    itself reach `tol` discards perfectly good roots on flat branches). Returns an empty
    (0, M) tensor when nothing converged -- bistable sweeps hit that legitimately at some
    parameter values, so it is a return value and not an exception. """
    res_tol = res_tol if res_tol is not None else 1e3 * tol

    m = newton_iterate(residual, m0, params, max_iter, tol, lo, hi, damping, ls_max, ls_beta)
    res = residual_norms(residual, m, params)
    keep = torch.isfinite(res) & (res < res_tol)
    return deduplicate(m[keep], merge_tol)


def residual_norms(residual: Callable[..., torch.Tensor],
                   m: torch.Tensor,        # (K, M) points
                   params: tuple = (),     # extra residual args, each with a leading K axis
                   ) -> torch.Tensor:      # (K,) |G(m)|
    """ Residual norm at each of K points, evaluated in one vmapped pass.

    This is the convergence test a sweep needs: `newton_roots` filters and deduplicates for
    you, but a sweep that keeps its roots laid out per parameter set has to do its own
    filtering, and this is the quantity to filter on. """
    return torch.vmap(lambda mi, *pi: torch.linalg.vector_norm(residual(mi, *pi)))(m, *params)


def bracket_roots(residual: Callable[[torch.Tensor], torch.Tensor],  # single, unparametrized
                  lo: float = 0.0,
                  hi: float = 1.0,
                  n_grid: int = 201,
                  max_iter: int = 60,
                  merge_tol: float = 1e-6,
                  device: str | torch.device = 'cpu',
                  dtype: torch.dtype = torch.float64,
                  ) -> torch.Tensor:     # (R, 1) roots, sorted
    """ All sign changes of a scalar residual on [lo, hi], refined by bisection.

    For M=1 this is the method of choice: the grid scan is exhaustive up to its own
    resolution, so it finds every root of odd multiplicity -- including the unstable middle
    branch of a bistable region, which Newton only reaches from a narrow basin -- and it
    cannot diverge. The brackets are bisected simultaneously, so the cost is one residual
    evaluation on (n_grid,) plus max_iter on (R,).

    `residual` follows the same (M,) -> (M,) convention as the Newton path, with M=1;
    it is evaluated on a whole grid at once via vmap. """
    grid = torch.linspace(lo, hi, n_grid, device=device, dtype=dtype).unsqueeze(-1)  # (n_grid, 1)
    vals = torch.vmap(residual)(grid).squeeze(-1)                        # (n_grid,)
    grid = grid.squeeze(-1)

    # exact hits on the grid are roots already, and would otherwise be missed by the
    # strict sign-change test below
    exact = grid[vals == 0]

    a, b = grid[:-1], grid[1:]
    fa, fb = vals[:-1], vals[1:]
    brack = (fa * fb) < 0
    a, b, fa = a[brack], b[brack], fa[brack]

    # No bracket to bisect is a real case, not an empty edge case: a residual that lands
    # exactly on a grid point makes both of its neighbouring products zero rather than
    # negative, so a lone exact root leaves nothing to refine. It happens whenever the
    # hazard stops depending on the field -- beta = 0 gives Phi = 1/2 everywhere, hence
    # G(m) = m - 1/2, whose root is on the grid for any odd n_grid. Bisecting an empty
    # bracket sends vmap a zero-size batch, which raises rather than returning nothing.
    if a.numel() == 0:
        return deduplicate(exact.unsqueeze(-1), merge_tol) if exact.numel() else \
               torch.empty(0, 1, device=device, dtype=grid.dtype)

    for _ in range(max_iter):
        mid = 0.5 * (a + b)
        fm = torch.vmap(residual)(mid.unsqueeze(-1)).squeeze(-1)
        same = (fm * fa) > 0            # root lies in the right half
        a = torch.where(same, mid, a)
        fa = torch.where(same, fm, fa)
        b = torch.where(same, b, mid)

    roots = torch.cat([exact, 0.5 * (a + b)]).unsqueeze(-1)
    return deduplicate(roots, merge_tol)


def deduplicate(roots: torch.Tensor,       # (R, M)
                merge_tol: float = 1e-6,
                ) -> torch.Tensor:         # (R', M) representatives, sorted
    """ Collapse roots that are within merge_tol of each other into one.

    Greedy single-pass clustering over points sorted by their first coordinate: each root
    joins the first kept representative it is close to, so a chain of points spaced just
    under merge_tol collapses to its head rather than fragmenting. R is the number of
    starting points, which is small (tens), so the quadratic scan never matters. """
    if roots.numel() == 0:
        return roots
    order = torch.argsort(roots[:, 0])
    kept: list[torch.Tensor] = []
    for r in roots[order]:
        if all(torch.linalg.vector_norm(r - k) > merge_tol for k in kept):
            kept.append(r)
    return torch.stack(kept)


# Linear stability
# ~~~~~~~~~~~~~~~~
#
# Everything here is about the linearization of the one-step map on the FULL state (age
# distributions and synaptic terms, RDMNetwork.state_map), not of the overlap map F, whose
# Jacobian says nothing about age-resolved perturbations. A growth rate mu = ln|lambda|/dt < 0 is
# stable.
#
# The spectrum, measured on the E-I Fig. 5 cut (2026-11-19): a few isolated leading modes, then a
# band of ~Q near-degenerate eigenvalues (the roots of the discrete renewal polynomial); deep on
# the stable side the leading modes themselves become degenerate in modulus (two pairs within
# ~1e-4 /ms). Iterative eigensolvers struggle there: ARPACK failed at any k, ncv or tol, and
# took 12k-603k matvecs per solve near the E1 f3det.J Hopf (removed 2026-12-11, with the power
# iteration that stood in for it). The characteristic equation finds roots one by one and counts
# them exactly, so degeneracy costs it nothing.

def jacobian_eigvals(state_map: Callable[[torch.Tensor], torch.Tensor],
                     x: torch.Tensor,     # (D,) state vector at the fixed point
                     ) -> torch.Tensor:   # (D,) complex eigenvalues
    """ Every eigenvalue of the linearization of a discrete-time map at a point: the dense
    oracle. O(D^3) -- 113 s at dt = 0.2 and 613 s at dt = 0.1 for the E-I state -- so for tests
    and spot checks, not for scans. The age distributions are normalized, so the map is confined
    to an affine subspace and the spectrum carries eigenvalues of the directions that leave it;
    they are harmless but should not be mistaken for physical modes. """
    jac = torch.func.jacfwd(state_map)(x)
    return torch.linalg.eigvals(jac)


# The characteristic equation
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~
#
# The eigenvalues z = exp(s), s = (mu + i omega) dt, of the same linearization of state_map, as
# the roots of det D(w), w = 1/z, an M x M determinant built from the fixed point in O(Q M) per
# evaluation: docs/characteristic_equation.md derives it from equations.advance line by line.
# Every non-zero Jacobian eigenvalue is a root and every root an eigenvalue, and roots are found
# one by one by Newton, so degenerate leading modes cost nothing more than isolated ones.

def char_data(mf, m: torch.Tensor) -> dict:
    """ What the characteristic equation reads off the fixed points with overlaps m (*b, M) of
    the model mf, each (*b, M, Q) unless noted: Phi*, dPhi/dh and psi = -d ln(1 - Phi)/dh at h*
    (all 0 on the window), p*, the integration age e_n = max(n - n_abs, 0); alpha_m, alpha_s
    (*b, M); W (*b, M, M); dt. """
    m = torch.as_tensor(m, device=mf.device, dtype=mf.dtype)
    p, S, _ = mf.fp_state(m)
    h = eq.field(S, mf.R, mf.theta)
    hz, one = hzd.HAZARDS[mf.hazard], torch.ones_like(h)
    Phi, dPhi = torch.func.jvp(lambda x: eq.per_population(hz.phi, x, mf.beta, mf.nu0, mf.dt),
                               (h,), (one,))
    _, dlog1m = torch.func.jvp(lambda x: eq.per_population(hz.log1m_phi, x, mf.beta, mf.nu0,
                                                           mf.dt), (h,), (one,))
    blocked = mf.blocked.expand_as(Phi)
    lead = Phi.shape[:-1]
    return dict(Phi=Phi.masked_fill(blocked, 0.0), dPhi=dPhi.masked_fill(blocked, 0.0),
                psi=(-dlog1m).masked_fill(blocked, 0.0), p=p,
                e=eq.integration_age(blocked).to(Phi.dtype),
                alpha=mf.alpha_m.expand(lead), alpha_s=mf.alpha_s.expand(lead),
                W=mf.w.expand(lead + (mf.M,)), dt=mf.dt)


def char_matrix(c: dict, s: torch.Tensor) -> torch.Tensor:
    """ D(w) (*b, K, M, M) at w = e^{-s}, s (*b, K) complex, for the systems of char_data c
    (*b, ...): D_ab = (1 - a^a) delta_ab - b^a W_ab g_s^b, docs/characteristic_equation.md §3
    in closed form. The delta-p recursion is a cumulative sum because p*(n) = m* S_0(n) on the
    interior bins: B_n = -w^n p*(n) sum_{k<n} w^{-k} psi_k sigma_k. O(Q M) per (system, s). """
    s = s.to(torch.promote_types(c["Phi"].dtype, torch.complex64))         # the data's precision
    Phi, dPhi, psi, p, e = (c[k].unsqueeze(-3).to(s.dtype) for k in ("Phi", "dPhi", "psi", "p", "e"))
    al = c["alpha"].unsqueeze(-2).unsqueeze(-1).to(s.dtype)                # (*b, 1, M, 1)
    al_s = c["alpha_s"].unsqueeze(-2).to(s.dtype)                          # (*b, 1, M)
    sn = s[..., None, None]                                                # (*b, K, 1, 1)
    w = torch.exp(-sn)
    n = torch.arange(Phi.shape[-1], device=s.device, dtype=torch.float64)
    # sigma_n = alpha w sum_{j<e_n} ((1-alpha) w)^j, as a ratio of expm1s: exact at e_n = 0
    L = torch.log(1 - al) - sn
    sig = al * w * torch.expm1(e * L) / torch.expm1(L)                     # (*b, K, M, Q)
    PhiL = Phi[..., -1:]
    dP = (Phi - PhiL)[..., :-1]                                            # interior bins
    a = (dP * torch.exp(-(n[:-1] + 1) * sn) * p[..., :-1]).sum(-1) / p[..., 0]
    term = torch.exp(n * sn) * psi * sig
    C = torch.cumsum(term, -1) - term                                      # sum over k < n
    b = (-(dP * torch.exp(-n[:-1] * sn) * p[..., :-1] * C[..., :-1]).sum(-1)
         + (p * dPhi * sig).sum(-1))                                       # (*b, K, M)
    w = w[..., 0]                                                          # (*b, K, 1)
    g_s = al_s * w / (c["dt"] * (1 - (1 - al_s) * w))                      # (*b, K, M)
    W = c["W"].unsqueeze(-3).to(s.dtype)                                   # (*b, 1, M, M)
    return torch.diag_embed(1 - a) - b.unsqueeze(-1) * W * g_s.unsqueeze(-2)


def char_det(c: dict, s: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """ f(s) = det D(e^{-s}) and df/ds, each (*b, K), at s = (mu + i omega) dt (*b, K).
    df/ds = sum_j det(D with column j replaced by dD/ds's): no solve, so finite at a root. """
    D, dD = torch.func.jvp(lambda s: char_matrix(c, s), (s,), (torch.ones_like(s),))
    M = D.shape[-1]
    cols = [torch.linalg.det(torch.where(torch.arange(M, device=D.device) == j, dD, D))
            for j in range(M)]
    return torch.linalg.det(D), sum(cols)


def char_roots(c: dict, s: torch.Tensor, tol: float = 1e-12, maxiter: int = 50,
               max_step: float = 0.05) -> tuple[torch.Tensor, torch.Tensor]:
    """ Newton on f(s) = det D(e^{-s}) from every start s (*b, K), each step capped at
    max_step in |s|: the roots (*b, K) and a converged mask (a finite step below tol in s,
    i.e. tol/dt in mu and omega). """
    s = s.clone()
    ok = torch.zeros(s.shape, dtype=torch.bool, device=s.device)
    bad = torch.zeros_like(ok)
    for _ in range(maxiter):
        f, df = char_det(c, s)
        step = f / df
        bad = bad | ~torch.isfinite(step)
        step = torch.where(ok | bad, 0.0, step)
        size = step.abs()
        step = torch.where(size > max_step, step * (max_step / size), step)
        s = s - step
        ok = (ok | (size < tol)) & ~bad
        if bool((ok | bad).all()):
            break
    return s, ok


# Below the isolated roots lies a band of roots that belong to the age grid, not to the model:
# where the age sums of char_matrix converge slowly (roughly mu below -(1/tau_m + the tail
# hazard)), cutting them at Q dt moves roots by O(1), and they are dense (thousands within
# 0.03 /ms of the band's top, E-I at tau_m = 40). Measured 2026-12-22 on E-I and E1 at dt = 0.1:
# the top of the band sits 0.04 to 0.11 /ms below zero, never near a Hopf; the isolated roots
# above it do not move with Q (a Hopf to 1e-8 from Q to 3Q). E1 at J = 0 (f3, f3det) has no
# isolated root above it at all. A root is told apart by moving the cut: on the grid cut at
# SHIFT_FRAC Q (tail mass lumped into the new last bin, as the model lumps it) Newton from a
# root of the model stays within ~1e-6 of it, 2 % for a pair just above the band; a band root
# moves 7-13 %. MAX_SHIFT sits between.
SHIFT_FRAC = 0.75
MAX_SHIFT = 0.04


def _cut_grid(c: dict, frac: float) -> dict:
    """ char_data c on its age grid cut to ceil(frac Q) bins, the mass beyond lumped into the
    last bin. """
    q = math.ceil(frac * c["Phi"].shape[-1])
    d = dict(c) | {k: c[k][..., :q] for k in ("Phi", "dPhi", "psi", "e")}
    d["p"] = torch.cat([c["p"][..., :q - 1], c["p"][..., q - 1:].sum(-1, keepdim=True)], -1)
    return d


def _grid_shift(c: dict, s: torch.Tensor, tol: float) -> float:
    """ How far the root s moves, relative to |s|, when the age grid is cut (_cut_grid); inf
    if Newton loses it. """
    s2, ok = char_roots(_cut_grid(c, SHIFT_FRAC), s.reshape(1), tol=tol)
    return float((s2[0] - s).abs() / s.abs().clamp_min(1e-300)) if bool(ok[0]) else math.inf


def leading_root(c: dict, start: complex | None = None, n_starts: int = 32, chunk: int = 1024,
                 tol: float = 1e-12, max_lower: int = 4) -> dict:
    """ The leading eigenvalue of ONE system (char_data unbatched): mu (1/ms), omega (rad/ms,
    >= 0; the spectrum is closed under conjugation), s = (mu + i omega) dt, and "shift", how far
    it moves when the age grid is cut (_grid_shift). When the root at the top of the spectrum
    moves more than MAX_SHIFT it belongs to the grid's band, not to the model: there is no
    isolated mode, and mu, omega and s are NaN (shift is kept).

    `start`, an s near the answer (a neighbouring system's root, on a sweep), is tried first:
    Newton from it, kept if it passes the checks below; else the search.

    Newton alone does not find it: det D has degree ~M Q in w and oscillates, and the basin of
    a given root is narrow (E1 f3det, J = 155: 256 starts on the unit circle all missed the
    leading pair at omega dt = 0.0069). So: raise a line Re s = mu_p dt until count_unstable
    finds no root above it (from mu_p = 1e-3 /ms, doubling). Every root is then below the line
    and the leading one is the closest, and |f/f'| estimates that distance, so Newton starts
    from the n_starts points of a fine grid on the line where it is smallest. The result is
    checked by the count: exactly one real root or one pair just below it. When the line is far
    above the leading root and others crowd behind it, Newton can land on one of those (or on
    none): the line is then bisected down towards the leading root (count_unstable, keeping
    none above it) and Newton restarted, up to max_lower times; then NaN if the last root found
    is a band root, else ValueError. """
    dt, (M, Q) = c["dt"], c["Phi"].shape[-2:]
    dev = c["Phi"].device
    nan = dict(mu=math.nan, omega=math.nan, s=complex(math.nan, math.nan))

    def checked(s: torch.Tensor) -> dict | None:
        """ The answer if s is the leading root by the count, else None. """
        s = torch.complex(s.real, s.imag.abs())
        mu, omega = float(s.real) / dt, float(s.imag) / dt
        want = 1 if omega * dt < 1e-9 or abs(omega * dt - math.pi) < 1e-9 else 2
        if count_unstable(c, mu - 1e-6 * max(1.0, abs(mu)), check=True) != want:
            return None
        shift = _grid_shift(c, s, tol)
        return (dict(mu=mu, omega=omega, s=complex(s)) if shift <= MAX_SHIFT else nan) \
            | dict(shift=shift)

    if start is not None and not math.isnan(complex(start).real):
        s, ok = char_roots(c, torch.tensor([complex(start)], dtype=torch.complex128,
                                           device=dev), tol=tol)
        if bool(ok[0]) and (out := checked(s[0])) is not None:
            return out
    mu_p = 1e-3                     # not 0: at a bifurcation a root sits on the unit circle
    while count_unstable(c, mu_p) > 0:
        mu_p *= 2
    th = torch.linspace(0.0, math.pi, 4 * M * Q, dtype=torch.float64)
    last = None
    for _ in range(max_lower + 1):
        s = torch.complex(torch.full_like(th, mu_p * dt), th).to(dev)
        dist = torch.cat([(f[0] / f[1]).abs() for f in (char_det(c, s[i:i + chunk])
                                                        for i in range(0, len(s), chunk))])
        s, ok = char_roots(c, s[dist.argsort()[:n_starts]], tol=tol)
        s = s[ok]
        if len(s):
            lead = s[s.real.argmax()]
            if (out := checked(lead)) is not None:
                return out
            lo = float(lead.real) / dt
            last = lead
        else:
            lo = mu_p - 0.1         # Newton converged nowhere: lower the line all the same
        # missed: the leading root lies between mu and the line, which is far above it (a
        # stable point deep in the left half-plane, the roots crowded behind the leading one).
        # Bisect the line down towards it, keeping no root above, and start again from there
        for _ in range(4):
            mid = 0.5 * (lo + mu_p)
            if count_unstable(c, mid) > 0:
                lo = mid
            else:
                mu_p = mid
    # the line is now just above the top of the spectrum: if Newton still lands on a band root
    # there, the top is the band, whose pairs can share a real part and never pass the count
    # (E-I f5 at w_EI = 900, w_EE = 120 on a grid of Q = 2137: two at mu = -0.0506)
    if last is not None and (shift := _grid_shift(c, last, tol)) > MAX_SHIFT:
        return nan | dict(shift=shift)
    raise ValueError(f"leading_root: no root passed the count below mu = {mu_p:.6g} /ms")


def count_unstable(c: dict, mu: float = 0.0, n_theta: int = 4096, chunk: int = 1024,
                   max_refine: int = 30, check: bool = False) -> int:
    """ The number of eigenvalues of ONE system with growth rate above mu (1/ms), each
    conjugate pair counting twice, by the argument principle: the winding of det D(w) on
    |w| = e^{-mu dt} (docs/characteristic_equation.md §4). Starts from n_theta points and
    bisects every interval whose phase step exceeds pi/4, so a root close to the circle is
    resolved rather than skipped; raises if max_refine rounds do not suffice. Inside the band
    below the isolated roots (see SHIFT_FRAC) the roots are denser than the samples and the
    phase can turn a whole 2 pi between two of them unseen: the count there comes out short,
    even negative (E-I at tau_m = 40, mu = -0.13 /ms: -22 at n_theta = 4096, 5182 at 131072).
    `check` doubles n_theta until two counts agree, up to 64 times the start; then ValueError.
    Twice the cost or more: for a contour that may run through the band. """
    if check:
        k = count_unstable(c, mu, n_theta, chunk, max_refine)
        for _ in range(6):
            n_theta *= 2
            k, prev = count_unstable(c, mu, n_theta, chunk, max_refine), k
            if k == prev:
                return k
        raise ValueError(f"count_unstable: no two counts agree up to n_theta = {n_theta}")
    dev = c["Phi"].device

    def det_at(th):        # w = e^{-s} counterclockwise on |w| = e^{-mu dt}
        s = torch.complex(torch.full_like(th, mu * c["dt"]), -th).to(dev)
        return torch.cat([torch.linalg.det(char_matrix(c, s[i:i + chunk]))
                          for i in range(0, len(s), chunk)]).cpu()

    th = torch.linspace(0.0, 2 * math.pi, n_theta + 1, dtype=torch.float64)
    f = det_at(th)
    for _ in range(max_refine):
        d = torch.angle(f[1:] / f[:-1])
        big = d.abs() > math.pi / 4
        if not bool(big.any()):
            return round(float(d.sum()) / (2 * math.pi))
        mid = 0.5 * (th[:-1] + th[1:])[big]
        th, o = torch.sort(torch.cat([th, mid]))
        f = torch.cat([f, det_at(mid)])[o]
    raise ValueError(f"count_unstable: phase not resolved after {max_refine} refinements "
                     f"(a root within round-off of |z| = e^(mu dt)?)")


# Bifurcations along a cut
# ~~~~~~~~~~~~~~~~~~~~~~~~
#
# A cut is a 1-D family of systems, built by `build(values, device)`: a batched RDMNetwork, one
# system per value, for scan_cut on the GPU; and one system per value on the CPU for the
# saddle-node bisections and the crossings.

def scan_cut(build: Callable[[torch.Tensor, str], object], values: Sequence[float],
             device: str = "cuda" if torch.cuda.is_available() else "cpu",
             n_per_axis: int = 12, leading: bool = False,
             chunk: int | None = NEWTON_CHUNK) -> list[dict]:
    """ Every fixed point and its stability at each value of a cut, as a list of {"value",
    "m" (R, M), "r" (R, M) Hz, "n_unstable" (R,) long}, roots sorted by the first population;
    with `leading`, also "mu" (R,) 1/ms and "omega" (R,) rad/ms of each one's leading
    eigenvalue, NaN where it has none above the grid's band, its "shift" (R,) and "s" (list of
    R complex) (leading_root, each started from the previous value's root of the nearest fixed
    point).

    The fixed points come from a batched Newton (fp_sweep, in chunks of `chunk` rows) from
    a lattice over the physical box, plus the reduced starts of an M = 2, w(I→I) = 0 system;
    the counts from count_unstable, root by root. """
    vals = torch.as_tensor(values, dtype=torch.float64)
    mf = build(vals, device)
    roots, ok = mf.fp_sweep(n_per_axis=n_per_axis, chunk=chunk)        # (B, K, M), (B, K)
    roots, ok = roots.cpu(), ok.cpu()
    per = [deduplicate(roots[b][ok[b]]) for b in range(mf.B)]
    if mf.M == 2 and float(mf.w[..., 1, 1].abs().max()) == 0.0:
        # the reduced starts are per system (their number varies), so on the CPU, one by one
        for b in range(mf.B):
            sys = _single(build, float(vals[b]))
            g = reduced_guesses(sys)
            if len(g):
                per[b] = deduplicate(torch.cat([per[b], sys.fixed_points(guesses=g)]))
    out = []
    for b, p in enumerate(per):
        cs = [char_data(mf.select(b), m) for m in p]
        o = dict(value=float(vals[b]), m=p, r=p / mf.dt * 1e3,
                 n_unstable=torch.tensor([count_unstable(c) for c in cs], dtype=torch.long))
        if leading:
            # warm starts: the previous value's root of the nearest fixed point
            prev = out[-1] if out else None
            starts = [None if prev is None or not len(prev["m"]) else
                      prev["s"][int((prev["m"] - m).norm(dim=-1).argmin())] for m in p]
            lead = [leading_root(c, start=s0) for c, s0 in zip(cs, starts)]
            o |= dict(mu=torch.tensor([x["mu"] for x in lead], dtype=torch.float64),
                      omega=torch.tensor([x["omega"] for x in lead], dtype=torch.float64),
                      shift=torch.tensor([x["shift"] for x in lead], dtype=torch.float64),
                      s=[x["s"] for x in lead])
        out.append(o)
    return out


def _single(build, value: float):
    """ The single system at `value` of a cut, on the CPU. """
    return build(torch.tensor([value], dtype=torch.float64), "cpu").select(0)


def _fixed_points_at(build, value: float, extra: torch.Tensor | None = None) -> torch.Tensor:
    """ Every fixed point of the single system at `value` (CPU Newton from its default starts,
    plus `extra`). """
    sys = _single(build, value)
    g = default_guesses(sys) if extra is None else torch.cat([default_guesses(sys),
                                                              extra.cpu().reshape(-1, sys.M)])
    return sys.fixed_points(guesses=g)


def _char_at(build, value: float, m_near: torch.Tensor) -> tuple[dict, torch.Tensor]:
    """ char_data of the fixed point of the single system at `value` that Newton reaches from
    m_near (CPU), and that fixed point. """
    sys = _single(build, value)
    m = sys.fixed_points(method="newton", guesses=m_near.cpu().reshape(1, -1), tol=1e-15)
    m = m[(m - m_near.cpu()).norm(dim=-1).argmin()]
    return char_data(sys, m), m


def _crossing_kind(omega: float, dt: float) -> str:
    """ The bifurcation a fixed point's critical eigenvalue lambda = exp((mu + i omega) dt)
    marks as it crosses the unit circle with the fixed-point count unchanged. """
    if abs(omega) * dt < 1e-9:
        return "branch-point"         # real +1, no count change: transcritical or pitchfork
    if abs(abs(omega) * dt - math.pi) < 1e-9:
        return "period-doubling"      # real -1
    return "hopf"                     # complex pair


def crossing(build, value: float, omega: float, m_near: torch.Tensor, tol: float = 1e-10,
             maxiter: int = 30, h: float | None = None) -> dict:
    """ Where along a cut the eigenvalue e^{i omega dt} sits exactly on the unit circle: Newton
    on f(v, omega) = det D(e^{-i omega dt}; v) = 0 (docs/characteristic_equation.md §6) from
    (value, omega), the fixed point followed by Newton from m_near. A complex pair (Hopf) is
    two real equations in (v, omega); a real root, omega dt = 0 (branch point) or pi (period
    doubling), one in v, with omega held. df/dv is a central difference of step h (default
    1e-5 max(1, |v|)), each side re-solving the fixed point; df/domega is exact. Stops when
    the step is below tol, relative in v and in omega dt. Returns value, omega (rad/ms),
    freq_hz, m and r (Hz) at the crossing, and the iterations used. """
    v, m = float(value), m_near
    dt = _single(build, v).dt
    real = _crossing_kind(omega, dt) != "hopf"
    for it in range(1, maxiter + 1):
        c, m = _char_at(build, v, m)
        s = torch.tensor([1j * omega * dt], dtype=torch.complex128)
        f, df = char_det(c, s)
        hv = h or 1e-5 * max(1.0, abs(v))
        fp = char_det(_char_at(build, v + hv, m)[0], s)[0]
        fm = char_det(_char_at(build, v - hv, m)[0], s)[0]
        fv = complex((fp - fm) / (2 * hv))
        f, fw = complex(f), complex(df) * 1j * dt              # d/domega = i dt d/ds
        if real:
            dv, dw = -f.real / fv.real, 0.0
        else:
            J = torch.tensor([[fv.real, fw.real], [fv.imag, fw.imag]], dtype=torch.float64)
            dv, dw = torch.linalg.solve(J, -torch.tensor([f.real, f.imag], dtype=torch.float64)).tolist()
        v, omega = v + dv, omega + dw
        if abs(dv) < tol * max(1.0, abs(v)) and abs(dw) * dt < tol:
            c, m = _char_at(build, v, m)
            return dict(value=v, omega=abs(omega), freq_hz=abs(omega) / (2 * math.pi) * 1e3,
                        m=m, r=m / dt * 1e3, iterations=it)
    raise ValueError(f"crossing: no convergence from value {value}, omega {omega} in {maxiter} "
                     f"iterations (last value {v}, omega {omega})")


BIFURCATIONS = ("saddle-node", "hopf", "period-doubling", "branch-point")


def find_bifurcations(scan: list[dict], build, tol: float = 0.01) -> list[dict]:
    """ The local bifurcations of the fixed points along a scan_cut result. One of
    BIFURCATIONS:

      saddle-node      the fixed-point count changes between neighbours (two fixed points
                       merge and vanish); bisected on the count to `tol` in the cut's value.
                       Its real +1 eigenvalue is not reported again as a crossing.
      hopf             a complex pair crosses the unit circle: a cycle is born or dies.
      period-doubling  a real eigenvalue crosses -1.
      branch-point     a real eigenvalue crosses +1 with the count unchanged (transcritical,
                       or a pitchfork the grid did not resolve).

    The last three are crossings: a fixed point is stable at one neighbour and not at the next
    (n_unstable 0 against > 0), with equal counts (the fixed point followed by nearest
    neighbour). The critical mode is the leading root of the characteristic equation at the
    unstable neighbour (leading_root), and `crossing` solves for where it sits on the unit
    circle, by Newton from the bracket's midpoint; the result must fall inside the bracket,
    else ValueError.

    Each is a dict with "kind", "value", and the bracket "lo"/"hi" from the scan; a saddle-node
    adds "counts" (before, after); a crossing adds "side" (where the fixed point is unstable,
    "above"/"below" the value), "freq_hz", "r" (Hz) and "mu" (1/ms, 0 by construction) at the
    crossing. """
    out = []
    for a, b in pairwise(scan):
        if len(a["m"]) != len(b["m"]):
            lo, hi = a["value"], b["value"]
            while hi - lo > tol:
                mid = 0.5 * (lo + hi)
                n = len(_fixed_points_at(build, mid))
                lo, hi = (mid, hi) if n == len(a["m"]) else (lo, mid)
            out.append(dict(kind="saddle-node", value=0.5 * (lo + hi), lo=a["value"],
                            hi=b["value"], counts=(len(a["m"]), len(b["m"]))))
            continue
        for i, m in enumerate(a["m"]):
            j = int(((b["m"] - m).norm(dim=-1)).argmin())
            un_a, un_b = bool(a["n_unstable"][i] > 0), bool(b["n_unstable"][j] > 0)
            if un_a == un_b:
                continue
            u_val, u_m = (a["value"], m) if un_a else (b["value"], b["m"][j])
            c, _ = _char_at(build, u_val, u_m)
            lead = leading_root(c)
            x = crossing(build, 0.5 * (a["value"] + b["value"]), lead["omega"], u_m)
            if not a["value"] <= x["value"] <= b["value"]:
                raise ValueError(f"crossing at {x['value']} left its bracket "
                                 f"[{a['value']}, {b['value']}]")
            out.append(dict(kind=_crossing_kind(x["omega"], c["dt"]), value=x["value"],
                            lo=a["value"], hi=b["value"],
                            side="above" if un_b else "below",
                            freq_hz=x["freq_hz"], r=x["r"], mu=0.0))
    return out


# Bifurcation curves on a map
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~
#
# On a 2-D map (x, y) the Hopf points and the folds of the fixed points are curves, followed by
# pseudo-arclength continuation (docs/characteristic_equation.md §6). The fixed point m is an
# unknown alongside the parameters, so a curve goes through a fold of the fixed points onto the
# other branch instead of losing it:
#
#   hopf   G(m; x, y) = 0 and det D(e^{-i omega dt}; x, y, m) = 0: M + 2 equations in (x, y, m,
#          omega), the pair e^{+-i omega dt} on the unit circle;
#   fold   G(m; x, y) = 0 and det D(1; x, y, m) = 0 (real): M + 1 equations in (x, y, m), an
#          eigenvalue at +1, i.e. a saddle-node (or a branch point).
#
# G = m - F(m) is the overlap residual. The unknowns are scaled, U = (x / L_x, y / L_y, m / m_max,
# [omega dt]), L the map's axis ranges and m_max = dt / t_abs (overlap_ceiling), so a step ds is
# a fraction of the map. `build_xy(xy (B, 2), device)` gives the batch at any points of the
# plane (setups.System.plane_batch).

CURVE_KINDS = ("hopf", "fold")


def _curve_eval(build_xy, kind: str, U: torch.Tensor, L: torch.Tensor, m_max: float,
                h: float = 1e-6) -> tuple[torch.Tensor, torch.Tensor] | None:
    """ The equations E (n - 1,) of `kind` at U (n,) and their Jacobian (n - 1, n): x, y and m
    derivatives by central differences of step h in U, from one batch of 1 + 2 (2 + M)
    systems; the omega one exactly. None where the equations are not finite. """
    M = len(U) - 2 - (kind == "hopf")
    nv = 2 + M
    P = U[:nv].repeat(1 + 2 * nv, 1)
    for k in range(nv):
        P[1 + 2 * k, k] += h
        P[2 + 2 * k, k] -= h
    mf = build_xy(P[:, :2] * L, "cpu")
    m = P[:, 2:] * m_max
    G = mf.fp_residual(m) / m_max                                           # (P, M)
    s = torch.full((len(P), 1), 1j * float(U[-1]) if kind == "hopf" else 0j,
                   dtype=torch.complex128)
    f, df = char_det(char_data(mf, m), s)
    f = f[:, 0]
    E = torch.cat([G, f.real[:, None]] + ([f.imag[:, None]] if kind == "hopf" else []), -1)
    if not bool(torch.isfinite(E).all()):
        return None
    J = torch.stack([(E[1 + 2 * k] - E[2 + 2 * k]) / (2 * h) for k in range(nv)], -1)
    if kind == "hopf":
        dw = 1j * df[0, 0]                                                  # d/d(omega dt)
        J = torch.cat([J, torch.cat([torch.zeros(M, dtype=torch.float64),
                                     torch.tensor([dw.real, dw.imag])])[:, None]], -1)
    return E[0], J


def _correct(ev, U: torch.Tensor, row: torch.Tensor, rhs: float, tol: float = 1e-9,
             maxiter: int = 8) -> tuple[torch.Tensor, torch.Tensor, int] | None:
    """ Newton on the curve's equations plus one linear condition row . U = rhs (the
    pseudo-arclength hyperplane, or a coordinate held fixed): the corrected U, the Jacobian
    there and the iterations used; None if it does not converge. """
    for it in range(1, maxiter + 1):
        r = ev(U)
        if r is None:
            return None
        E, J = r
        dU, info = torch.linalg.solve_ex(torch.cat([J, row[None]]),
                                         -torch.cat([E, (row @ U - rhs)[None]]))
        if int(info) != 0:
            return None
        U = U + dU
        if not bool(torch.isfinite(U).all()):
            return None
        if float(dU.norm()) < tol:
            r = ev(U)
            return U, (J if r is None else r[1]), it
    return None


def _tangent(J: torch.Tensor, prev: torch.Tensor | None) -> torch.Tensor:
    """ The unit null vector of the (n - 1, n) Jacobian, oriented along prev. """
    t = torch.linalg.svd(J)[2][-1]
    return -t if prev is not None and float(t @ prev) < 0 else t


def trace_curve(build_xy, kind: str, U0: torch.Tensor, L: Sequence[float], m_max: float,
                box: Sequence[float], ds: float = 0.02, ds_min: float = 1e-4,
                ds_max: float = 0.02, max_steps: int = 1000) -> dict:
    """ The curve of `kind` through the solution U0 (scaled, see above), continued both ways
    by pseudo-arclength: predictor along the tangent, Newton corrector on the hyperplane
    normal to it, the step growing after quick corrections and halving after failed ones.
    Each direction stops when the curve leaves box = (x_lo, x_hi, y_lo, y_hi), closes, a Hopf
    pair reaches omega = 0 (a Bogdanov-Takens point), m leaves [0, m_max], or the step falls
    below ds_min ("stalled"). Returns xy (N, 2), m (N, M), omega_dt (N,) for a Hopf curve,
    and ends, the reason each direction stopped. """
    L = torch.as_tensor(L, dtype=torch.float64)
    ev = lambda U: _curve_eval(build_xy, kind, U, L, m_max)
    r0 = ev(U0)
    if r0 is None:
        raise ValueError("trace_curve: the equations are not finite at the start")
    M = len(U0) - 2 - (kind == "hopf")
    halves, ends = [], []
    for sign in (1.0, -1.0):
        U, t = U0, sign * _tangent(r0[1], None)
        pts, step, end, near_bt = [], ds, "max_steps", False
        for _ in range(max_steps):
            Up = U + step * t
            res = _correct(ev, Up, t, float(t @ Up))
            if res is None:
                step /= 2
                if step < ds_min:
                    end = "omega -> 0 (Bogdanov-Takens)" if near_bt else "stalled"
                    break
                continue
            # omega reaching 0, or passing it onto the mirror (conjugate) copy of the curve:
            # a Bogdanov-Takens point, approached in halves of the step
            bt = kind == "hopf" and (abs(float(res[0][-1])) < 1e-6
                                     or float(res[0][-1]) * float(U0[-1]) < 0)
            if bt and step > 4 * ds_min:
                step /= 2
                near_bt = True
                continue
            U, J, it = res
            t = _tangent(J, t)
            pts.append(U)
            if it <= 3 and not near_bt:
                step = min(1.5 * step, ds_max)
            x, y = float(U[0] * L[0]), float(U[1] * L[1])
            if not (box[0] <= x <= box[1] and box[2] <= y <= box[3]):
                end = "left map"
                break
            if not bool(((U[2:2 + M] >= 0) & (U[2:2 + M] <= 1)).all()):
                end = "m out of range"
                break
            if bt:
                end = "omega -> 0 (Bogdanov-Takens)"
                break
            if len(pts) > 5 and float((U[:2] - U0[:2]).norm()) < step:
                end = "closed"
                break
        halves.append(pts)
        ends.append(end)
        if end == "closed":
            break
    U = torch.stack([*reversed(halves[1] if len(halves) > 1 else []), U0, *halves[0]])
    out = dict(kind=kind, xy=U[:, :2] * L, m=U[:, 2:2 + M] * m_max, ends=ends)
    if kind == "hopf":
        out["omega_dt"] = U[:, -1].abs()
    return out


def _seed(build_xy, kind: str, U: torch.Tensor, axis: int, L: torch.Tensor,
          m_max: float) -> torch.Tensor | None:
    """ A solution of `kind` on the grid line where coordinate 1 - axis is held at U's, by
    Newton from U; None if it does not converge. """
    row = torch.zeros(len(U), dtype=torch.float64)
    row[1 - axis] = 1.0
    res = _correct(lambda V: _curve_eval(build_xy, kind, V, L, m_max), U, row,
                   float(U[1 - axis]), maxiter=20)
    return None if res is None else res[0]


def bifurcation_curves(scan: list[dict], build_xy, xs: torch.Tensor, ys: torch.Tensor,
                       device: str = "cuda" if torch.cuda.is_available() else "cpu",
                       **kw) -> list[dict]:
    """ Every Hopf and fold curve a map's scan_cut result (cells y-major on the grid xs x ys)
    shows, as trace_curve results. Seeds are the grid edges where a fixed point followed by
    nearest neighbour turns unstable, or changes its number of unstable eigenvalues while
    unstable on both sides (a second pair crossing: 2 <-> 4), with the fixed-point count
    unchanged (Hopf; a real eigenvalue crossing is skipped), or where the count changes
    (fold). Each seed is solved for on its edge and traced; an edge within half a cell of a
    curve of its kind already traced is not seeded again (a second pair's edge only if that
    curve's pair is the one crossing there, _explains: two pairs' curves run close near a
    Hopf-Hopf point). A Hopf
    curve's points carry "n_other": the eigenvalues outside the unit circle besides the
    critical pair, so 0 where the fixed point actually loses stability, counted on `device`.
    kw go to trace_curve. """
    nx, ny = len(xs), len(ys)
    xs, ys = xs.double(), ys.double()
    L = torch.tensor([float(xs[-1] - xs[0]), float(ys[-1] - ys[0])], dtype=torch.float64)
    box = (float(xs[0]), float(xs[-1]), float(ys[0]), float(ys[-1]))
    probe = build_xy(torch.stack([xs[:1], ys[:1]], -1), "cpu")
    m_max, dt = overlap_ceiling(probe), probe.dt
    xy = lambda k: torch.stack([xs[k % nx], ys[k // nx]])
    seeds = []                                   # (kind, k, k2, m guess, unstable side's m)
    for k in range(nx * ny):
        for k2 in ([k + 1] if (k + 1) % nx else []) + ([k + nx] if k + nx < nx * ny else []):
            a, b = scan[k], scan[k2]
            if len(a["m"]) != len(b["m"]):
                more, less = (a, b) if len(a["m"]) > len(b["m"]) else (b, a)
                gone = [r for r in more["m"] if not len(less["m"])
                        or float((less["m"] - r).norm(dim=-1).min()) > 0.1 * m_max]
                if len(gone) >= 2:
                    seeds.append(("fold", k, k2, 0.5 * (gone[0] + gone[1])))
                continue
            for i, m in enumerate(a["m"]):
                j = int(((b["m"] - m).norm(dim=-1)).argmin())
                na, nb = int(a["n_unstable"][i]), int(b["n_unstable"][j])
                if (na > 0) != (nb > 0):
                    seeds.append(("hopf", k, k2, m if na else b["m"][j]))
                elif na != nb:                   # a second pair, the fixed point unstable
                    seeds.append(("hopf2", k, k2, m if na > nb else b["m"][j]))
    curves = []
    for kind, k, k2, m in seeds:
        mid = 0.5 * (xy(k) + xy(k2))
        axis = 0 if k2 == k + 1 else 1
        U = torch.cat([mid / L, m.double() / m_max])
        if kind == "fold" and any(c["kind"] == kind and _near_polyline(
                mid / L, c["xy"] / L, 0.5 / (nx - 1)) for c in curves):
            continue
        near = [c for c in curves if c["kind"] == "hopf"
                and _near_polyline(mid / L, c["xy"] / L, 0.5 / (nx - 1))]
        if kind == "hopf" and near:
            continue
        if kind != "fold":
            c0 = char_data(build_xy(mid[None], "cpu").select(0), m.double())
            if kind == "hopf2" and any(_explains(c0, c, mid / L, L) for c in near):
                continue
            # the crossing pair: the leading one where the fixed point turns unstable; behind
            # an unstable pair, the one nearest the unit circle
            omega = (leading_root(c0)["omega"] if kind == "hopf"
                     else _nearest_circle_root(c0).imag / dt)
            kind = "hopf"
            if _crossing_kind(omega, dt) != "hopf":
                continue
            U = torch.cat([U, torch.tensor([omega * dt], dtype=torch.float64)])
        U = _seed(build_xy, kind, U, axis, L, m_max)
        lo, hi = sorted((float(xy(k)[axis]), float(xy(k2)[axis])))
        if U is None or not lo <= float(U[axis] * L[axis]) <= hi:
            continue
        cv = trace_curve(build_xy, kind, U, L, m_max, box, **kw)
        if kind == "hopf":
            cv["n_other"] = torch.tensor(
                [count_unstable(char_data(build_xy(p[None], device).select(0), mm), 1e-5)
                 for p, mm in zip(cv["xy"], cv["m"])])
        curves.append(cv)
    return curves


def _explains(c0: dict, cv: dict, p: torch.Tensor, L: torch.Tensor, mu_tol: float = 0.02) -> bool:
    """ Whether the traced Hopf curve cv accounts for a change in the unstable count at the
    scaled point p: Newton from cv's pair at its nearest point (char_data c0 at p) lands on a
    root within mu_tol /ms of the unit circle. Half a cell off the curve that pair's mu is
    already ~0.003-0.007 /ms (E-I f5.w_EI.w_EE, 41 cells), so not tighter: at 2e-3 every
    edge of a curve was traced again (35 curves for 3). """
    i = int((cv["xy"] / L - p).norm(dim=-1).argmin())
    s0 = torch.tensor([1j * float(cv["omega_dt"][i])], dtype=torch.complex128,
                      device=c0["Phi"].device)
    s, ok = char_roots(c0, s0)
    return bool(ok[0]) and abs(float(s[0].real)) < mu_tol * c0["dt"]


def _nearest_circle_root(c: dict, n_starts: int = 32, chunk: int = 1024,
                         tol: float = 1e-12) -> complex:
    """ The root of ONE system nearest the unit circle (|mu| least), s = (mu + i omega) dt with
    omega >= 0: Newton from the n_starts points of a fine grid on the circle where |f/f'| is
    smallest, as leading_root does from its line. """
    M, Q = c["Phi"].shape[-2:]
    th = torch.linspace(0.0, math.pi, 4 * M * Q, dtype=torch.float64)
    s = torch.complex(torch.zeros_like(th), th).to(c["Phi"].device)
    dist = torch.cat([(f[0] / f[1]).abs() for f in (char_det(c, s[i:i + chunk])
                                                    for i in range(0, len(s), chunk))])
    s, ok = char_roots(c, s[dist.argsort()[:n_starts]], tol=tol)
    s = s[ok]
    if not len(s):
        raise ValueError("_nearest_circle_root: Newton converged from no start")
    z = s[s.real.abs().argmin()]
    return complex(float(z.real), abs(float(z.imag)))


def _near_polyline(p: torch.Tensor, P: torch.Tensor, r: float) -> bool:
    """ Whether the point p (2,) lies within r of the polyline P (N, 2). """
    if len(P) == 1:
        return float((P[0] - p).norm()) < r
    a, b = P[:-1], P[1:]
    t = (((p - a) * (b - a)).sum(-1) / ((b - a) ** 2).sum(-1).clamp_min(1e-300)).clamp(0, 1)
    return float((a + t[:, None] * (b - a) - p).norm(dim=-1).min()) < r


# Attractors
# ~~~~~~~~~~
#
# What a run reaches, read off its recorded rates. For batched runs from two starts (silent, and
# near a fixed point): linear stability says nothing about which attractor a start lands on, nor
# about a cycle coexisting with a stable fixed point -- the reason the first E-I presets failed.

ATTRACTORS = ("async", "cycle", "settling")


def classify_attractor(r: torch.Tensor, pop: int = 0,
                       amp_tol: float = 0.05, ratio_tol: float = 0.05) -> list[str]:
    """ One of ATTRACTORS per system, from recorded rates r (*b, T, M) in Hz:

      async     the peak-to-peak of population `pop` is below amp_tol of its mean: settled.
      cycle     oscillating, the last and first cycles' amplitudes within ratio_tol
                (analysis.cycle_amplitude_ratio).
      settling  oscillating, the amplitude still moving: ringing onto a fixed point or growing
                towards a cycle -- record longer.

    No class for peaks above 1/t_abs: with the synaptic filter those are narrow but resolved
    cycles (burst FWHM 0.5-2 ms, sigma converging at first order in dt; checked on both phase
    maps 2026-12-09), not mass collapsing into one bin.

    Returns a flat list over the leading axes, in their row-major order. """
    flat = r.reshape((-1,) + r.shape[-2:])
    out = []
    for x in flat:
        y = x[:, pop]
        if float(y.max() - y.min()) < amp_tol * float(y.mean().abs().clamp_min(1e-12)):
            out.append("async")
        else:
            ratio = an.cycle_amplitude_ratio(y)
            out.append("cycle" if abs(ratio - 1) <= ratio_tol else "settling")
    return out


def resolve_settling(classes: Sequence[str], stable: torch.Tensor,
                     amp_ratio: torch.Tensor) -> list[str]:
    """ classify_attractor's "settling" runs given the class they are heading for, from the
    fixed points instead of a longer run: near a Hopf the leading growth rate goes to zero, so
    any finite run leaves a band of cells still in their transient, however long.

    A settling run that is decaying (amp_ratio < 1) where a stable fixed point exists is
    ringing onto it: "async". One that is growing (amp_ratio > 1) where none does is heading
    for a cycle: "cycle" (the small one off a supercritical Hopf; a run that would grow on
    into bursts is not told apart). Where the trend and the stability disagree -- decaying with
    no stable fixed point, or growing with one, as a subcritical Hopf or bistability would --
    it stays "settling". `stable` (B,) bool, `amp_ratio` (B,) as in analysis.cycle_summary. """
    out = []
    for c, st, q in zip(classes, stable.tolist(), amp_ratio.tolist()):
        if c == "settling" and st and q < 1:
            c = "async"
        elif c == "settling" and not st and q > 1:
            c = "cycle"
        out.append(c)
    return out


CLASSES = ("async", "cycle", "locked", "torus", "chaotic")  # the paper's, one per cell
K_LOCK = 3          # a cycle of this many peaks or more is "locked": in the E-I wedge the
                    # windows of 3, 6, 7, 8, 10 peaks sit among tori and chaos, tori locked
                    # into a periodic orbit; P1 and P2 are the branches off the Hopf. Locked
                    # and torus together are the quasi-periodic states of the text
K_MAX = 32          # longest period, in peaks, told from a torus. Periodic windows of 8 and
                    # 10 peaks sit inside the E-I chaos at w_EE = 1340 (2026-12-22)
H_TOL = 2e-3        # of the largest peak: heights this close repeat
DRIFT = 0.9         # |mean sign| of successive peak changes above which the peaks drift: a
                    # transient. Tori and chaos beside the E-I Hopf-Hopf point stay below
                    # 0.46 (31 x 31 cells after 10 s, 2026-12-22)
SPREAD = 0.05       # of the largest peak: heights spread less than this are a cycle, its
                    # period not read. In E1 at beta >~ 1.4 the bursts are a few steps wide
                    # (r_E peaks ~700-1000 Hz) and their sampled heights jitter by 0.2-1.7 %,
                    # never repeating (868 "tori" at dt = 0.1, 170 at 0.05) or repeating with
                    # the sampling phase (133 "locked" at 0.1, 92 at 0.05). E-I tori and
                    # locked tori spread theirs over tens of percent (2 of 325 locked under)
LAM_CHAOS = 5e-4    # 1/ms: chaotic where the second half of the exponent's average exceeds it.
                    # The first half is biased up while the separation aligns with the most
                    # unstable direction (+0.1..+1.25 /s on cycles). Over the second 10 s,
                    # cycles read -0.31..+0.30 /s and tori cluster at -0.33..+0.25; chaos runs
                    # from 0.58 up, the gap between nearly empty (10 of 909 aperiodic cells of
                    # the E-I wedge map in 0.3..0.5; dt = 0.1, 2026-12-23)


def peak_period(h: torch.Tensor) -> int:
    """ The smallest k <= K_MAX (and half the record) with h[i + k] = h[i] for every peak, to
    H_TOL of the largest; 0 if none. h (n,) peak heights in order. """
    h = h.double()
    tol = H_TOL * float(h.abs().max())
    for k in range(1, min(K_MAX, len(h) // 2) + 1):
        if float((h[k:] - h[:-k]).abs().max()) <= tol:
            return k
    return 0


def attractor_class(classes: Sequence[str], stable: torch.Tensor, amp_ratio: torch.Tensor,
                    peaks: Sequence[torch.Tensor] | None = None,
                    lam_halves: torch.Tensor | None = None) -> dict:
    """ One of CLASSES per cell, from classify_attractor's `classes`, the fixed points'
    `stable` and `amp_ratio` (as for resolve_settling), the r_E peak heights `peaks` per cell
    and the halves of the largest Lyapunov exponent `lam_halves` (B, 2) in 1/ms:

      chaotic  the second half of lambda above LAM_CHAOS.
      async    settled, or a transient ringing onto a stable fixed point (resolve_settling).
      cycle    the peaks stay within SPREAD of the largest ("k" 0: narrow bursts, sampled
               heights jittering), or repeat with a period of fewer than K_LOCK peaks
               (peak_period; "k" holds it).
      locked   they repeat with a period of K_LOCK to K_MAX peaks: a mode-locked torus.
      torus    they do not, nor drift, and that half is not above LAM_CHAOS.

    Without lambda the last cannot be told from chaos: "aperiodic" instead. Without peaks a
    cell is classed as resolve_settling has it. Cells still in their transient -- the run's
    amplitude moving (classify_attractor's "settling"), or the peaks drifting one way -- keep
    the class of the evidence (resolve_settling, else the amplitude's trend) and are flagged
    in "transient", for debugging.

    Returns dict(cls=list, k=(B,) int with 0 where not a cycle, transient=(B,) bool). """
    resolved = resolve_settling(classes, stable, amp_ratio)
    B = len(resolved)
    chaotic = ((lam_halves[:, 1] > LAM_CHAOS) if lam_halves is not None
               else torch.zeros(B, dtype=torch.bool))
    out, k, transient = [], torch.zeros(B, dtype=torch.long), torch.zeros(B, dtype=torch.bool)
    for i, (raw, c) in enumerate(zip(classes, resolved)):
        trend = "async" if float(amp_ratio[i]) < 1 else "cycle"
        if chaotic[i]:
            c = "chaotic"
        elif c == "async" or peaks is None or len(peaks[i]) < 3:
            transient[i] = raw == "settling"
            c = trend if c == "settling" else c
        elif float(peaks[i].max() - peaks[i].min()) < SPREAD * float(peaks[i].max()):
            c = "cycle"         # a burst too narrow for its sampled heights to repeat, or to
                                # repeat only with the sampling phase: no period read
        elif n := peak_period(peaks[i]):
            c, k[i] = "cycle" if n < K_LOCK else "locked", n
        elif abs(float(peaks[i].diff().sign().mean())) > DRIFT:
            transient[i] = True
            c = trend if c == "settling" else c
        else:
            c = "torus" if lam_halves is not None else "aperiodic"
        out.append(c)
    return dict(cls=out, k=k, transient=transient)
