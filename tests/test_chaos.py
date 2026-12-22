""" rdme.chaos: the largest Lyapunov exponent against the characteristic equation at a stable
fixed point, ~0 on a limit cycle, positive on the E-I chaotic strip; the peak return map on
signals with known answers. """

import math

import pytest
import torch

import rdme.chaos as ch
import rdme.equations as eq
import rdme.stability as stab
from rdme.setups import SYSTEMS

E1 = SYSTEMS["E1"]
DT = 0.2


def _settled(name: str, t_equi: float = 2000.0):
    mf = E1.mf(**E1.point(name), dt=DT, hazard="poisson_cloglog")
    mf.trajectory(T=eq.n_steps(t_equi, DT), pb=False)
    return mf


def test_lyapunov_at_a_fixed_point_is_its_leading_mu():
    """ E1 f3det.J.async: a stable focus. Once the perturbation has turned onto the leading
    mode (the first half), the exponent is that mode's mu (-0.0237 /ms at dt = 0.2). """
    mf = _settled("f3det.J.async")
    mu = stab.leading_root(stab.char_data(mf, mf.fixed_points()[0]))["mu"]
    o = ch.largest_lyapunov(mf, T=eq.n_steps(4000.0, DT), renorm=eq.n_steps(10.0, DT))
    assert float(o["halves"][1]) == pytest.approx(mu, rel=0.02)


def test_lyapunov_on_a_limit_cycle_is_zero():
    """ E1 f3det.J.cycle: the phase direction neither grows nor shrinks, so ~0 -- against
    ~-0.024 /ms at the fixed point above. """
    mf = _settled("f3det.J.cycle")
    o = ch.largest_lyapunov(mf, T=eq.n_steps(4000.0, DT), renorm=eq.n_steps(10.0, DT))
    assert abs(float(o["halves"][1])) < 2e-3


def test_lyapunov_leaves_the_model_where_it_was():
    mf = _settled("f3det.J.cycle", t_equi=200.0)
    p, z = mf.p.clone(), mf.z.clone()
    o = ch.largest_lyapunov(mf, T=50, renorm=10, record=True)
    assert torch.equal(mf.p, p) and torch.equal(mf.z, z)
    assert o["m"].shape == (50, 1) and o["log_growth"].shape == (5,)


def test_lyapunov_on_a_batch_is_each_system():
    """ A batch of the fixed point and the cycle: each its own exponent. """
    J = [E1.sweeps["f3det.J"].marks[k] for k in ("async", "cycle")]
    mf = E1.cut_batch("f3det.J", torch.tensor(J, dtype=torch.float64), dt=DT,
                      hazard="poisson_cloglog")
    mf.trajectory(T=eq.n_steps(2000.0, DT), pb=False)
    o = ch.largest_lyapunov(mf, T=eq.n_steps(4000.0, DT), renorm=eq.n_steps(10.0, DT))
    assert o["lam"].shape == (2,)
    assert float(o["halves"][1, 0]) < -0.02 and abs(float(o["halves"][1, 1])) < 2e-3


@pytest.mark.slow
def test_lyapunov_on_the_ei_chaotic_strip():
    """ E-I f5.w_EI.w_EE at (1510, 1340), on the strip where both pairs of its Hopf-Hopf point
    are unstable: +5.3 /s at dt = 0.1 and +4.7 at 0.05 over 20 s (2026-12-22). """
    mf = SYSTEMS["EI"].plane_batch("f5.w_EI.w_EE", torch.tensor([[1510.0, 1340.0]]),
                                   dt=0.1, hazard="poisson_cloglog").select(0)
    mf.trajectory(T=eq.n_steps(5000.0, 0.1), pb=False)
    o = ch.largest_lyapunov(mf, T=eq.n_steps(15000.0, 0.1), renorm=eq.n_steps(10.0, 0.1))
    assert float(o["lam"]) > 2e-3 and float(o["halves"].min()) > 1e-3


def test_return_map_of_a_cycle_is_one_point():
    t = torch.arange(20000, dtype=torch.float64) * 0.1
    h0, h1 = ch.peak_return_map(10 + torch.sin(2 * math.pi * t / 37.0))
    assert len(h0) > 40
    assert float((h1 - h0).abs().max()) < 1e-4 and float(h0.max() - h0.min()) < 1e-4


def test_return_map_of_a_torus_is_a_closed_curve():
    """ Two incommensurate frequencies: the peak heights spread over an interval, and the
    return map is a curve, not a point. """
    t = torch.arange(200000, dtype=torch.float64) * 0.1
    x = 10 + torch.sin(2 * math.pi * t / 37.0) + 0.3 * torch.sin(2 * math.pi * t / (37.0 * math.sqrt(2)))
    h0, h1 = ch.peak_return_map(x)
    assert float(h0.max() - h0.min()) > 0.3
    assert len(torch.unique(torch.round(h0 * 1e4))) > 50
