""" The refractory kernel is the standard reset: dead time, then u_r exp(-(u - t_abs)/tau_m),
the reset potential relaxing at the membrane rate, evaluated at the interspike interval
u = (n+1)*dt each age bin stands for. """

import math

import pytest
import torch

import rdme.equations as eq
from rdme.mean_field import RDMIsingModel

T_ABS, U_R, TAU = 1.0, -2.0, 3.0
DTS = [1.0, 0.5, 0.25, 0.2, 0.125, 0.1, 0.05]


def _kernel(dt, u_r=U_R, tau=TAU, t_abs=T_ABS):
    return eq.refractory_kernel(int(20 / dt), u_r, tau, dt=dt, t_abs=t_abs)


@pytest.mark.parametrize("dt", [1.0, 0.2, 0.05])
def test_first_eligible_bin_is_the_reset(dt):
    R = _kernel(dt)
    n_abs = eq.n_abs_bins(T_ABS, dt)
    assert R[n_abs].item() == U_R


@pytest.mark.parametrize("dt", [0.5, 0.25, 0.1])
def test_kernel_decays_at_the_membrane_rate_from_the_window_end(dt):
    """ R_n = u_r (1 - alpha)^(n - n_abs) for n >= n_abs, alpha = 1 - exp(-dt/tau_m). """
    R = _kernel(dt)
    n_abs = eq.n_abs_bins(T_ABS, dt)
    alpha = 1 - math.exp(-dt / TAU)
    n = torch.arange(n_abs, R.numel())
    assert torch.allclose(R[n_abs:], U_R * (1 - alpha) ** (n - n_abs), rtol=1e-12, atol=0)


@pytest.mark.parametrize("u", [1.0, 1.5, 2.0, 3.0, 5.0, 10.0])
def test_kernel_at_fixed_age_does_not_depend_on_dt(u):
    on_grid = [dt for dt in DTS if abs(u / dt - round(u / dt)) < 1e-9]
    vals = [_kernel(dt)[round(u / dt) - 1].item() for dt in on_grid]
    assert vals == pytest.approx([U_R * math.exp(-(u - T_ABS) / TAU)] * len(on_grid), rel=1e-12)


def test_reset_to_rest_is_pure_dead_time():
    """ u_r = 0: no relative term, no nan anywhere, in the mean field and the spins. """
    dt = 0.25
    R = _kernel(dt, u_r=0.0)
    assert bool((R == 0.0).all())

    one = torch.tensor([1.0])
    tail = eq.field_tail(5.0, 0.0 * one, T_ABS * one, 6.0 * one, 1.0 * one)
    assert tail.item() == pytest.approx(math.exp(-(5.0 - T_ABS) / 6.0))   # S clamped to t_abs
    U = eq.age_window(1.0 * one, 0.0 * one, T_ABS * one, 6.0 * one, 1.0 * one, 1e-6)
    assert bool(torch.isfinite(U).all())

    kw = dict(J=2.0, E=0.5, beta=2.0, theta=1.0, tau_int=6.0, dt=dt, t_abs=T_ABS,
              hazard="poisson_exact")
    mf = RDMIsingModel(u_r=0.0, **kw)
    assert bool((mf.R == 0.0).all())
    a = mf.trajectory(400, pb=False)
    assert bool(torch.isfinite(a["m"]).all())
    assert math.isfinite(mf.truncation_error().item())
