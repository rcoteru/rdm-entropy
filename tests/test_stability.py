""" rdme.stability: the characteristic equation against the dense oracle, the batched and chunked
solvers against their one-shot forms, the fixed points a lattice alone misses, a bifurcation
on a cut, and the attractor classes on signals with known answers. """

import math

import pytest
import torch

import rdme.stability as stab
from conftest import SETTLED
from rdme.setups import RDMIsingModelPoints, RDMWilsonCowan, RDMWilsonCowanPoints

# The Schwalger 2017 Fig. 5 neuron, identical for E and I; dt = 0.2 keeps Q ~ 1000
FIG5 = dict(beta_E=0.4, beta_I=0.4, theta_E=15.0, theta_I=15.0, tau_m_E=20.0, tau_m_I=20.0,
            u_r_E=0.0, u_r_I=0.0, tau_s_E=3.0, tau_s_I=6.0, nu0=0.01, t_abs=4.0,
            dt=0.2, hazard="poisson_cloglog")


@pytest.fixture(scope="module")
def settled():
    net = RDMWilsonCowan(**SETTLED, dt=0.2, hazard="poisson_cloglog")
    return net, net.fixed_points()[0]


def test_fp_sweep_in_chunks_is_the_one_shot_sweep():
    W = torch.tensor([0.0, 400.0, 900.0])
    mf = RDMWilsonCowanPoints(0.8, w_EE=960., w_EI=W, w_IE=-1200., w_II=-1200., E_exc=24.,
                              E_inh=24., **FIG5)
    r1, ok1 = mf.fp_sweep(n_per_axis=4, chunk=None)
    r2, ok2 = mf.fp_sweep(n_per_axis=4, chunk=5)
    assert torch.equal(ok1, ok2)
    assert torch.allclose(r1[ok1], r2[ok2], rtol=0, atol=1e-12)


def test_run_chunked_halves_on_out_of_memory():
    """ A function that only fits 3 rows at a time: the chunk halves from 10 to 2, and the
    result is the whole range in order. """
    def fn(sl):
        if sl.stop - sl.start > 3:
            raise torch.OutOfMemoryError("too big")
        return torch.arange(sl.start, sl.stop)
    out, chunk = stab.run_chunked(fn, 10)
    assert torch.equal(out, torch.arange(10))
    assert chunk == 2


def test_fixed_points_finds_what_the_lattice_alone_misses():
    """ The w(I→I) = 0 E-I family at w(E→I) = 0: a stable low state, a saddle and an unstable
    focus. The default starts include the exact 1-D reduction and find all three. """
    mf = RDMWilsonCowan(0.8, w_EE=960., w_EI=0., w_IE=-1200., w_II=0., E_exc=24., E_inh=24.,
                        **FIG5)
    roots = mf.fixed_points()
    assert len(roots) == 3
    assert len(stab.reduced_guesses(mf)) == 3


def test_a_hopf_on_the_fig5_cut():
    """ Along w(E→I) through Fig. 5 the fixed point loses stability below ~914 (dt = 0.2;
    ~886 with instantaneous synapses) in a Hopf at ~20 Hz: one crossing, unstable below. """
    def build(v, device):
        return RDMWilsonCowanPoints(0.8, w_EE=960., w_EI=v, w_IE=-1200., w_II=-1200.,
                                    E_exc=24., E_inh=24., **FIG5, device=device)
    scan = stab.scan_cut(build, [840.0, 940.0], device="cpu", n_per_axis=6)
    assert [len(s["m"]) for s in scan] == [1, 1]
    assert [int(s["n_unstable"][0]) for s in scan] == [2, 0]      # one pair, unstable below
    lm = stab.find_bifurcations(scan, build, tol=1.0)
    assert len(lm) == 1 and lm[0]["kind"] == "hopf" and lm[0]["side"] == "below"
    assert 895.0 < lm[0]["value"] < 935.0
    assert 15.0 < lm[0]["freq_hz"] < 25.0


def test_leading_root_takes_the_leading_of_crowded_pairs():
    """ E1 at J = 500, beta = 1.6 (tau_s = 3, dt = 0.1): two pairs within 0.1 % in modulus
    per step, ~170 Hz with mu ~ +0.005 /ms leading and ~72 Hz with mu ~ -0.005 behind it.
    ARPACK at k = 2 returned the second (2026-12-09). """
    def build(v, device):
        v = torch.as_tensor(v, dtype=torch.float64).reshape(-1)
        full = lambda x: torch.full(v.shape, x, dtype=torch.float64)
        return RDMIsingModelPoints(J=full(500.0), E=full(15.0), beta=v, theta=full(15.0),
                                   tau_m=full(20.0), u_r=0.0, tau_s=3.0, nu0=0.01, t_abs=4.0,
                                   dt=0.1, hazard="poisson_cloglog", device=device)
    m = stab.scan_cut(build, [1.6], device="cpu")[0]["m"][0]
    o = stab.leading_root(stab.char_data(stab._single(build, 1.6), m))
    assert o["mu"] > 0 and 160.0 < o["omega"] / (2 * math.pi) * 1e3 < 180.0


def test_characteristic_roots_are_the_dense_eigenvalues(settled):
    """ det D vanishes at the leading eigenvalues of the dense Jacobian, Newton from them
    stays there, leading_root finds the first, and the argument principle counts them. """
    net, m = settled
    dt = net.dt
    dense = stab.jacobian_eigvals(net.state_map, net.flatten_state(*net.fp_state(m)))
    dense = dense[dense.abs().argsort(descending=True)][:6]
    s = torch.log(dense)                                       # (mu + i omega) dt
    c = stab.char_data(net, m)
    f, df = stab.char_det(c, s)
    assert ((f / df).abs() < 1e-10).all()
    roots, ok = stab.char_roots(c, s + 1e-4)
    assert ok.all() and torch.allclose(roots, s, rtol=0, atol=1e-10)
    lead = stab.leading_root(c)
    assert lead["mu"] == pytest.approx(float(s[0].real) / dt, abs=1e-10)
    assert lead["omega"] == pytest.approx(abs(float(s[0].imag)) / dt, abs=1e-10)
    mu = s.real / dt
    between = 0.5 * float(mu[3] + mu[4]) if mu[3] - mu[4] > 1e-6 else None
    assert stab.count_unstable(c, float(mu[0]) + 1e-4) == 0
    if between is not None:
        assert stab.count_unstable(c, between) == 4


def test_crossing_sits_on_the_unit_circle():
    """ The Hopf on the Fig. 5 cut by Newton in (w_EI, omega): the leading root there has
    mu = 0 and the crossing's frequency. """
    def build(v, device):
        return RDMWilsonCowanPoints(0.8, w_EE=960., w_EI=v, w_IE=-1200., w_II=-1200.,
                                    E_exc=24., E_inh=24., **FIG5, device=device)
    m = stab._single(build, 914.0).fixed_points()[0]
    x = stab.crossing(build, 914.0, 2 * math.pi * 0.0193, m)
    lead = stab.leading_root(stab._char_at(build, x["value"], x["m"])[0])
    assert abs(lead["mu"]) < 1e-9
    assert lead["omega"] == pytest.approx(x["omega"], abs=1e-9)


def _rates(r_E: torch.Tensor) -> torch.Tensor:
    """ (T, 2) Hz with I a copy of E. """
    return torch.stack([r_E, r_E], -1)


def test_attractor_classes():
    t = torch.arange(20000, dtype=torch.float64) * 0.1
    s = torch.sin(2 * math.pi * t / 50.0)
    r = torch.stack([_rates(20.0 + 0 * t),                                # async
                     _rates(20.0 + 10.0 * s),                             # cycle
                     _rates(20.0 + 300.0 * s.clamp(min=0) ** 8),          # cycle, above 1/t_abs
                     _rates(20.0 + 10.0 * torch.exp(-t / 300.0) * s)])    # settling
    assert stab.classify_attractor(r) == ["async", "cycle", "cycle", "settling"]


def test_resolve_settling():
    """ Decaying onto a stable fixed point is async, growing off an unstable one is a cycle;
    a trend the stability contradicts stays settling, and nothing else is touched. """
    classes = ["settling", "settling", "settling", "settling", "cycle"]
    stable = torch.tensor([True, False, False, True, False])
    ratio = torch.tensor([0.5, 1.5, 0.5, 1.5, float("nan")])
    assert stab.resolve_settling(classes, stable, ratio) == \
        ["async", "cycle", "settling", "settling", "cycle"]
