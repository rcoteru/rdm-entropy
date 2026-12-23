""" rdme.stability: the characteristic equation against the dense oracle, the batched and chunked
solvers against their one-shot forms, the fixed points a lattice alone misses, a bifurcation
on a cut, and the attractor classes on signals with known answers. """

import math

import pytest
import torch

import rdme.stability as stab
from conftest import SETTLED
from rdme.setups import (
    SYSTEMS,
    RDMIsingModelPoints,
    RDMWilsonCowan,
    RDMWilsonCowanPoints,
)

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


def test_no_leading_root_above_the_band():
    """ E1 f3 (J = 0, beta = 0.5): the root at the top of the spectrum, near mu = -0.045 /ms,
    belongs to the age grid's band -- above -0.046 at Q, gone at 2 Q (2026-12-22) -- so there
    is no isolated mode: NaN, with the shift that says why. """
    E1 = SYSTEMS["E1"]
    mf = E1.mf(**E1.point("f3"), dt=0.1, hazard="poisson_cloglog")
    o = stab.leading_root(stab.char_data(mf, mf.fixed_points()[0]))
    assert math.isnan(o["mu"]) and math.isnan(o["omega"])
    assert o["shift"] > stab.MAX_SHIFT


def _ei_fast_inhibition(Q=None):
    """ E-I through Fig. 5 with tau_s(I) = 10.83, tau_m(I) = 5 (dt = 0.2): a stable pair at
    ~10.2 Hz, mu ~ -0.04 /ms, the band from ~-0.064 below. """
    p = SYSTEMS["EI"].point("f5") | dict(tau_s_I=10.8333, tau_m_I=5.0)
    return SYSTEMS["EI"].batch(**p, dt=0.2, hazard="poisson_cloglog", Q=Q).select(0)


@pytest.mark.slow
def test_leading_root_is_not_a_band_root_on_a_padded_grid():
    """ The same system on its own grid and on one four times longer: the leading pair either
    way. On the long grid Newton from the line lands on a band root (115 Hz, mu = -0.067; 136
    Hz at dt = 0.1 on the grid a batch with tau_m(I) = 40 gave it), and the count at the
    default n_theta aliased to the 2 that passed it (110 with a finer contour) (2026-12-22). """
    out = []
    for Q in (None, 4 * _ei_fast_inhibition().Q):
        mf = _ei_fast_inhibition(Q)
        out.append(stab.leading_root(stab.char_data(mf, mf.fixed_points()[0])))
    for o in out:
        assert -0.042 < o["mu"] < -0.037
        assert 10.0 < o["omega"] / (2 * math.pi) * 1e3 < 10.5
    assert out[1]["mu"] == pytest.approx(out[0]["mu"], rel=0.02)


def test_warm_start_is_the_search():
    """ Started from a nearby root, leading_root gives the search's answer; started from a
    root that is not the leading one (its conjugate's partner far below), it still does. """
    mf = _ei_fast_inhibition()
    c = stab.char_data(mf, mf.fixed_points()[0])
    cold = stab.leading_root(c)
    warm = stab.leading_root(c, start=cold["s"] * (1 + 1e-3))
    assert warm["s"] == pytest.approx(cold["s"], abs=1e-12)
    wrong = stab.leading_root(c, start=complex(-0.08 * mf.dt, 0.3))
    assert wrong["s"] == pytest.approx(cold["s"], abs=1e-12)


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


def test_attractor_class():
    """ The paper's classes from the peaks and lambda: a P2 cycle, a torus (peaks filling an
    interval, lambda ~ 0), chaos, async, a transient whose peaks drift one way, and a cycle of
    three peaks (locked); without
    lambda the torus is "aperiodic", and without peaks the classes are resolve_settling's. """
    n = 60
    p2 = torch.tensor([10.0, 12.0] * (n // 2))
    p3 = torch.tensor([10.0, 12.0, 15.0] * (n // 3))
    torus = 10.0 + torch.sin(math.pi * (math.sqrt(5) - 1) * torch.arange(n))   # golden mean
    drift = 10.0 + torch.arange(n) * 0.1
    classes = ["cycle", "settling", "settling", "async", "settling", "cycle"]
    stable = torch.tensor([False, False, False, True, False, False])
    ratio = torch.tensor([1.0, 0.9, 1.2, float("nan"), 1.5, 1.0])
    peaks = [p2, torus, torus, torch.zeros(0), drift, p3]
    lam = torch.tensor([[0.0, 0.0], [1e-4, -1e-4], [5e-3, 4e-3], [-1e-2, -1e-2], [1e-4, 1e-4],
                        [8e-4, 0.0]])
    a = stab.attractor_class(classes, stable, ratio, peaks, lam)
    assert a["cls"] == ["cycle", "torus", "chaotic", "async", "cycle", "locked"]
    assert a["k"].tolist() == [2, 0, 0, 0, 0, 3]
    assert a["transient"].tolist() == [False, False, False, False, True, False]
    # a narrow burst's sampled heights jitter by ~2 % without repeating: a cycle, not a torus
    jitter = 500.0 * (1 + 0.02 * torch.sin(math.pi * (math.sqrt(5) - 1) * torch.arange(n)))
    assert stab.attractor_class(["settling"], torch.tensor([False]), torch.tensor([1.0]),
                                [jitter], torch.zeros(1, 2))["cls"] == ["cycle"]
    assert stab.attractor_class(classes, stable, ratio, peaks)["cls"][1:3] == ["aperiodic"] * 2
    assert stab.attractor_class(classes, stable, ratio)["cls"] == \
        ["cycle", "async", "cycle", "async", "cycle", "cycle"]


# Bifurcation curves on a map: E1's (E, J) plane through f3det, at dt = 0.2
E1_PLANE = dict(dt=0.2, hazard="poisson_cloglog")


def _e1_plane(xy, device):
    from rdme.setups import SYSTEMS
    return SYSTEMS["E1"].plane_batch("f3det.E.J", xy, **E1_PLANE, device=device)


def test_the_hopf_curve_passes_the_sweep_hopfs_and_ends_at_bogdanov_takens():
    """ The closed-looking Hopf island of f3det.E.J, traced from the sweep's first Hopf at
    E = 15: it crosses E = 15 again at the sweep's second Hopf, and ends at a
    Bogdanov-Takens point (omega -> 0) both ways. """
    def along_J(v, device):
        v = torch.as_tensor(v, dtype=torch.float64).reshape(-1)
        return _e1_plane(torch.stack([torch.full_like(v, 15.0), v], -1), device)
    hopfs = []
    for v0 in (160.0, 340.0):
        m = stab._single(along_J, v0).fixed_points()[0]
        lead = stab.leading_root(stab.char_data(stab._single(along_J, v0 + 10.0), m))
        hopfs.append(stab.crossing(along_J, v0, lead["omega"], m))
    L, m_max = torch.tensor([40.0, 600.0], dtype=torch.float64), 0.2 / 4.0
    U = torch.tensor([15.0 / 40.0, hopfs[0]["value"] / 600.0, float(hopfs[0]["m"][0]) / m_max,
                      hopfs[0]["omega"] * 0.2], dtype=torch.float64)
    cv = stab.trace_curve(_e1_plane, "hopf", U, L, m_max, (0.0, 40.0, 0.0, 600.0))
    assert cv["ends"] == ["omega -> 0 (Bogdanov-Takens)"] * 2
    E, J = cv["xy"][:, 0], cv["xy"][:, 1]
    k = torch.nonzero((E[:-1] - 15.0) * (E[1:] - 15.0) < 0).flatten()
    crossings = [float(J[i] + (J[i + 1] - J[i]) * (15.0 - E[i]) / (E[i + 1] - E[i])) for i in k]
    assert ((cv["xy"] - torch.tensor([15.0, hopfs[0]["value"]])).norm(dim=-1).min()
            < 1e-6)                                       # the start, on the curve
    assert len(crossings) == 1                            # and one strict crossing besides
    assert crossings[0] == pytest.approx(hopfs[1]["value"], abs=0.5)   # linear between points


def test_the_fold_curve_separates_one_fixed_point_from_three():
    """ A fold point of f3det.E.J on the row J = 450, solved by Newton from the merging pair:
    just left of it the system has three fixed points, just right one (or the reverse). """
    def at(E):
        return _e1_plane(torch.tensor([[E, 450.0]], dtype=torch.float64), "cpu").select(0)
    roots = {E: at(E).fixed_points() for E in (12.0, 13.0)}
    assert sorted(len(r) for r in roots.values()) == [1, 3]
    three = roots[12.0] if len(roots[12.0]) == 3 else roots[13.0]
    lone = roots[13.0] if len(roots[12.0]) == 3 else roots[12.0]
    pair = three[(three - lone[0]).norm(dim=-1).argsort()[1:]]       # the two that vanish
    L, m_max = torch.tensor([40.0, 600.0], dtype=torch.float64), 0.2 / 4.0
    U = stab._seed(_e1_plane, "fold", torch.cat([torch.tensor([12.5 / 40.0, 450.0 / 600.0],
                   dtype=torch.float64), pair.mean(0) / m_max]), 0, L, m_max)
    E = float(U[0] * 40.0)
    assert 12.0 < E < 13.0
    assert sorted((len(at(E - 0.02).fixed_points()), len(at(E + 0.02).fixed_points()))) == [1, 3]


@pytest.mark.slow
def test_band_pairs_sharing_a_real_part_give_nan():
    """ E-I f5 at w(E→I) = 900, w(E→E) = 120 (r_E ~ 4 Hz) on the grid of the phase-map batch it
    sat in (Q = 2137, dt = 0.1): the top of its spectrum is two band pairs at mu = -0.0506,
    which never pass the count; leading_root raised (2026-12-22). """
    p = SYSTEMS["EI"].point("f5") | dict(w_EI=900.0, w_EE=120.0)
    mf = SYSTEMS["EI"].batch(**p, dt=0.1, hazard="poisson_cloglog", Q=2137).select(0)
    o = stab.leading_root(stab.char_data(mf, mf.fixed_points()[0]))
    assert math.isnan(o["mu"]) and o["shift"] > stab.MAX_SHIFT
