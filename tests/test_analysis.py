""" The reporting helpers on signals with known answers: a limit cycle, a decaying oscillation
and a constant. """

import math

import pytest
import torch

import rdme.analysis as an

DT, T, PERIOD = 0.1, 3000.0, 25.0          # ms


def _traj(r_hz: torch.Tensor) -> dict:
    """ An entropy_trajectory dict whose rate is r_hz (Hz) and sigma is zero. """
    m = r_hz * DT * 1e-3
    return {"m_tot": m, "sigma_tot": torch.zeros_like(m)}


def _sine(decay_per_ms: float) -> torch.Tensor:
    t = torch.arange(int(T / DT), dtype=torch.float64) * DT
    return 40.0 + 10.0 * torch.exp(-decay_per_ms * t) * torch.sin(2 * math.pi * t / PERIOD)


def test_limit_cycle_counts_its_periods():
    o = an.rate_and_epr(_traj(_sine(0.0)), DT, 4.0, cycles=True)
    assert o["state"] == "cycle"
    assert o["amp_ratio"] == pytest.approx(1.0, abs=1e-3)
    assert o["n_cycles"] == int(T / PERIOD) - 1
    assert o["r_mean"] == pytest.approx(40.0, rel=1e-6)
    assert (o["r_min"], o["r_max"]) == (pytest.approx(30.0, rel=1e-4), pytest.approx(50.0, rel=1e-4))


def test_damped_sinusoid_is_settling_not_a_cycle():
    """ Ringing onto a fixed point crosses its mean every period, so cycle_window finds as many
    cycles as on a limit cycle; the amplitude ratio is what tells them apart. """
    gamma = 1e-3                                         # per ms: 0.05 of the amplitude per 2 periods
    o = an.rate_and_epr(_traj(_sine(gamma)), DT, 4.0, cycles=True)
    assert o["n_cycles"] > 100
    assert o["state"] == "settling"
    # first and last whole cycles sit ~ (n_cycles - 1) periods apart
    expect = math.exp(-gamma * PERIOD * (o["n_cycles"] - 1))
    assert o["amp_ratio"] == pytest.approx(expect, rel=0.02)



def test_constant_is_settled_and_saturation_uses_the_mean():
    r = torch.full((int(T / DT),), 40.0, dtype=torch.float64)
    o = an.rate_and_epr(_traj(r), DT, 4.0, cycles=True)
    assert (o["state"], o["n_cycles"], o["amp_ratio"]) == ("settled", 0, None)
    assert o["dead_frac"] == pytest.approx(40.0 * 4.0 * 1e-3)



@pytest.mark.parametrize("dt", [0.1])
def test_phase_profile_recovers_the_waveform(dt):
    """ A rate with a known period and a second signal locked to it: the profile is that
    signal's shape at each phase, whatever the step -- crossings interpolated between steps,
    so a period that is not a whole number of steps does not smear it. """
    period, n_bins = 22.37, 50
    t = torch.arange(int(T / dt), dtype=torch.float64) * dt + 0.3   # not starting at a crossing
    ph = (t / period) % 1.0
    r = 40.0 + 10.0 * torch.sin(2 * math.pi * ph)
    x = torch.cos(2 * math.pi * ph) ** 2
    prof = an.phase_profile(x, r, n_bins)
    centre = (torch.arange(n_bins, dtype=torch.float64) + 0.5) / n_bins
    expect = torch.cos(2 * math.pi * centre) ** 2
    assert not prof.isnan().any()
    assert (prof - expect).abs().max() < 0.07                 # a bin is 1/50 of a period wide
    assert float(prof.mean()) == pytest.approx(float(x.mean()), abs=5e-3)



def test_observed_order_and_richardson():
    """ A first-order sequence x(dt) = 1 + dt at dt = 0.4, 0.2, 0.1: order 1 and limit 1. A
    turning point and an order outside the band are refused, and richardson returns nan. """
    p, why = an.observed_order([1.4, 1.2, 1.1])
    assert why == "" and p == pytest.approx(1.0)
    assert an.richardson([1.4, 1.2, 1.1]) == pytest.approx((1.0, 1.0))
    assert an.richardson([1.4, 1.2, 1.1], p=2)[0] == pytest.approx(1.1 - 0.1 / 3)
    assert an.observed_order([1.4, 1.2, 1.3])[1] == "sign change"
    assert an.observed_order([1.4, 1.2, 1.1], p_range=(1.5, 3.0)) == (pytest.approx(1.0),
                                                                       "out of range")
    with pytest.warns(RuntimeWarning, match="refused"):
        assert math.isnan(an.richardson([1.4, 1.2, 1.3])[0])



def test_noisy_cycles_counts_the_cycles_not_the_noise():
    """ A 25 ms sine under noise that crosses the mean many times per cycle: the period hint
    gives the right count where the raw signal does not. """
    g = torch.Generator().manual_seed(0)
    r = 20.0 + 10.0 * torch.sin(2 * math.pi * torch.arange(30000) * DT / PERIOD)
    r = r + 2.0 * torch.randn(30000, generator=g, dtype=torch.float64)
    assert an.cycle_window(r)[2] > 1000                # 120 periods in the window
    _, per, n = an.noisy_cycles(r, DT, PERIOD)
    assert n == 118 and per == pytest.approx(PERIOD, rel=1e-2)


def test_cycle_summary_on_a_cycle_and_a_constant():
    """ A 25 ms sine (whole cycles, period 25) next to a constant (no cycles, whole window). """
    t = torch.arange(int(T / DT), dtype=torch.float64) * DT
    sine = 20.0 + 10.0 * torch.sin(2 * math.pi * t / PERIOD)
    r = torch.stack([sine, torch.full_like(sine, 7.0)])[..., None]       # (2, T, 1)
    out = an.cycle_summary(r, 2 * r, DT)
    assert out["n_cycles"].tolist()[1] == 0 and out["n_cycles"][0] > 100
    assert out["period"][0] == pytest.approx(PERIOD, rel=1e-3) and math.isnan(out["period"][1])
    assert out["r_mean"][:, 0].tolist() == pytest.approx([20.0, 7.0], abs=1e-2)
    assert out["sigma"][:, 0].tolist() == pytest.approx([40.0, 14.0], abs=2e-2)
    assert out["r_max"][0, 0] == pytest.approx(30.0, abs=1e-2)
    assert out["amp_ratio"][0] == pytest.approx(1.0, abs=1e-3) and math.isnan(out["amp_ratio"][1])


def test_cycle_peaks_refine_a_narrow_burst():
    """ A 1 ms burst every 50.03 ms, its phase drifting against the grid: the sampled maxima
    jitter by ~1e-3, the refined peaks by ~1e-5. One cycle per burst, its duration the period
    to a step, and a constant rate integrates to rate x duration. """
    t = torch.arange(0, 3000.0, DT, dtype=torch.float64)
    x = 10.0 + 50.0 * torch.exp(-((t % 50.03 - 25.0) / 1.0) ** 2)
    c = an.cycle_peaks(x, torch.full_like(x, 4.0), DT)
    assert len(c["peak"]) == 59
    assert float(c["peak"].std() / c["peak"].mean()) < 5e-5
    assert torch.allclose(c["dur"], torch.tensor(50.03, dtype=torch.float64), atol=DT)
    assert torch.allclose(c["ent"], 4.0 * c["dur"] / 1e3)
    assert len(an.cycle_peaks(torch.full_like(x, 3.0))["peak"]) == 0


def test_entropy_share():
    """ Even cycles give the top fraction itself; one cycle carrying it all gives 1; too few
    cycles give nan. """
    s = an.entropy_share([torch.ones(100), torch.cat([torch.full((1,), 5.0), torch.zeros(99)]),
                          torch.ones(5)])
    assert torch.allclose(s[:2], torch.tensor([0.1, 1.0], dtype=torch.float64))
    assert s[2].isnan()


def test_cycle_peaks_none_on_a_settled_signal():
    """ Rounding-level wiggles about a constant are not cycles. """
    x = 20.0 + 1e-13 * torch.sin(torch.arange(10000, dtype=torch.float64))
    c = an.cycle_peaks(x, torch.ones_like(x), DT)
    assert len(c["peak"]) == len(c["ent"]) == 0
