""" The model points the scripts and tests share, per system: the models, the populations, a base
parameter set, and named points as overrides of it, so what sets a point apart is what it lists.

A point, once a figure or a test depends on it, is frozen: retune by adding a name, not by
editing one. Tests that assert a number measured at a point keep their parameters inline.

Units: J and the weights physical (mV ms, not divided by dt), on the rate in 1/ms; nu0 in 1/ms
(Poisson reference rate), t_abs / tau_m / tau_s in ms, u_r, theta, E in mV, beta in 1/mV.
Only the model lives here; dt, the hazard, run lengths and tolerances are the scripts'. """

import math
from collections.abc import Sequence
from dataclasses import dataclass

import torch

from rdme.mean_field import (
    RDMIsingModel,
    RDMIsingModelPoints,
    RDMWilsonCowan,
    RDMWilsonCowanPoints,
)
from rdme.spin_model import SpinIsingModel, SpinWilsonCowan


@dataclass(frozen=True)
class Axis:
    label: str
    lo: float                 # default range, for a map along this parameter
    hi: float


@dataclass(frozen=True)
class Sweep:
    axis: str                 # the parameter that moves
    at: str                   # the point everything else is taken from
    lo: float
    hi: float
    n: int

    def values(self) -> torch.Tensor:
        return torch.linspace(self.lo, self.hi, self.n)


@dataclass(frozen=True)
class System:
    mf: type                  # mean-field model
    sm: type                  # spin network model
    batch: type               # mean-field model, one parameter point per batch element
    pops: tuple[str, ...]
    base: dict                # parameters every point starts from
    points: dict[str, dict]   # name: overrides of base
    axes: dict[str, Axis]     # parameters a map or a sweep may move
    sweeps: dict[str, Sweep]

    def point(self, name: str) -> dict:
        """ The full parameter set of point `name`. """
        return dict(self.base, **self.points[name])

    def on_slice(self, at: str, free: Sequence[str]) -> dict[str, dict]:
        """ The points on the slice through `at` along `free`, i.e. agreeing with it on every
        other parameter: name -> full parameter set. `at` itself included. """
        ref = self.point(at)
        out = {}
        for name in self.points:
            p = self.point(name)
            if p.keys() == ref.keys() and all(math.isclose(p[k], ref[k], rel_tol=1e-9)
                                              for k in p if k not in free):
                out[name] = p
        return out


# ── E1: single excitatory population ─────────────────────────────────────────

# Schwalger, Deger & Gerstner 2017, Fig. 3 neuron (E1): LIF with exponential escape noise,
# c = 10 Hz, Delta_u = 2 mV, u_th = 15 mV, tau_m = 20 ms, t_ref = 4 ms; reset to rest (u_r = 0)
# and exponential synapses of 3 ms (E) and 6 ms (I), Table 1. E1 uses tau_s = 1 ms instead: at
# 3 ms its low-rate Hopf is gone (the only one left is near 118 Hz, dt-sensitive, with cycles
# that reach the 250 Hz ceiling within ~8 % of J_H); at 1 ms the low-rate Hopf is back
E1 = System(
    mf=RDMIsingModel, sm=SpinIsingModel, batch=RDMIsingModelPoints, pops=("E",),
    base=dict(beta=0.5, theta=15.0, tau_m=20.0, u_r=0.0, tau_s=1.0, nu0=0.01, t_abs=4.0),
    points={
        # the original S1 point, on a neuron of its own
        "default": dict(J=15.0, E=0.0, beta=6.0, theta=0.5,
                        tau_m=15.0, u_r=-15.0, tau_s=3.0,
                        nu0=1.0, t_abs=1.0),
        # Schwalger 2017 Fig. 3: uncoupled; paper reports 6.6 Hz / CV 0.66 at E = 15 mV and
        # 37 Hz / CV 0.2 at E = 30 mV
        "fig3-E15": dict(J=0.0, E=15.0),
        "fig3-E30": dict(J=0.0, E=30.0),
        # Only J and E change. J is set from the mean field's Hopf point J_H (bisection on
        # leading_growth, poisson_cloglog, dt = 0.1, 2026-12-02), unstable above; a single fixed
        # point, no fold. The cycle points pass the dt rule of EI_sigma_order.py at dt
        # 0.2/0.1/0.05 (period order in [0.5, 3], H_rev remainder within 5 % of r_mean ln 2);
        # sigma is first order in dt.
        # E = 15 mV: J_H = 294.45 (14.4 Hz, r 20.6 Hz; 296.79/294.45/293.19 at dt 0.2/0.1/0.05).
        # sigma moves ~7 % from dt = 0.1 to 0.05 at onset and cycle
        "E1-15-async": dict(J=147.23, E=15.0),   # 0.5 J_H, stable fixed point
        "E1-15-onset": dict(J=350.0, E=15.0),    # 1.19 J_H: cycle, r max ~86 Hz
        "E1-15-cycle": dict(J=400.0, E=15.0),    # 1.36 J_H: cycle, r max ~159 Hz
        # E = 30 mV: J_H = 195.73 (45.4 Hz, r 50.4 Hz; 207.04/195.73/190.76, dt-sensitive).
        # sigma is resolved worse here: it moves ~31 % (onset) and ~24 % (cycle) from 0.1 to 0.05
        "E1-30-async": dict(J=97.87, E=30.0),    # 0.5 J_H, stable fixed point
        "E1-30-onset": dict(J=230.0, E=30.0),    # 1.18 J_H: cycle, r max ~110 Hz
        "E1-30-cycle": dict(J=260.0, E=30.0),    # 1.33 J_H: cycle, r max ~161 Hz
        # E-I "EI-fig5" collapsed onto one population: its neuron (Delta_u = 2.5 mV) with
        # J = w(E→E) + w(I→E) = 960 - 1200, which is what both populations receive there since
        # the neurons are identical and the rows equal
        "I1-fig5-collapsed": dict(beta=0.4, tau_s=3.0, J=-240.0, E=24.0),
    },
    axes={"J": Axis("J (mV ms)", 0.0, 600.0),
          "E": Axis("E (mV)", 0.0, 40.0),
          "beta": Axis("β (1/mV)", 0.2, 1.0),
          "tau_s": Axis("τ_s (ms)", 0.5, 6.0),
          "tau_m": Axis("τ_m (ms)", 5.0, 40.0)},
    sweeps={
        # J at E = 15 mV; J_H = 294.45 (dt = 0.1); 0.48 .. 1.7 J_H
        "J-E15": Sweep("J", at="E1-15-cycle", lo=140.0, hi=500.0, n=73),
    },
)


# ── EI: excitatory and inhibitory populations ────────────────────────────────

# NAMING: w_XY is X onto Y -- RDMWilsonCowan / SpinWilsonCowan store [[w_EE, w_IE],
# [w_EI, w_II]] with rows = targets -- so every weight carries its arrow.

# Schwalger 2017 Fig. 5 as published. Identical neurons and equal rows: both populations get
# the same input, so the mean field collapses onto one population with J = 960 - 1200 = -240
# (E1 "I1-fig5-collapsed")
_FIG5 = dict(w_EE=960.0,     # E→E
             w_EI=960.0,     # E→I
             w_IE=-1200.0,   # I→E
             w_II=-1200.0,   # I→I
             E_exc=24.0, E_inh=24.0)

# Fig. 5 neuron, identical for E and I: the Fig. 3 one but Delta_u = 2.5 mV (beta = 0.4 /mV)
EI = System(
    mf=RDMWilsonCowan, sm=SpinWilsonCowan, batch=RDMWilsonCowanPoints, pops=("E", "I"),
    base=dict(beta_E=0.4, beta_I=0.4, theta_E=15.0, theta_I=15.0,
              tau_m_E=20.0, tau_m_I=20.0, u_r_E=0.0, u_r_I=0.0,
              tau_s_E=3.0, tau_s_I=6.0, nu0=0.01, t_abs=4.0,
              E_ratio=0.8),   # excitatory fraction; in the mean field it only weights the aggregates
    points={
        "EI-fig5": dict(_FIG5),
        # the async preset is Fig. 5 itself: w(E→I) = 960 = 1.051 J_H, stable (mu = -0.0211 /ms)
        "EI-async": dict(_FIG5),
        # Presets along w(E→I) through Fig. 5; everything else as published. With the 3/6 ms
        # synapses the mean field has two Hopfs on this cut (EI_bifurcations.py, 2026-12-02):
        # J_H = 913.69 (19.25 Hz; r_E 19.78 / r_I 18.00 Hz; 913.72/913.69/913.67 at dt
        # 0.2/0.1/0.05), unstable BELOW, and a second near 291 (dt-sensitive), unstable above.
        # The cycle grows continuously from J_H (supercritical: the silent start and a start 1 %
        # off the fixed point agree), r_E max reaches the 1/t_abs = 250 Hz ceiling only near
        # 0.77 J_H, and every point from 912 down to 700 is dt-resolved (period, sigma, H_rev at
        # dt 0.2/0.1/0.05). No burst preset: the synaptic filter leaves no unresolved bursts.
        "EI-onset": dict(_FIG5, w_EI=900.0),   # 0.985 J_H: small cycle, r_E max ~56 Hz
        "EI-cycle": dict(_FIG5, w_EI=850.0),   # 0.930 J_H: cycle, r_E max ~123 Hz
    },
    axes={"w_EI": Axis("w(E→I) (mV ms)", 0.0, 1920.0),
          "w_EE": Axis("w(E→E) (mV ms)", 0.0, 1920.0)},
    sweeps={
        # w(E→I) through Fig. 5; J_H = 913.69; the Fig. 5 point itself at 960
        "w_EI-fig5": Sweep("w_EI", at="EI-fig5", lo=700.0, hi=1100.0, n=81),
    },
)

SYSTEMS = {"E1": E1, "EI": EI}
