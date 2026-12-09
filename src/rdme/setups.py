""" The model points the scripts and tests share, per system: the models, the populations, a base
parameter set, and on top of it

  anchors  reference points, as overrides of base, with where they come from (`ref`)
  sweeps   one coordinate moving through an anchor, everything else held there; what was found
           along it (`note`) and its named values (`marks`)
  maps     two coordinates moving through an anchor, over the axes' ranges
  charts   coordinates other than the model's own parameters, for a sweep or a map that
           moves several parameters at once (a fixed ratio, a family of weight matrices)

Names are dotted paths built from that structure, never typed twice: an anchor `E15`, a
sweep `E15.J`, a map `E15.E.J`, a mark `E15.J.onset`. No part of a name holds a dot, and a
mark is one of REGIMES. Notes live with what they describe: the source on the anchor, the
bifurcations and the dt behaviour on the sweep, one line per mark (ratio to the bifurcation,
attractor, one key number). Longer measurements go to docs/.

A point, once a figure or a test depends on it, is frozen: retune by adding a name, not by
editing one. Tests that assert a number measured at a point keep their parameters inline.

Units: J and the weights physical (mV ms, not divided by dt), on the rate in 1/ms; nu0 in 1/ms
(Poisson reference rate), t_abs / tau_m / tau_s in ms, u_r, theta, E in mV, beta in 1/mV.
Only the model lives here; dt, the hazard, run lengths and tolerances are the scripts'. """

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

import torch

from rdme.mean_field import (
    RDMIsingModel,
    RDMIsingModelPoints,
    RDMWilsonCowan,
    RDMWilsonCowanPoints,
)
from rdme.spin_model import SpinIsingModel, SpinWilsonCowan

REGIMES = ("async", "onset", "cycle")


@dataclass(frozen=True)
class Axis:
    label: str
    lo: float                 # default range, for a map along this coordinate
    hi: float


@dataclass(frozen=True)
class Chart:
    """ Coordinates in place of some of the model's parameters. to_params maps a dict of
    coordinates, plus the parameters the chart leaves alone, to the model's keywords;
    from_params is its inverse. Both plain arithmetic, so a coordinate may be a float or a
    (B,) tensor. A point is in the chart when the round trip gives it back. """
    coords: tuple[str, ...]
    to_params: Callable[[dict], dict]
    from_params: Callable[[dict], dict]


@dataclass(frozen=True)
class Anchor:
    params: dict              # overrides of base
    ref: str                  # where it comes from, and what is published there


@dataclass(frozen=True)
class Mark:
    value: float              # of the sweep's coordinate
    note: str                 # ratio to the bifurcation, attractor, one key number


@dataclass(frozen=True)
class Sweep:
    at: str                   # the anchor everything else is taken from
    axis: str                 # the coordinate that moves
    lo: float
    hi: float
    n: int
    note: str = ""            # bifurcations along it, dt behaviour, script and date
    marks: dict[str, Mark] = field(default_factory=dict)
    chart: Chart | None = None    # None: the model's own parameters

    @property
    def name(self) -> str:
        return f"{self.at}.{self.axis}"

    def values(self) -> torch.Tensor:
        return torch.linspace(self.lo, self.hi, self.n)


@dataclass(frozen=True)
class Map:
    at: str
    axes: tuple[str, str]     # (x, y), over the System's Axis ranges
    note: str = ""
    chart: Chart | None = None

    @property
    def name(self) -> str:
        return ".".join((self.at,) + self.axes)


@dataclass(frozen=True)
class System:
    mf: type                  # mean-field model
    sm: type                  # spin network model
    batch: type               # mean-field model, one parameter point per batch element
    pops: tuple[str, ...]
    base: dict                # parameters every point starts from
    anchors: dict[str, Anchor]
    axes: dict[str, Axis]     # coordinates a sweep or a map may move
    sweeps: dict[str, Sweep]  # given as a sequence; keyed by name here
    maps: dict[str, Map]      # likewise

    def __post_init__(self):
        for kind in ("sweeps", "maps"):
            cuts = getattr(self, kind)
            cuts = cuts.values() if isinstance(cuts, dict) else cuts
            object.__setattr__(self, kind, {c.name: c for c in cuts})
        for a in self.anchors:
            assert "." not in a, f"anchor {a!r}: no dot inside a name"
        for c in [*self.sweeps.values(), *self.maps.values()]:
            free = (c.axis,) if isinstance(c, Sweep) else c.axes
            assert c.at in self.anchors, f"{c.name}: no anchor {c.at!r}"
            assert all(k in self.axes and "." not in k for k in free), f"{c.name}: axes {free}"
            assert c.chart is None or set(free) <= set(c.chart.coords), \
                f"{c.name}: {free} not coordinates of its chart"
        for s in self.sweeps.values():
            assert set(s.marks) <= set(REGIMES), f"{s.name}: marks {set(s.marks)} not in {REGIMES}"

    def names(self) -> list[str]:
        """ Every named point: the anchors, then the marks of every sweep. """
        return [*self.anchors,
                *(f"{s.name}.{m}" for s in self.sweeps.values() for m in s.marks)]

    def point(self, name: str) -> dict:
        """ The full parameter set of point `name`, an anchor or a mark. """
        if name in self.anchors:
            return dict(self.base, **self.anchors[name].params)
        cut, mark = name.rsplit(".", 1)
        s = self.sweeps[cut]
        return self.params(dict(self.coords(s.at, s.chart), **{s.axis: s.marks[mark].value}),
                           s.chart)

    def params(self, coords: dict, chart: Chart | None = None) -> dict:
        """ The model's parameters at `coords` of `chart`; values may be (B,) tensors. """
        return dict(coords) if chart is None else chart.to_params(coords)

    def coords(self, name: str, chart: Chart | None = None) -> dict:
        """ Point `name` in the coordinates of `chart`; a ValueError if it is not in it. """
        c = self._in_chart(self.point(name), chart)
        if c is None:
            raise ValueError(f"{name} is not in the chart {chart.coords}")
        return c

    def on_slice(self, at: str, free: Sequence[str],
                 chart: Chart | None = None) -> dict[str, dict]:
        """ The points on the slice through `at` along `free`, i.e. in `chart` and agreeing
        with `at` on every other coordinate of it: name -> coordinates. `at` itself included. """
        ref = self.coords(at, chart)
        out = {}
        for name in self.names():
            c = self._in_chart(self.point(name), chart)
            if c is not None and _same(c, ref, skip=free):
                out[name] = c
        return out

    @staticmethod
    def _in_chart(p: dict, chart: Chart | None) -> dict | None:
        if chart is None:
            return p
        c = chart.from_params(p)
        return c if _same(chart.to_params(c), p) else None


def _same(a: dict, b: dict, skip: Sequence[str] = ()) -> bool:
    return a.keys() == b.keys() and all(math.isclose(a[k], b[k], rel_tol=1e-9)
                                        for k in a if k not in skip)


# ── E1: single excitatory population ─────────────────────────────────────────

# Schwalger, Deger & Gerstner 2017, Fig. 3 neuron (E1): LIF with exponential escape noise,
# c = 10 Hz, Delta_u = 2 mV, u_th = 15 mV, tau_m = 20 ms, t_ref = 4 ms; reset to rest (u_r = 0)
# and exponential synapses of 3 ms (E) and 6 ms (I), Table 1. E1 uses tau_s = 1 ms instead: at
# 3 ms its low-rate Hopf is gone (the only one left is near 118 Hz, dt-sensitive, with cycles
# that reach the 250 Hz ceiling within ~8 % of J_H); at 1 ms the low-rate Hopf is back
E1 = System(
    mf=RDMIsingModel, sm=SpinIsingModel, batch=RDMIsingModelPoints, pops=("E",),
    base=dict(beta=0.5, theta=15.0, tau_m=20.0, u_r=0.0, tau_s=1.0, nu0=0.01, t_abs=4.0),
    anchors={
        "E15": Anchor(dict(J=0.0, E=15.0), ref="Schwalger 2017 Fig. 3, uncoupled: 6.6 Hz, CV 0.66"),
        "E30": Anchor(dict(J=0.0, E=30.0), ref="Schwalger 2017 Fig. 3, uncoupled: 37 Hz, CV 0.2"),
        "fig5_collapsed": Anchor(
            dict(beta=0.4, tau_s=3.0, J=-240.0, E=24.0),
            ref="EI fig5 collapsed onto one population: its neuron (Delta_u = 2.5 mV) with "
                "J = w(E→E) + w(I→E) = 960 - 1200, which is what both populations receive "
                "there since the neurons are identical and the rows equal"),
    },
    axes={"J": Axis("J (mV ms)", 0.0, 600.0),
          "E": Axis("E (mV)", 0.0, 40.0),
          "beta": Axis("β (1/mV)", 0.2, 1.0),
          "tau_s": Axis("τ_s (ms)", 0.5, 6.0),
          "tau_m": Axis("τ_m (ms)", 5.0, 40.0)},
    sweeps=(
        Sweep("E15", "J", 140.0, 500.0, 73,    # 0.48 .. 1.7 J_H
              note="Hopf at J_H = 294.45 (14.4 Hz, r 20.6 Hz; 296.79/294.45/293.19 at dt "
                   "0.2/0.1/0.05), unstable above; a single fixed point, no fold "
                   "(leading_growth bisection, poisson_cloglog, dt 0.1, 2026-12-02). The cycle "
                   "marks pass the dt rule of sigma_order.py at dt 0.2/0.1/0.05 (period order "
                   "in [0.5, 3], H_rev remainder within 5 % of r_mean ln 2); sigma is first "
                   "order in dt and moves ~7 % from dt 0.1 to 0.05 at onset and cycle.",
              marks={"async": Mark(147.23, "0.5 J_H: stable fixed point"),
                     "onset": Mark(350.0, "1.19 J_H: cycle, r max ~86 Hz"),
                     "cycle": Mark(400.0, "1.36 J_H: cycle, r max ~159 Hz")}),
        Sweep("E30", "J", 90.0, 330.0, 81,     # 0.46 .. 1.69 J_H; not yet run as a sweep
              note="Hopf at J_H = 195.73 (45.4 Hz, r 50.4 Hz; 207.04/195.73/190.76 at dt "
                   "0.2/0.1/0.05, dt-sensitive), unstable above; a single fixed point, no "
                   "fold (as E15.J). The cycle marks pass the dt rule of sigma_order.py, but "
                   "sigma is resolved worse than at E15: it moves ~31 % (onset) and ~24 % "
                   "(cycle) from dt 0.1 to 0.05.",
              marks={"async": Mark(97.87, "0.5 J_H: stable fixed point"),
                     "onset": Mark(230.0, "1.18 J_H: cycle, r max ~110 Hz"),
                     "cycle": Mark(260.0, "1.33 J_H: cycle, r max ~161 Hz")}),
    ),
    maps=(
        Map("E15", ("E", "J")),
    ),
)


# ── EI: excitatory and inhibitory populations ────────────────────────────────

# NAMING: w_XY is X onto Y -- RDMWilsonCowan / SpinWilsonCowan store [[w_EE, w_IE],
# [w_EI, w_II]] with rows = targets -- so every weight carries its arrow.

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
    anchors={
        "fig5": Anchor(
            dict(_FIG5),
            ref="Schwalger 2017 Fig. 5 as published. Identical neurons and equal rows: both "
                "populations get the same input, so the mean field collapses onto one "
                "population with J = 960 - 1200 = -240 (E1 fig5_collapsed)"),
    },
    axes={"w_EI": Axis("w(E→I) (mV ms)", 0.0, 1920.0),
          "w_EE": Axis("w(E→E) (mV ms)", 0.0, 1920.0)},
    sweeps=(
        Sweep("fig5", "w_EI", 700.0, 1100.0, 81,
              note="Two Hopfs on this cut with the 3/6 ms synapses (EI_bifurcations.py, "
                   "2026-12-02): J_H = 913.69 (19.25 Hz; r_E 19.78 / r_I 18.00 Hz; "
                   "913.72/913.69/913.67 at dt 0.2/0.1/0.05), unstable BELOW, and a second "
                   "near 291 (dt-sensitive), unstable above. The cycle grows continuously from "
                   "J_H (supercritical: the silent start and a start 1 % off the fixed point "
                   "agree), r_E max reaches the 1/t_abs = 250 Hz ceiling only near 0.77 J_H, "
                   "and every value from 912 down to 700 is dt-resolved (period, sigma, H_rev "
                   "at dt 0.2/0.1/0.05). No burst mark: the synaptic filter leaves no "
                   "unresolved bursts.",
              marks={"async": Mark(960.0, "1.051 J_H: Fig. 5 itself, stable fixed point "
                                          "(mu = -0.0211 /ms)"),
                     "onset": Mark(900.0, "0.985 J_H: small cycle, r_E max ~56 Hz"),
                     "cycle": Mark(850.0, "0.930 J_H: cycle, r_E max ~123 Hz")}),
    ),
    maps=(
        Map("fig5", ("w_EI", "w_EE")),
    ),
)

SYSTEMS = {"E1": E1, "EI": EI}
