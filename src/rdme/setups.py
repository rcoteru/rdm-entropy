""" The model points the scripts and tests share, per system: the models, the populations, a base
parameter set, and on top of it

  anchors  reference points, as overrides of base
  sweeps   one coordinate moving through an anchor, everything else held there, with its
           named values (`marks`)
  maps     two coordinates moving through an anchor, over the axes' ranges
  charts   coordinates other than the model's own parameters, for a sweep or a map that
           moves several parameters at once (a fixed ratio, a family of weight matrices)

Names are dotted paths built from that structure, never typed twice: an anchor `f3det`, a
sweep `f3det.J`, a map `f3det.E.J`, a mark `f3det.J.onset`. No part of a name holds a dot, and a
mark is one of REGIMES. Notes are comments, and live with what they describe: the source
above the anchor; the bifurcations, the dt behaviour, the script and the date above the
sweep; one line per mark, `# <ratio> J_H: <attractor>, <one key number>`. Longer
measurements go to docs/.

A point, once a figure or a test depends on it, is frozen: retune by adding a name, not by
editing one. Tests that assert a number measured at a point keep their parameters inline.

Units: J and the weights physical (mV ms, not divided by dt), on the rate in 1/ms; nu0 in 1/ms
(Poisson reference rate), t_abs / tau_m / tau_s in ms, u_r, theta, E in mV, beta in 1/mV.
Only the model lives here; dt, the hazard, run lengths and tolerances are the scripts'. """

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace

import torch

from rdme.mean_field import RDMNetwork
from rdme.spin_model import SpinModel

REGIMES = ("async", "onset", "cycle", "bistable", "burst", "escape", "beating")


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
class Sweep:
    at: str                   # the anchor everything else is taken from
    axis: str                 # the coordinate that moves
    lo: float
    hi: float
    n: int
    marks: dict[str, float] = field(default_factory=dict)   # regime: value of `axis`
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
    chart: Chart | None = None
    ranges: tuple[tuple[float, float], tuple[float, float]] | None = None  # in place of those
    label: str = ""           # names a map with its own ranges apart from the full one

    @property
    def name(self) -> str:
        return ".".join((self.at,) + self.axes + ((self.label,) if self.label else ()))


@dataclass(frozen=True)
class System:
    mf: Callable[..., RDMNetwork]     # mean-field model
    sm: Callable[..., SpinModel]      # spin network model
    batch: Callable[..., RDMNetwork]  # mean-field model, one parameter point per batch element
    pops: tuple[str, ...]
    base: dict                # parameters every point starts from
    anchors: dict[str, dict]  # name: overrides of base
    axes: dict[str, Axis]     # coordinates a sweep or a map may move
    sweeps: dict[str, Sweep]  # keyed by their own names: build with by_name
    maps: dict[str, Map]

    def __post_init__(self):
        for c in [*self.sweeps.values(), *self.maps.values()]:
            assert self.sweeps.get(c.name) is c or self.maps.get(c.name) is c, \
                f"{c.name}: keyed under another name"
        for a in self.anchors:
            assert "." not in a, f"anchor {a!r}: no dot inside a name"
        for c in [*self.sweeps.values(), *self.maps.values()]:
            free = (c.axis,) if isinstance(c, Sweep) else c.axes
            assert c.at in self.anchors, f"{c.name}: no anchor {c.at!r}"
            assert all(k in self.axes and "." not in k for k in free), f"{c.name}: axes {free}"
            assert isinstance(c, Sweep) or "." not in c.label, f"{c.name}: no dot in a label"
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
            return dict(self.base, **self.anchors[name])
        cut, mark = name.rsplit(".", 1)
        s = self.sweeps[cut]
        return self.params(dict(self.coords(s.at, s.chart), **{s.axis: s.marks[mark]}),
                           s.chart)

    def params(self, coords: dict, chart: Chart | None = None) -> dict:
        """ The model's parameters at `coords` of `chart`; values may be (B,) tensors. """
        return dict(coords) if chart is None else chart.to_params(coords)

    def coords(self, name: str, chart: Chart | None = None) -> dict:
        """ Point `name` in the coordinates of `chart`; a ValueError if it is not in it. """
        p = self.point(name)
        if chart is None:
            return p
        c = self._in_chart(p, chart)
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

    def map_axes(self, name: str) -> tuple[Axis, Axis]:
        """ The x and y Axis of map `name`: the System's, with the map's own ranges if it has
        them. """
        c = self.maps[name]
        ax = [self.axes[k] for k in c.axes]
        if c.ranges is not None:
            ax = [replace(a, lo=lo, hi=hi) for a, (lo, hi) in zip(ax, c.ranges)]
        return ax[0], ax[1]

    def cut_points(self, name: str, n_grid: int | None = None) -> torch.Tensor:
        """ The points of sweep or map `name`, as cut_batch takes them: the sweep's values, or
        the n_grid**2 flat cell indices of the map. """
        if name in self.sweeps:
            return self.sweeps[name].values().double()
        return torch.arange(n_grid ** 2, dtype=torch.float64)

    def cut_batch(self, name: str, points: torch.Tensor, n_grid: int | None = None,
                  **kw) -> RDMNetwork:
        """ The mean-field batch at `points` of sweep or map `name`: values of the swept
        coordinate (any, not only the sweep's own), or flat cell indices of the map's n_grid x
        n_grid grid over its axes' ranges, y-major (cell k is (x[k % n_grid], y[k // n_grid])).
        Everything else is the anchor's; kw go to batch (dt, hazard, device, ...). """
        if name in self.sweeps:
            c = self.sweeps[name]
            free = {c.axis: points}
        else:
            c = self.maps[name]
            xs, ys = (torch.linspace(a.lo, a.hi, n_grid) for a in self.map_axes(name))
            Y, X = torch.meshgrid(ys, xs, indexing="ij")
            i = torch.as_tensor(points).long().cpu()
            return self.plane_batch(name, torch.stack([X.flatten()[i], Y.flatten()[i]], -1), **kw)
        return self.batch(**self.params(self.coords(c.at, c.chart) | free, c.chart), **kw)

    def plane_batch(self, name: str, xy: torch.Tensor, **kw) -> RDMNetwork:
        """ The mean-field batch at any points xy (B, 2) of map `name`'s plane, (x, y) in its
        axes' units, on or off its grid; everything else is the anchor's. kw as cut_batch. """
        c = self.maps[name]
        xy = torch.as_tensor(xy).reshape(-1, 2)
        free = {c.axes[0]: xy[:, 0], c.axes[1]: xy[:, 1]}
        return self.batch(**self.params(self.coords(c.at, c.chart) | free, c.chart), **kw)

    @staticmethod
    def _in_chart(p: dict, chart: Chart | None) -> dict | None:
        if chart is None:
            return p
        c = chart.from_params(p)
        return c if _same(chart.to_params(c), p) else None


def by_name[C: (Sweep, Map)](*cuts: C) -> dict[str, C]:
    """ Sweeps or maps keyed by their names. """
    return {c.name: c for c in cuts}


def _same(a: dict, b: dict, skip: Sequence[str] = ()) -> bool:
    return a.keys() == b.keys() and all(math.isclose(a[k], b[k], rel_tol=1e-9)
                                        for k in a if k not in skip)


# ── The models of the systems ────────────────────────────────────────────────
#
# One system takes scalars and builds an unbatched network; the *Points factories build a
# batch, one parameter point per element. For an outer product over some parameters, pass
# the columns of flatten_param_grid with its grid_shape and axes. J and every w are in
# physical units: pass J, never J/dt.

def RDMIsingModel(J: float, E: float, beta: float, theta: float, tau_m: float,
                  *, u_r: float = 0.0, tau_s: float = 3.0, dt: float, hazard: str,
                  nu0: float = 1.0, t_abs: float = 1.0, Q: int | None = None,
                  tol: float = 1e-2, ic: str = "silent", age_max: float = 25.0,
                  device: str = 'cpu', dtype: torch.dtype = torch.float64) -> RDMNetwork:
    """ One single-population (M=1) network. tau_s defaults to the excitatory 3 ms. """
    return RDMNetwork(M=1, w=torch.tensor([[J]], dtype=dtype), N=[1000], E=[E], beta=[beta], theta=[theta],
                      tau_m=[tau_m], u_r=[u_r], tau_s=[tau_s],
                      dt=dt, nu0=nu0, hazard=hazard, t_abs=[t_abs], Q=Q, tol=tol,
                      ic=ic, age_max=age_max, device=device, dtype=dtype)


def RDMIsingModelPoints(J, E, beta, theta, tau_m, *, u_r=0.0, tau_s=3.0,
                        dt: float, hazard: str, nu0: float = 1.0,
                        t_abs: float | torch.Tensor = 1.0,
                        Q: int | None = None, tol: float = 1e-2,
                        ic: str = "silent", age_max: float = 25.0,
                        grid_shape=None, grid_axes=None,
                        device: str = 'cpu', dtype: torch.dtype = torch.float64) -> RDMNetwork:
    """ A batch of single-population (M=1) networks, one parameter point per batch element:
    B is the length of the longest parameter, the rest are scalars or of that length. Outputs
    keep the flat (B,) batch axis unless grid_shape/grid_axes are given, which are passed
    straight through (see flatten_param_grid). t_abs, u_r and tau_s may vary like the rest. """
    flat = _point_columns("RDMIsingModelPoints",
                          {"J": J, "E": E, "beta": beta, "theta": theta, "tau_m": tau_m,
                           "u_r": u_r, "tau_s": tau_s, "t_abs": t_abs}, device, dtype)
    col = lambda k: flat[k].unsqueeze(-1)                         # (B, 1)
    return RDMNetwork(
        M=1, w=flat["J"].reshape(-1, 1, 1), N=[1000], E=col("E"), beta=col("beta"),
        theta=col("theta"), tau_m=col("tau_m"), u_r=col("u_r"), tau_s=col("tau_s"),
        dt=dt, nu0=nu0, hazard=hazard, t_abs=col("t_abs"), Q=Q, tol=tol,
        ic=ic, age_max=age_max, grid_shape=grid_shape, grid_axes=grid_axes, device=device,
        dtype=dtype)


def RDMWilsonCowan(E_ratio: float, w_EE: float, w_EI: float, w_IE: float, w_II: float,
                   E_exc: float, E_inh: float, beta_E: float, beta_I: float,
                   theta_E: float, theta_I: float, tau_m_E: float, tau_m_I: float,
                   *, u_r_E: float = 0.0, u_r_I: float = 0.0,
                   tau_s_E: float = 3.0, tau_s_I: float = 6.0,
                   dt: float, hazard: str, nu0: float = 1.0, t_abs: float = 1.0,
                   Q: int | None = None, tol: float = 1e-2,
                   ic: str = "silent", age_max: float = 25.0,
                   device: str = 'cpu', dtype: torch.dtype = torch.float64) -> RDMNetwork:
    """ One Wilson-Cowan-like two-population (M=2, order [E, I]) network. t_abs is the dead
    time of both populations; build an RDMNetwork directly to give them different ones.
    tau_s_X is the synaptic time constant of population X's OUTGOING synapses. """
    N_E = int(E_ratio * 1000)
    # row = target, column = source, matching w^{ab} ("from b onto a")
    w = torch.tensor([[w_EE, w_IE],
                      [w_EI, w_II]], dtype=dtype)
    return RDMNetwork(M=2, w=w, N=[N_E, 1000 - N_E], E=[E_exc, E_inh], beta=[beta_E, beta_I],
                      theta=[theta_E, theta_I], tau_m=[tau_m_E, tau_m_I],
                      u_r=[u_r_E, u_r_I], tau_s=[tau_s_E, tau_s_I],
                      dt=dt, nu0=nu0, hazard=hazard, t_abs=[t_abs, t_abs], Q=Q, tol=tol,
                      ic=ic, age_max=age_max, device=device, dtype=dtype)


_WC_NAMES = ["w_EE", "w_EI", "w_IE", "w_II", "E_exc", "E_inh", "beta_E", "beta_I",
             "theta_E", "theta_I", "tau_m_E", "tau_m_I"]


def RDMWilsonCowanPoints(E_ratio, w_EE, w_EI, w_IE, w_II, E_exc, E_inh, beta_E, beta_I,
                         theta_E, theta_I, tau_m_E, tau_m_I, *,
                         u_r_E=0.0, u_r_I=0.0, tau_s_E=3.0, tau_s_I=6.0, dt: float, hazard: str,
                         nu0: float = 1.0, t_abs: float | torch.Tensor = 1.0,
                         Q: int | None = None,
                         tol: float = 1e-2, ic: str = "silent", age_max: float = 25.0,
                         grid_shape=None, grid_axes=None,
                         device: str = 'cpu', dtype: torch.dtype = torch.float64) -> RDMNetwork:
    """ A batch of two-population (M=2, order [E, I]) networks, one parameter point per
    batch element, so a search axis may drive several parameters at once (a loop gain g with
    w_EI = g*rho and w_IE = -g/rho): the caller reparametrises and passes the resulting
    columns. E_ratio is structural (it sets the population sizes) and stays a scalar.

    Every parameter may be a scalar or a 1D tensor; scalars and length-1 tensors broadcast
    against the longest, and B is that length. Mismatched lengths are an error rather than a
    broadcast. grid_shape/grid_axes are passed straight through: only the caller knows which
    search axes the flat batch came from (see flatten_param_grid). """
    vals = dict(zip(_WC_NAMES, [w_EE, w_EI, w_IE, w_II, E_exc, E_inh, beta_E, beta_I,
                                theta_E, theta_I, tau_m_E, tau_m_I])) | {
        "u_r_E": u_r_E, "u_r_I": u_r_I, "tau_s_E": tau_s_E, "tau_s_I": tau_s_I, "t_abs": t_abs}
    flat = _point_columns("RDMWilsonCowanPoints", vals, device, dtype)
    N_E = int(E_ratio * 1000)
    # transposed as in RDMWilsonCowan: row = target, column = source
    w = torch.stack([
        torch.stack([flat["w_EE"], flat["w_IE"]], dim=-1),
        torch.stack([flat["w_EI"], flat["w_II"]], dim=-1),
    ], dim=1)   # (B, 2, 2)
    two = lambda a, b: torch.stack([flat[a], flat[b]], dim=-1)     # (B, 2)
    return RDMNetwork(
        M=2, w=w, N=[N_E, 1000 - N_E],
        E=two("E_exc", "E_inh"), beta=two("beta_E", "beta_I"),
        theta=two("theta_E", "theta_I"), tau_m=two("tau_m_E", "tau_m_I"),
        u_r=two("u_r_E", "u_r_I"), tau_s=two("tau_s_E", "tau_s_I"),
        dt=dt, nu0=nu0, hazard=hazard, t_abs=two("t_abs", "t_abs"), Q=Q, tol=tol,
        ic=ic, age_max=age_max, grid_shape=grid_shape, grid_axes=grid_axes, device=device,
        dtype=w.dtype)


def _point_columns(who: str, vals: dict, device, dtype) -> dict[str, torch.Tensor]:
    """ The *Points factories' columns: every value a (B,) tensor, scalars and length-1
    tensors broadcast against the longest; any other length is an error. """
    cols = {k: torch.as_tensor(v, dtype=dtype, device=device).reshape(-1)
            for k, v in vals.items()}
    lengths = {k: v.numel() for k, v in cols.items()}
    B = max(lengths.values())
    bad = {k: n for k, n in lengths.items() if n not in (1, B)}
    if bad:
        raise ValueError(f"{who}: every parameter must have length 1 or B={B}, got {bad}. "
                         f"Pass one value per batch element, or a scalar to hold it fixed.")
    return {k: (v.expand(B) if v.numel() == 1 else v) for k, v in cols.items()}



def SpinIsingModel(N: int, J: float, E: float, beta: float, theta: float,
               tau_m: float, *, u_r: float = 0.0, tau_s: float = 3.0,
               dt: float, hazard: str, nu0: float = 1.0,
               t_abs: float = 1.0,
               device: str = "cpu", ic: str = "silent", age_max: float = 25.0,
               tol: float = 1e-2, Q: int | None = None,
               B: int | None = None) -> SpinModel:
    
    """ Construct an Ising SpinModel. J is in physical units: pass J, never J/dt -- the
    same convention as the mean field, stated in equations.compute_total_input. B gives a
    batch of B independent replicas (seeds) of the same network; None gives one. tau_s
    defaults to the excitatory 3 ms. """

    M = 1
    Nm = torch.tensor([N], device=device)
    w = torch.full((M,M), J, device=device, dtype=torch.float32)
    E_vec = torch.full((M,), E, device=device, dtype=torch.float32)
    beta_vec = torch.full((M,), beta, device=device, dtype=torch.float32)
    theta_vec = torch.full((M,), theta, device=device, dtype=torch.float32)
    tau_m_vec = torch.full((M,), tau_m, device=device, dtype=torch.float32)
    u_r_vec = torch.full((M,), u_r, device=device, dtype=torch.float32)
    tau_s_vec = torch.full((M,), tau_s, device=device, dtype=torch.float32)

    return _spin_start(ic, Nm=Nm, w=w, E=E_vec, beta=beta_vec, theta=theta_vec,
                       tau_m=tau_m_vec, u_r=u_r_vec, tau_s=tau_s_vec, dt=dt, nu0=nu0,
                       hazard=hazard, t_abs=t_abs, age_max=age_max, tol=tol, Q=Q, B=B)


def SpinWilsonCowan(
        N: int, 
        E_ratio: float,
        w_EE: float,
        w_EI: float,
        w_IE: float,
        w_II: float,
        E_exc: float,
        E_inh: float,
        beta_E: float,
        beta_I: float,
        theta_E: float,
        theta_I: float,
        tau_m_E: float,
        tau_m_I: float,
        *, u_r_E: float = 0.0, u_r_I: float = 0.0,
        tau_s_E: float = 3.0, tau_s_I: float = 6.0,
        dt: float, hazard: str, nu0: float = 1.0,
        t_abs: float = 1.0,
        device: str = "cpu", ic: str = "silent", age_max: float = 25.0,
        tol: float = 1e-2, Q: int | None = None,
        B: int | None = None
        ) -> SpinModel:
    
    """ Construct a Wilson-Cowan SpinModel. Weights are in physical units: pass w_EE, never
    w_EE/dt -- the same convention as the mean field, in equations.compute_total_input. B gives
    a batch of B independent replicas (seeds) of the same network; None gives one. tau_s_X is
    the synaptic time constant of population X's outgoing synapses. """

    # split on E_ratio directly, as RDMWilsonCowan does: going through (1 - E_ratio)
    # rounds the wrong way for ratios with no exact binary form (1 - 0.8 = 0.19999...,
    # so N=4000 lands on 3201/799 instead of 3200/800)
    N_E = int(E_ratio * N)
    N_I = N - N_E
    Nm = torch.tensor([N_E, N_I], device=device)
    # w_XY is source-first (X -> Y); the stored matrix is target-first (row = target)
    w = torch.tensor([[w_EE, w_IE], [w_EI, w_II]], device=device, dtype=torch.float32)
    E_vec = torch.tensor([E_exc, E_inh], device=device, dtype=torch.float32)
    beta_vec = torch.tensor([beta_E, beta_I], device=device, dtype=torch.float32)
    theta_vec = torch.tensor([theta_E, theta_I], device=device, dtype=torch.float32)
    tau_m_vec = torch.tensor([tau_m_E, tau_m_I], device=device, dtype=torch.float32)
    u_r_vec = torch.tensor([u_r_E, u_r_I], device=device, dtype=torch.float32)
    tau_s_vec = torch.tensor([tau_s_E, tau_s_I], device=device, dtype=torch.float32)

    return _spin_start(ic, Nm=Nm, w=w, E=E_vec, beta=beta_vec, theta=theta_vec,
                       tau_m=tau_m_vec, u_r=u_r_vec, tau_s=tau_s_vec, dt=dt, nu0=nu0,
                       hazard=hazard, t_abs=t_abs, age_max=age_max, tol=tol, Q=Q, B=B)


def _spin_start(ic: str, *, age_max: float, **kw) -> SpinModel:
    """ SpinModel.silent_start or random_start (eq.INITIAL_CONDITIONS). """
    if ic == "random":
        return SpinModel.random_start(**kw, age_max=age_max)
    if ic == "silent":
        return SpinModel.silent_start(**kw)
    raise ValueError(f"Unknown initial condition '{ic}'")


# ── E1: single excitatory population ─────────────────────────────────────────

# Schwalger, Deger & Gerstner 2017, Fig. 3 neuron (E1): LIF with exponential escape noise,
# c = 10 Hz, Delta_u = 2 mV, u_th = 15 mV, tau_m = 20 ms, t_ref = 4 ms; reset to rest (u_r = 0)
# and exponential synapses of 3 ms (E) and 6 ms (I), Table 1. At beta = 0.5 the low-rate Hopf
# along J is gone (the only one left is near 118 Hz, dt-sensitive, with cycles that reach the
# 250 Hz ceiling within ~8 % of J_H). It is back with less escape noise (f3det)
E1 = System(
    mf=RDMIsingModel, sm=SpinIsingModel, batch=RDMIsingModelPoints, pops=("E",),
    base=dict(beta=0.5, theta=15.0, tau_m=20.0, u_r=0.0, tau_s=3.0, nu0=0.01, t_abs=4.0),
    anchors={
        # Schwalger 2017 Fig. 3, uncoupled: 6.6 Hz / CV 0.66 at E = 15 mV
        "f3": dict(J=0.0, E=15.0),
        # f3 with half its escape noise, Delta_u = 1 mV
        "f3det": dict(J=0.0, E=15.0, beta=1.0),
        # in the ~2 r* mode of f3.beta.J (2026-12-09): only the ~170 Hz pair unstable (mu =
        # +0.0048 /ms; the ~72 Hz pair -0.005), a period-6 ms cycle at r* = 87 Hz that a silent
        # start reaches only after seconds. Not resolved in dt: sigma 1.6/9.1/15 at dt
        # 0.2/0.1/0.05; for mean field against spins at one dt. standalone.py, N = 2e4, dt =
        # 0.1, 10 s from silent: r 85.83/85.84 Hz, sigma 9.112/9.120, period 5.968/5.967 ms
        # (mean field / spins) (2026-12-10)
        "f3fast": dict(J=500.0, E=15.0, beta=1.6),
        # between f3det and f3fast, where the f3.beta.J bistable band is widest (J ~360-470
        # at dt = 0.05) and the J line passes the Hopf-Hopf point (~1.15-1.2, 590) (2026-12-23)
        "f3mid": dict(J=400.0, E=15.0, beta=1.3),
        # f3det coupled at f3det.J.cycle (1.35 J_H), the point the two timescales move
        # through: tau_s is idle at J = 0
        "f3osc": dict(J=215.0, E=15.0, beta=1.0),
        # f3osc at tau_s = 4 ms, where a tau_m line crosses all three branches of the
        # f3osc.tau_s.tau_m Hopf curve (f3osc's tau_s = 3 grazes its waist)
        "f3osc4": dict(J=215.0, E=15.0, beta=1.0, tau_s=4.0),
    },
    axes={"J": Axis("J (mV ms)", 0.0, 900.0),
          "E": Axis("E (mV)", 0.0, 40.0),
          "beta": Axis("β (1/mV)", 0.02, 2.0),
          "tau_s": Axis("τ_s (ms)", 0.5, 8.0),
          "tau_m": Axis("τ_m (ms)", 5.0, 45.0)},
    sweeps=by_name(
        # J through f3det. Two Hopfs (scan_cut, dt = 0.1, 2026-12-09): J_H = 159.59 (11.2 Hz;
        # 160.46/159.59/159.17 at dt 0.2/0.1/0.05), unstable above, supercritical (silent start
        # and a start 0.1 % off the fixed point reach the same cycle, its amplitude growing
        # from zero); and 347.83 (32.1 Hz; 336.52/347.83/354.21, dt-sensitive), unstable
        # below, subcritical (the cycle coexists with the stable fixed point up to J ~353). Weakly unstable in between, mu <= 0.011 /ms. The onset and cycle marks pass
        # the dt rule (then sigma_order.py, now dt_convergence.py) at dt 0.2/0.1/0.05 (period
        # order in [0.5, 3], H_rev remainder within 5 % of r_mean ln 2); sigma is first order
        # in dt (p 0.96, 0.97) and moves ~4 % from dt = 0.1 to 0.05 (2026-12-09).
        # dt_convergence.py to dt = 1/32: the
        # cycle's sigma limit 15.70 (cloglog) / 15.84 (logit, not yet first order), r, r_max
        # and period limits agree to < 1e-3. N_convergence.py at dt = 0.1: async converges as
        # 1/N; at the cycle the spins sit +0.34 % in r and +0.55 % in sigma above the mean
        # field from N ~3e3 to 1e5, not shrinking with N (z = 4.8 at 1e5) (2026-12-10).
        # Range 0 .. 5.6 J_H, the map's J axis; the marks and convergence notes above were
        # measured on 70 .. 450
        Sweep("f3det", "J", 0.0, 900.0, 601,
              marks={"async": 79.79,     # 0.5 J_H: stable fixed point
                     "onset": 190.0,     # 1.19 J_H: cycle, r max ~50 Hz, sigma ~5.3
                     "cycle": 215.0}),   # 1.35 J_H: cycle, r max ~76 Hz, sigma ~15
        # J through f3fast (beta = 1.6): across the top of the f3.beta.J Hopf tongue, the
        # bistable band above it and into the high-rate ~2 r* region, which is not resolved
        # in dt (see f3fast). scan_cut, dt = 0.1: J_H = 358.64 (42.4 Hz), unstable below;
        # 449.16 (145 Hz), unstable above; a second pair unstable from ~553 (n_unstable 2 ->
        # 4, ~194 Hz), which find_bifurcations does not report. Silent starts: a large burst
        # cycle up to ~473 (past the stable stretch: bistable), then the fast ~6.3 ms cycle,
        # beating at ~12 ms above ~553. dt = 0.1 only (sweep.py, 2026-12-11), on 300 .. 600; since
        # widened to the map's J axis
        Sweep("f3fast", "J", 0.0, 900.0, 751,
              marks={"cycle": 330.0,     # 0.92 J_H: burst cycle, fixed point unstable (32 Hz)
                     "bistable": 400.0,  # 1.12 J_H: burst cycle, fixed point stable
                     "burst": 465.0,     # 1.30 J_H: burst cycle, the ~150 Hz pair unstable
                     "escape": 474.0,    # 1.32 J_H: near the fixed point, mu ~0.003 /ms
                     "beating": 580.0}),  # 1.62 J_H: beating, period ~12 ms, two pairs
        # J through f3mid, for continuation.py: the bistable band at its widest
        Sweep("f3mid", "J", 0.0, 900.0, 601),
        # tau_m through f3osc4, the map's tau_m axis. Hopf points from the map's curve (dt =
        # 0.1, 2026-12-21): tau_m 7.16 (~105 Hz), 15.28 (~35 Hz) and 29.26 (~11.5 Hz), cycles
        # below the first and between the other two. On the map's column, sigma grows about
        # linearly with distance past 15.28 and 29.26 (supercritical?), but reaches ~1 within
        # 0.16 ms of 7.16 (subcritical?). Below tau_m ~6 the peak rate passes 1/t_abs
        Sweep("f3osc4", "tau_m", 5.0, 45.0, 401),
    ),
    maps=by_name(
        # A closed low-rate Hopf island, E ~12.5-21 mV, J ~110-440 (widest at E ~15-20), the
        # f3det.J line crossing it at 160-348; a high-rate unstable region above the diagonal
        # from (E 25, J 600) to (E 40, J 390), the dt-sensitive ~2 r* mode; folds (the
        # fixed-point count changes) at E <~ 13, J >~ 350. sigma <= 64 nats/s. dt = 0.1 only
        # (phase_map.py, 2026-12-09). J axis to 900 (2026-12-21): a coarse scan_cut finds the
        # high-rate region closing over every E >= 12.5 by J ~700 and staying unstable to 2400,
        # so 900 shows its whole lower edge
        Map("f3det", ("E", "J")),
        # Hopf tongue from beta ~0.7 (J ~250-300), J ~85-350 at beta = 2; none at beta = 0.5
        # for J <= 600. Above it a bistable band (silent starts reach cycles where the fixed
        # point is stable) up to a second unstable region, J >~ 450 at beta >~ 1.2, ~100 Hz.
        # Along J = 350 (a beta sweep, since dropped): the top edge is a subcritical Hopf at
        # beta = 1.078 (33.8 Hz), a large cycle coexisting with the stable fixed point down to
        # beta ~0.97 (silent start vs nudged fixed point, 7 s runs); period-1 cycles, no period
        # doubling (burst peaks, 4 s); bursts resolved at dt = 0.1 up to beta ~2-3 (FWHM 0.8
        # ms at 2), hence the beta range. Along J = 500 the high-rate region is a Hopf of a
        # ~2 r* mode (~160 Hz, beta ~1.34), not resolved in dt: it moves to 1.28 at dt = 0.05,
        # cycle sigma ~1.6/9.1/15 at dt 0.2/0.1/0.05, and the attractor reached from silent at
        # beta = 1.9 changes with dt. dt = 0.1 only (phase_map.py, sweep.py, 2026-12-09)
        # J to 750 for the production map (2026-12-22)
        Map("f3", ("beta", "J"), ranges=((0.02, 2.0), (0.0, 750.0))),
        # Where the two Hopf curves meet (~1.15-1.2, 590 at dt = 0.05); the production maps
        # have single chaotic cells at (1.27, 600) at dt = 0.1 and (1.168, 592.5) at 0.05.
        # The upper boundaries move with dt here, so dt 0.05 and 0.025 (2026-12-23)
        Map("f3", ("beta", "J"), ranges=((1.0, 1.5), (520.0, 660.0)), label="hh"),
        # The two timescales. A coarse scan_cut (dt = 0.1, 2026-12-21): one fixed point
        # everywhere (tau_s does not move it; r* 142 Hz at tau_m 5 down to 8 Hz at 40), unstable
        # for tau_s below ~3-6 ms over tau_m ~10-35, the f3det point (3, 20) ~2 ms inside;
        # at tau_m <~ 10 (r* >~ 70 Hz) a second unstable region reaching tau_s ~16 at tau_m 5,
        # with a second pair at tau_s 0.5, likely the dt-sensitive ~2 r* mode
        Map("f3osc", ("tau_s", "tau_m")),
    ),
)


# ── EI: excitatory and inhibitory populations ────────────────────────────────

# NAMING: w_XY is X onto Y -- RDMWilsonCowan / SpinWilsonCowan store [[w_EE, w_IE],
# [w_EI, w_II]] with rows = targets -- so every weight carries its arrow.

# Fig. 5 neuron, identical for E and I: the Fig. 3 one but Delta_u = 2.5 mV (beta = 0.4 /mV)
EI = System(
    mf=RDMWilsonCowan, sm=SpinWilsonCowan, batch=RDMWilsonCowanPoints, pops=("E", "I"),
    base=dict(beta_E=0.4, beta_I=0.4, theta_E=15.0, theta_I=15.0,
              tau_m_E=20.0, tau_m_I=20.0, u_r_E=0.0, u_r_I=0.0,
              tau_s_E=3.0, tau_s_I=6.0, nu0=0.01, t_abs=4.0,
              E_ratio=0.8),   # excitatory fraction; in the mean field it only weights the aggregates
    anchors={
        # Schwalger 2017 Fig. 5 as published. Identical neurons and equal rows: both
        # populations get the same input, so the mean field collapses onto one population
        # with J = 960 - 1200 = -240: E1 with beta = 0.4, tau_s = 3, J = -240, E = 24
        "f5": dict(w_EE=960.0,     # E→E
                   w_EI=960.0,     # E→I
                   w_IE=-1200.0,   # I→E
                   w_II=-1200.0,   # I→I
                   E_exc=24.0, E_inh=24.0),
        # the Hopf-Hopf point of f5.w_EI.w_EE (dt = 0.1, 2026-12-22): one Hopf curve crossing
        # itself, pairs at 24.875 and 19.935 Hz (ratio 0.801), w_EE to +-0.5 by crossings on
        # rows 5 apart. Up-right of it, between its two branches, both pairs are unstable and
        # the attractor is chaotic: largest Lyapunov exponent +4.5 to +6.4 /s at dt = 0.1 and
        # 0.05 around (1500, 1350)
        "f5hh": dict(w_EE=1264.7, w_EI=1311.6, w_IE=-1200.0, w_II=-1200.0,
                     E_exc=24.0, E_inh=24.0),
        # inside that wedge, mid-way along the strongest chaotic stretch of w_EI at
        # w_EE = 1340 (1490-1504, lambda 5-6 /s; sweep f5chaos.w_EI at dt = 0.1, 2026-12-22):
        # P1 to 1443, then tori, chaos and periodic windows, P2 from 1527.5; windows of 7 (with
        # its doubling, 14) at 1487-1489.5 and of 8 (16) at 1504.5-1505
        "f5chaos": dict(w_EE=1340.0, w_EI=1497.0, w_IE=-1200.0, w_II=-1200.0,
                        E_exc=24.0, E_inh=24.0),
    },
    axes={"w_EI": Axis("w(E→I) (mV ms)", 0.0, 1920.0),
          "w_EE": Axis("w(E→E) (mV ms)", 0.0, 1920.0)},
    sweeps=by_name(
        # w(E→I) through Fig. 5. With the 3/6 ms synapses the mean field has two Hopfs on this
        # cut (EI_bifurcations.py, 2026-12-02): J_H = 913.69 (19.25 Hz; r_E 19.78 / r_I
        # 18.00 Hz; 913.72/913.69/913.67 at dt 0.2/0.1/0.05), unstable BELOW, and a second
        # near 291 (dt-sensitive), unstable above. The cycle grows continuously from J_H
        # (supercritical: the silent start and a start 1 % off the fixed point agree), r_E max
        # reaches the 1/t_abs = 250 Hz ceiling only near 0.77 J_H, and every value from 912
        # down to 700 is dt-resolved (period, sigma, H_rev at dt 0.2/0.1/0.05). No burst mark:
        # the synaptic filter leaves no unresolved bursts.
        # Range 0 .. 1920, the map's w(E→I) axis; the notes above were measured on 700 .. 1100
        Sweep("f5", "w_EI", 0.0, 1920.0, 1201,
              marks={"async": 960.0,     # 1.051 J_H: Fig. 5 itself, stable (mu = -0.0211 /ms)
                     "onset": 900.0,     # 0.985 J_H: small cycle, r_E max ~56 Hz
                     "cycle": 850.0}),   # 0.930 J_H: cycle, r_E max ~123 Hz
        # w(E→I) at w(E→E) = 1340, across the chaotic wedge: P1, tori, chaos, P2 (f5chaos)
        Sweep("f5chaos", "w_EI", 1400.0, 1560.0, 321),
    ),
    maps=by_name(
        Map("f5", ("w_EI", "w_EE")),
        # the chaotic wedge up-right of the Hopf-Hopf point f5hh
        Map("f5", ("w_EI", "w_EE"), ranges=((1230.0, 1560.0), (1180.0, 1480.0)), label="hh"),
        # the wedge itself, tori and chaos, from the hh map (dt = 0.1, 2026-12-22)
        Map("f5", ("w_EI", "w_EE"), ranges=((1330.0, 1560.0), (1250.0, 1420.0)), label="wedge"),
    ),
)

SYSTEMS = {"E1": E1, "EI": EI}
