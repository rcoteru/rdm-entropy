""" Mean-field 1-D scans across the oscillatory transition, one sweep of rdme.setups at a time:
one parameter moved through a named point (E1 along J at E = 15 mV, E-I along w(E→I) through
Schwalger 2017 Fig. 5, say). Mean field only (the spins were checked against it at the presets,
see standalone.py).

Per value of the cut, at one dt (exploration, not a converged number: no dt check): the rate
(mean, and its range over the cycle) and the entropy production per population and for the
aggregate, averaged over whole cycles of r_E, and the attractor class. On the same cut, without
simulating: every fixed point, its leading growth rate mu, and the bifurcations
(stability.scan_cut, find_bifurcations).

Values next to the Hopf point relax too slowly to reach their attractor within the run: they
are classed by stability.resolve_settling, and hatched on the rate and sigma rows, whose
numbers there are averages over a transient. """

import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.colors import LogNorm

import rdme.analysis as an
import rdme.helpers as hlp
import rdme.plots as rp
import rdme.stability as stab
from rdme.setups import SYSTEMS as SETUPS

# ── Parameters ────────────────────────────────────────────────────────────────

# The systems, their points and their sweeps are rdme.setups. A sweep moves one coordinate
# through an anchor, everything else fixed there; every point on its line is marked.
SYSTEM, SWEEP = "EI", "fig5.w_EI"    # "E1", "E15.J" | "E1", "E30.J" | "EI", "fig5.w_EI"

hazard  = "poisson_cloglog"
IC      = "silent"
TOL     = 1e-2              # age-grid truncation

# numerical parameters
dt      = 0.1               # ms
T_EQUI, T_MEAS = 5000.0, 2000.0   # ms; a long equilibration, since next to the Hopf point
                                  # values relax over seconds (stability.resolve_settling)
T_SHOW  = 200.0             # ms of r_E kept per value, for the image
BIF_TOL = 0.01              # bisection of each bifurcation, in the cut's units
DEVICE  = "cuda" if torch.cuda.is_available() else "cpu"

run_sim   = True
run_plot  = True
show      = False   # open the figures at the end; they are saved either way
overwrite = False   # the hash covers every parameter, so this is only for a change to the CODE


# ── Paths, dicts & switches ──────────────────────────────────────────────────

ROOT = Path(__file__).parents[1]
FIG  = Path(__file__).parent / "figures" / Path(__file__).stem / f"{SYSTEM}-{SWEEP}"

SETUP  = SETUPS[SYSTEM]
CUT    = SETUP.sweeps[SWEEP]
VALUES = CUT.values()
FIXED  = {k: v for k, v in SETUP.coords(CUT.at, CUT.chart).items() if k != CUT.axis}
POPS   = SETUP.pops
# the points on the cut and inside its range, name: value
PRESETS = {n: c[CUT.axis] for n, c in SETUP.on_slice(CUT.at, (CUT.axis,), CUT.chart).items()
           if CUT.lo <= c[CUT.axis] <= CUT.hi}


def model_kw() -> dict:
    return dict(FIXED, dt=dt, hazard=hazard)


def build(v, device, **kw):
    """ The cut's batch at the values v, for stability.scan_cut. """
    return SETUP.batch(**SETUP.params(dict(FIXED, **{CUT.axis: v}), CUT.chart), dt=dt,
                       hazard=hazard, device=device, **kw)


def cache(tag: str) -> Path:
    key = dict(model_kw(), axis=CUT.axis, values=VALUES, tol=TOL)
    key |= (dict(ic=IC, t_equi=T_EQUI, t_meas=T_MEAS, t_show=T_SHOW) if tag == "sim"
            else dict(bif_tol=BIF_TOL))    # the fixed points do not depend on the run
    return hlp.cache_path(Path(__file__).stem, key, tag=f"{SYSTEM}-{SWEEP}-{tag}",
                          root=ROOT / "cache")


# ── Simulation ────────────────────────────────────────────────────────────────

if run_sim:
    M = len(POPS)
    path = cache("sim")
    if overwrite or not path.exists():
        print(f"{SYSTEM} {SWEEP}: {len(VALUES)} mean fields at dt={dt:g} on {DEVICE}.")
        t0 = time.time()
        mf = build(VALUES, DEVICE, ic=IC, tol=TOL)
        mf.trajectory(T=hlp.n_steps(T_EQUI, dt, name="T_EQUI"), pb=False)
        tr = mf.entropy_trajectory(T=hlp.n_steps(T_MEAS, dt, name="T_MEAS"), pb=False)
        hz = lambda x, x_tot: (torch.cat([x, x_tot[..., None]], -1) if M > 1 else x) / dt * 1e3
        r, s = hz(tr["m"], tr["m_tot"]), hz(tr["sigma"], tr["sigma_tot"])   # (B, T, P)
        out = an.cycle_summary(r, s, dt)
        out |= {"values": VALUES, "Q": mf.Q,
                "attractor": stab.classify_attractor(r[..., :M]),
                "r_show": r[:, -hlp.n_steps(T_SHOW, dt, name="T_SHOW"):, 0].float()}
        hlp.save_atomic(out, path)
        print(f"  Q = {mf.Q}, {time.time() - t0:.1f} s. Saved to {path}.")

    path = cache("fp")
    if overwrite or not path.exists():
        print(f"{SYSTEM} {SWEEP}: fixed points and bifurcations.")
        t0 = time.time()
        scan = stab.scan_cut(build, VALUES.tolist(), device=DEVICE)
        bifs = stab.find_bifurcations(scan, build, tol=BIF_TOL)
        hlp.save_atomic({"scan": scan, "bifs": bifs}, path)
        print(f"  {time.time() - t0:.1f} s. Saved to {path}.")


# ── Analysis & Plot ───────────────────────────────────────────────────────────

CLASS_COLORS = {"async": "0.85", "cycle": "#cfe8cf", "settling": "#fbeec1"}


def shade(ax, x, classes):
    """ The attractor class as background spans, one per run of equal class. """
    edges = np.concatenate([[x[0]], (x[1:] + x[:-1]) / 2, [x[-1]]])
    i = 0
    while i < len(classes):
        j = i
        while j + 1 < len(classes) and classes[j + 1] == classes[i]:
            j += 1
        ax.axvspan(edges[i], edges[j + 1], color=CLASS_COLORS[classes[i]], lw=0, zorder=0)
        i = j + 1


if run_plot:
    label = SETUP.axes[CUT.axis].label
    pops = POPS + (("tot",) if len(POPS) > 1 else ())
    ref = torch.load(cache("sim"), weights_only=False)
    fp = torch.load(cache("fp"), weights_only=False)
    x = VALUES.numpy()
    stable = torch.tensor([bool((s["mu"] < 0).any()) for s in fp["scan"]])
    classes = stab.resolve_settling(ref["attractor"], stable, ref["amp_ratio"])
    edges = np.concatenate([[x[0]], (x[1:] + x[:-1]) / 2, [x[-1]]])

    print(f"\n=== {SYSTEM} {SWEEP}: bifurcations")
    for b in fp["bifs"]:
        extra = (f"unstable {b['side']}, {b['freq_hz']:.2f} Hz" if b["kind"] != "saddle-node"
                 else f"{b['counts'][0]} -> {b['counts'][1]} fixed points")
        print(f"  {CUT.axis} = {b['value']:.3f}: {b['kind']}, {extra}")

    fig, axs = plt.subplots(4, 1, sharex=True, figsize=(10, 12),
                            gridspec_kw=dict(height_ratios=[1.2, 1, 1, 0.8]))
    fig.suptitle(f"{SYSTEM}: mean field along {label} through {CUT.at}  ·  {hazard}, "
                 f"dt = {dt:g} ms, {IC} start, T_equi {T_EQUI:g} + T_meas {T_MEAS:g} ms",
                 fontsize=9)

    # r_E over the last T_SHOW ms, against the cut
    ax = axs[0]
    img = ref["r_show"].numpy().T
    ax.imshow(np.clip(img, 0.1, None), aspect="auto", origin="lower", cmap="magma",
              norm=LogNorm(vmin=0.1, vmax=max(1.0, float(img.max()))),
              extent=(x[0], x[-1], 0, T_SHOW))
    ax.set_ylabel(f"last {T_SHOW:g} ms")
    ax.set_title(f"r_{POPS[0]} (Hz, log colour)", fontsize=9)

    # rate: mean and range over the cycle
    ax = axs[1]
    for j, p in enumerate(pops):
        col = rp.POP_COLORS[p]
        ax.fill_between(x, ref["r_min"][:, j], ref["r_max"][:, j], color=col, alpha=0.15,
                        lw=0)
        ax.plot(x, ref["r_mean"][:, j], color=col, lw=1.8, label=f"r̄_{p}")
    ax.axhline(1e3 / FIXED["t_abs"], color="k", lw=0.8, ls=":", label="1/t_abs")
    ax.set_yscale("log")
    ax.set_ylabel("r (Hz): mean, band = min..max")

    # entropy production
    ax = axs[2]
    for j, p in enumerate(pops):
        ax.plot(x, ref["sigma"][:, j], color=rp.POP_COLORS[p], lw=1.8, label=f"σ_{p}")
    ax.set_yscale("symlog", linthresh=0.1)
    ax.set_ylabel("σ (nats / neuron / s)")

    # fixed points: leading growth rate
    ax = axs[3]
    for s in fp["scan"]:
        for mu in s["mu"]:
            ax.plot(s["value"], float(mu), ".", color="k" if mu < 0 else "C3", ms=4)
    ax.axhline(0, color="k", lw=0.8)
    ax.set_ylabel("μ of each fixed point (1/ms)")
    ax.set_xlabel(label)

    for ax in axs[1:]:
        shade(ax, x, classes)
        ax.grid(alpha=0.3)
    for ax in axs[1:3]:
        for i, a in enumerate(ref["attractor"]):
            if a == "settling":
                ax.axvspan(edges[i], edges[i + 1], fill=False, hatch="////", edgecolor="0.5",
                           lw=0, zorder=0.5)
    for ax in axs:
        for b in fp["bifs"]:
            ax.axvline(b["value"], color="k", ls="--", lw=1)
        for v in set(PRESETS.values()):
            ax.axvline(v, color="0.3", ls=":", lw=0.8)
    for b in fp["bifs"]:
        axs[3].annotate(f"{b['kind']} {b['value']:.1f}", (b["value"], 0), fontsize=7,
                        xytext=(3, 6), textcoords="offset points")
    for v in set(PRESETS.values()):     # points sharing a value share a label
        pn = " = ".join(n for n, u in PRESETS.items() if u == v)
        axs[0].annotate(pn, (v, T_SHOW), fontsize=7, rotation=90, va="top", ha="right",
                        color="w", xytext=(-2, -3), textcoords="offset points")
    handles = [plt.Rectangle((0, 0), 1, 1, color=v) for v in CLASS_COLORS.values()]
    handles.append(plt.Rectangle((0, 0), 1, 1, fill=False, hatch="////", edgecolor="0.5"))
    axs[3].legend(handles, list(CLASS_COLORS) + ["transient"], fontsize=7, loc="lower right",
                  title="attractor", title_fontsize=7)
    for ax in axs[1:3]:
        ax.legend(fontsize=7, ncol=2)
    fig.tight_layout()

    rp.save({"sweep": fig}, dir=FIG, stamp=False)
    if show:
        plt.show()
