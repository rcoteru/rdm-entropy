""" Mean-field 1-D scans across the oscillatory transition, one sweep of rdme.setups at a time:
one parameter moved through a named point (E1 along J at E = 15 mV, E-I along w(E→I) through
Schwalger 2017 Fig. 5, say). Mean field only (the spins were checked against it at the presets,
see standalone.py).

Per value of the cut, at one dt (exploration, not a converged number: no dt check): the rate
(mean, and its range over the cycle) and the entropy production per population and for the
aggregate, averaged over whole cycles of r_E, and the attractor class. On the same batches, no
run needed: every fixed point and its leading eigenvalue (stability.scan_cut), and, once
every tile is in, the bifurcations between them (stability.find_bifurcations, seconds).

Values next to the Hopf point relax too slowly to reach their attractor within the run: they
are classed by stability.resolve_settling, and hatched on the rate and sigma rows, whose
numbers there are averages over a transient.

--ic picks the start, the same at every value unless said: silent or random (the model's);
fp, each value's own highest fixed point with its rate 1 % up, to tell its basin from the
silent start's; from:<value>, the state a silent start reaches at that value of the cut after
t_equi, at every value, to follow that attractor along the cut. Each start has its own cache
file (ic is a setting) and its own figure folder.

    uv run scripts/sweep.py run --sweep f3det.J
    uv run scripts/sweep.py plot --sweep f3det.J

(rdme.runs.cli: `list` for the names, `-h` per subcommand for the options.) """

from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.colors import LogNorm

import rdme.analysis as an
import rdme.equations as eq
import rdme.stability as stab
from rdme.runs import chunks, cli, io
from rdme.setups import SYSTEMS as SETUPS

# ── Defaults ──────────────────────────────────────────────────────────────────

# The systems, their points and their sweeps are rdme.setups. A sweep moves one coordinate
# through an anchor, everything else fixed there; every point on its line is marked.
DEFAULTS = dict(
    system="E1", sweep="f3det.J",  # "E1", "f3det.J" | "EI", "f5.w_EI"
    hazard="poisson_cloglog",
    ic="silent",
    tol=1e-2,                   # age-grid truncation
    dt=0.1,                     # ms
    t_equi=10000.0,             # ms; f3fast sits on its unstable fixed point until ~5 s from
                                # the silent start, and reaches its cycle at ~6.5 s
                                # (2026-12-11); next to the Hopf values relax slower
                                # still (stability.resolve_settling)
    t_meas=2000.0,              # ms; sigma is averaged over whole cycles
    t_show=200.0,               # ms of r_E kept per value, for the image
    tile=512,                   # values per unit; a batch shares one age grid, so a tile
                                # smaller than the sweep changes the numbers slightly
    device="cuda" if torch.cuda.is_available() else "cpu",
)
show = False   # open the figures at the end; they are saved either way
FP_NUDGE = 0.01   # --ic fp: the fixed point's overlaps scaled by 1 + FP_NUDGE


def ic_arg(v: str) -> str:
    if v.startswith("from:"):
        float(v.removeprefix("from:"))          # a ValueError is argparse's error message
    elif v not in (*eq.INITIAL_CONDITIONS, "fp"):
        raise ValueError(v)
    return v


def options(p):
    p.add_argument("--ic", type=ic_arg, default=DEFAULTS["ic"],
                   help="silent | random | fp | from:<value of the cut>")


def figs_sub(s) -> str:
    """ The figure folder: the silent start's keeps the plain name. """
    return f"{s.system}-{s.sweep}" + ("" if s.ic == "silent" else f"-{s.ic.replace(':', '')}")


# ── The cut ───────────────────────────────────────────────────────────────────

def cut(s) -> SimpleNamespace:
    """ The sweep's geometry: its axis, the coordinates fixed along it, and the points on it. """
    setup = SETUPS[s.system]
    sw = setup.sweeps[s.sweep]
    return SimpleNamespace(
        setup=setup, sw=sw, label=setup.axes[sw.axis].label,
        fixed={k: v for k, v in setup.coords(sw.at, sw.chart).items() if k != sw.axis},
        # the points on the sweep and inside its range, name: value
        presets={n: c[sw.axis] for n, c in setup.on_slice(sw.at, (sw.axis,), sw.chart).items()
                 if sw.lo <= c[sw.axis] <= sw.hi})


def build(s):
    """ The sweep's batch at values v, as the runs build it, for stability.scan_cut and
    find_bifurcations. """
    return lambda v, device: SETUPS[s.system].cut_batch(s.sweep, v, dt=s.dt, hazard=s.hazard,
                                                        device=device, tol=s.tol)


def units(s) -> list[range]:
    return chunks.tiles(len(SETUPS[s.system].cut_points(s.sweep)), s.tile)


# ── Simulation ────────────────────────────────────────────────────────────────

def compute(s, idx: range) -> dict:
    """ One tile: the run at each value, and its fixed points. """
    setup = SETUPS[s.system]
    values = setup.cut_points(s.sweep)[idx.start:idx.stop]
    mf = setup.cut_batch(s.sweep, values, dt=s.dt, hazard=s.hazard, device=s.device,
                         ic=s.ic if s.ic in eq.INITIAL_CONDITIONS else "silent", tol=s.tol)
    scan = stab.scan_cut(build(s), values.tolist(), device=s.device, leading=True)
    if s.ic == "fp":
        mf.set_state(torch.stack([sc["m"][-1] for sc in scan]) * (1 + FP_NUDGE))
    elif s.ic.startswith("from:"):
        ref = setup.cut_batch(s.sweep, torch.tensor([float(s.ic.removeprefix("from:"))]),
                              dt=s.dt, hazard=s.hazard, device=s.device, tol=s.tol, Q=mf.Q)
        ref.trajectory(T=eq.n_steps(s.t_equi, s.dt, name="t_equi"), pb=False)
        for k in ("p", "S", "z", "m"):
            setattr(mf, k, getattr(ref, k).expand_as(getattr(mf, k)).clone())
    mf.trajectory(T=eq.n_steps(s.t_equi, s.dt, name="t_equi"), pb=False)
    tr = mf.entropy_trajectory(T=eq.n_steps(s.t_meas, s.dt, name="t_meas"), pb=False)
    r, sg = an.per_second(tr, s.dt)                                     # (B, T, P)
    out = an.cycle_summary(r, sg, s.dt)
    out["attractor"] = stab.classify_attractor(r[..., :len(setup.pops)])
    out["scan"] = scan
    out |= {"values": values, "Q": torch.full((len(values),), mf.Q),
            "r_show": r[:, -eq.n_steps(s.t_show, s.dt, name="t_show"):, 0].float()}
    print(f"  values {idx.start}..{idx.stop - 1}: Q = {mf.Q}", flush=True)
    return out


def post(s, data: dict) -> dict:
    """ The bifurcations, which need the whole cut. """
    return data | {"bifs": stab.find_bifurcations(data["scan"], build(s))}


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


def plot(s, d: dict) -> None:
    g = cut(s)
    CUT, FIXED, PRESETS, POPS, T_SHOW = g.sw, g.fixed, g.presets, g.setup.pops, s.t_show
    label = g.label
    pops = POPS + (("tot",) if len(POPS) > 1 else ())
    print(f"\n=== {s.system} {s.sweep}: fixed-point counts {sorted({len(x['m']) for x in d['scan']})}"
          ", bifurcations")
    for b in d["bifs"]:
        if b["kind"] == "saddle-node":
            extra = f"{b['counts'][0]} -> {b['counts'][1]} fixed points"
        else:
            rates = " ".join(f"r_{p} {float(r):.3f}" for p, r in zip(POPS, b["r"]))
            extra = (f"unstable {b['side']}; {b['freq_hz']:.3f} Hz "
                     f"(period {1e3 / max(b['freq_hz'], 1e-12):.3f} ms); {rates} Hz")
        print(f"  {CUT.axis} = {b['value']:.4f} in [{b['lo']:g}, {b['hi']:g}]: {b['kind']}, {extra}")
    x = d["values"].numpy()
    stable = torch.tensor([bool((sc["n_unstable"] == 0).any()) for sc in d["scan"]])
    classes = stab.resolve_settling(d["attractor"], stable, d["amp_ratio"])
    edges = np.concatenate([[x[0]], (x[1:] + x[:-1]) / 2, [x[-1]]])

    fig, axs = plt.subplots(4, 1, sharex=True, figsize=(10, 12),
                            gridspec_kw=dict(height_ratios=[1.2, 1, 1, 0.8]))
    fig.suptitle(f"{s.system}: mean field along {label} through {CUT.at}  ·  {s.hazard}, "
                 f"dt = {s.dt:g} ms, {s.ic} start, T_equi {s.t_equi:g} + T_meas {s.t_meas:g} ms",
                 fontsize=9)

    # r_E over the last T_SHOW ms, against the cut
    ax = axs[0]
    img = d["r_show"].numpy().T
    ax.imshow(np.clip(img, 0.1, None), aspect="auto", origin="lower", cmap="magma",
              norm=LogNorm(vmin=0.1, vmax=max(1.0, float(img.max()))),
              extent=(x[0], x[-1], 0, T_SHOW))
    ax.set_ylabel(f"last {T_SHOW:g} ms")
    ax.set_title(f"r_{POPS[0]} (Hz, log colour)", fontsize=9)

    # rate: mean and range over the cycle
    ax = axs[1]
    for j, p in enumerate(pops):
        col = io.POP_COLORS[p]
        ax.fill_between(x, d["r_min"][:, j], d["r_max"][:, j], color=col, alpha=0.15,
                        lw=0)
        ax.plot(x, d["r_mean"][:, j], color=col, lw=1.8, label=f"r̄_{p}")
    ax.axhline(1e3 / FIXED["t_abs"], color="k", lw=0.8, ls=":", label="1/t_abs")
    ax.set_yscale("log")
    ax.set_ylabel("r (Hz): mean, band = min..max")

    # entropy production
    ax = axs[2]
    for j, p in enumerate(pops):
        ax.plot(x, d["sigma"][:, j], color=io.POP_COLORS[p], lw=1.8, label=f"σ_{p}")
    ax.set_yscale("symlog", linthresh=0.1)
    ax.set_ylabel("σ (nats / neuron / s)")

    # fixed points: leading eigenvalue's growth rate
    ax = axs[3]
    for sc in d["scan"]:
        for mu in sc["mu"]:
            ax.plot(sc["value"], float(mu), ".", color="k" if mu < 0 else "C3", ms=4)
    ax.axhline(0, color="k", lw=0.8)
    ax.set_ylabel("μ of each fixed point (1/ms)")
    ax.set_xlabel(label)

    for ax in axs[1:]:
        shade(ax, x, classes)
        ax.grid(alpha=0.3)
    for ax in axs[1:3]:
        for i, a in enumerate(d["attractor"]):
            if a == "settling":
                ax.axvspan(edges[i], edges[i + 1], fill=False, hatch="////", edgecolor="0.5",
                           lw=0, zorder=0.5)
    for ax in axs:
        for b in d["bifs"]:
            ax.axvline(b["value"], color="k", ls="--", lw=1)
        for v in set(PRESETS.values()):
            ax.axvline(v, color="0.3", ls=":", lw=0.8)
    for b in d["bifs"]:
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

    io.save_figs({"sweep": fig}, __file__, figs_sub(s))
    if show:
        plt.show()


if __name__ == "__main__":
    cli.main(__file__, DEFAULTS, units=units, compute=compute, plot=plot, post=post,
             options=options)
