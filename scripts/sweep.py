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
numbers there are averages over a transient.

    uv run scripts/sweep.py run --sweep f3det.J
    uv run scripts/sweep.py plot --sweep f3det.J

(rdme.runs.cli: `list` for the names, `-h` per subcommand for the options.) """

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.colors import LogNorm

import rdme.analysis as an
import rdme.equations as eq
import rdme.plots as rp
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
    t_equi=5000.0,              # ms; a long equilibration, since next to the Hopf point values
    t_meas=2000.0,              # relax over seconds (stability.resolve_settling)
    t_show=200.0,               # ms of r_E kept per value, for the image
    bif_tol=0.01,               # bisection of each bifurcation, in the cut's units
    tile=512,                   # values per unit; a batch shares one age grid, so a tile
                                # smaller than the sweep changes the numbers slightly
    fp_tile=256,                # values per scan_cut: bounds the GPU memory of the power iteration
    device="cuda" if torch.cuda.is_available() else "cpu",
)
show = False   # open the figures at the end; they are saved either way


def options(p):
    p.add_argument("--t-equi", type=float, default=DEFAULTS["t_equi"], help="ms")
    p.add_argument("--t-meas", type=float, default=DEFAULTS["t_meas"], help="ms")


# ── The cut ───────────────────────────────────────────────────────────────────

def cut(s):
    """ (system, sweep, coordinates fixed along it). """
    setup = SETUPS[s.system]
    sw = setup.sweeps[s.sweep]
    return setup, sw, {k: v for k, v in setup.coords(sw.at, sw.chart).items() if k != sw.axis}


def build(s, v, device, **kw):
    """ The cut's batch at the values v, for stability.scan_cut. """
    setup, sw, fixed = cut(s)
    return setup.batch(**setup.params(dict(fixed, **{sw.axis: v}), sw.chart), dt=s.dt,
                       hazard=s.hazard, device=device, **kw)


def units(s) -> list[range]:
    return chunks.tiles(cut(s)[1].n, s.tile)


# ── Simulation ────────────────────────────────────────────────────────────────

def compute(s, idx: range) -> dict:
    """ One tile of the cut: the run at each value, and its fixed points (fp_tile at a time). """
    setup, sw, _ = cut(s)
    M = len(setup.pops)
    values = sw.values()[idx.start:idx.stop]
    mf = build(s, values, s.device, ic=s.ic, tol=s.tol)
    mf.trajectory(T=eq.n_steps(s.t_equi, s.dt, name="t_equi"), pb=False)
    tr = mf.entropy_trajectory(T=eq.n_steps(s.t_meas, s.dt, name="t_meas"), pb=False)
    hz = lambda x, x_tot: (torch.cat([x, x_tot[..., None]], -1) if M > 1 else x) / s.dt * 1e3
    r, sg = hz(tr["m"], tr["m_tot"]), hz(tr["sigma"], tr["sigma_tot"])   # (B, T, P)
    out = an.cycle_summary(r, sg, s.dt)
    out |= {"values": values, "Q": torch.full((len(values),), mf.Q),
            "attractor": stab.classify_attractor(r[..., :M]),
            "r_show": r[:, -eq.n_steps(s.t_show, s.dt, name="t_show"):, 0].float()}
    print(f"  values {idx.start}..{idx.stop - 1}: Q = {mf.Q}", flush=True)
    del tr, r, sg

    out["scan"] = []
    for sub in chunks.tiles(len(values), s.fp_tile):
        out["scan"] += stab.scan_cut(lambda v, device: build(s, v, device),
                                     values[sub.start:sub.stop].tolist(), device=s.device)
    return out


def bifurcations(s, scan: list[dict]) -> list[dict]:
    """ stability.find_bifurcations on the merged scan: the bisections need the whole cut, so
    they are not a tile's. Minutes on the CPU (ARPACK), so kept next to the cache file. """
    path = cli.cache_file(__file__, s).with_suffix(".bifs.pt")
    if not path.exists():
        print(f"{s.system} {s.sweep}: bifurcations.", flush=True)
        bifs = stab.find_bifurcations(scan, lambda v, device: build(s, v, device),
                                      tol=s.bif_tol)
        io.save_atomic({"settings": cli.settings(s), "bifs": bifs}, path)
    return torch.load(path, weights_only=False)["bifs"]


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


def plot(s, ref: dict) -> None:
    setup, CUT, FIXED = cut(s)
    POPS, T_SHOW = setup.pops, s.t_show
    # the points on the cut and inside its range, name: value
    PRESETS = {n: c[CUT.axis] for n, c in setup.on_slice(CUT.at, (CUT.axis,), CUT.chart).items()
               if CUT.lo <= c[CUT.axis] <= CUT.hi}
    label = setup.axes[CUT.axis].label
    pops = POPS + (("tot",) if len(POPS) > 1 else ())
    fp = {"scan": ref["scan"], "bifs": bifurcations(s, ref["scan"])}
    x = ref["values"].numpy()
    stable = torch.tensor([bool((sc["mu"] < 0).any()) for sc in fp["scan"]])
    classes = stab.resolve_settling(ref["attractor"], stable, ref["amp_ratio"])
    edges = np.concatenate([[x[0]], (x[1:] + x[:-1]) / 2, [x[-1]]])

    print(f"\n=== {s.system} {s.sweep}: bifurcations")
    for b in fp["bifs"]:
        extra = (f"unstable {b['side']}, {b['freq_hz']:.2f} Hz" if b["kind"] != "saddle-node"
                 else f"{b['counts'][0]} -> {b['counts'][1]} fixed points")
        print(f"  {CUT.axis} = {b['value']:.3f}: {b['kind']}, {extra}")

    fig, axs = plt.subplots(4, 1, sharex=True, figsize=(10, 12),
                            gridspec_kw=dict(height_ratios=[1.2, 1, 1, 0.8]))
    fig.suptitle(f"{s.system}: mean field along {label} through {CUT.at}  ·  {s.hazard}, "
                 f"dt = {s.dt:g} ms, {s.ic} start, T_equi {s.t_equi:g} + T_meas {s.t_meas:g} ms",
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
    for sc in fp["scan"]:
        for mu in sc["mu"]:
            ax.plot(sc["value"], float(mu), ".", color="k" if mu < 0 else "C3", ms=4)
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

    rp.save({"sweep": fig},
            dir=Path(__file__).parent / "figures" / Path(__file__).stem / f"{s.system}-{s.sweep}",
            stamp=False)
    if show:
        plt.show()


if __name__ == "__main__":
    cli.main(__file__, DEFAULTS, units=units, compute=compute, plot=plot, options=options)
