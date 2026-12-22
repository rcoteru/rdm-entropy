""" Mean-field 2-D phase maps of the oscillatory transition, one plane per system through a point
of rdme.setups: E1 (single excitatory population) in (E, J), and E-I in (w(E→I), w(E→E))
through Schwalger 2017 Fig. 5.
Mean field only, at one dt: exploration, not converged numbers.

Per cell: the aggregate entropy production and rate, averaged over whole cycles of r_E, the
peak r_E, and the attractor class; and, on the same batches with no run needed (stability.
scan_cut), whether the cell has a stable fixed point. Once every tile is in, the Hopf and fold
curves are traced through the plane from where the cells change (stability.
bifurcation_curves), exact rather than to a cell. The 1-D cuts of sweep.py are drawn
on the maps.

Cells next to the Hopf line relax too slowly to reach their attractor within the run (their
growth rate goes to zero there): they are classed by stability.resolve_settling, and hatched on
the sigma and rate panels, whose numbers there are averages over a transient.

    uv run scripts/phase_map.py run --map f3det.E.J --n-grid 41
    uv run scripts/phase_map.py plot --map f3det.E.J --n-grid 41

(rdme.runs.cli: `list` for the names, `-h` per subcommand for the options.) """

from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.colors import BoundaryNorm, ListedColormap, LogNorm, SymLogNorm
from matplotlib.patches import Rectangle

import rdme.analysis as an
import rdme.chaos as ch
import rdme.equations as eq
import rdme.stability as stab
from rdme.runs import chunks, cli, io
from rdme.setups import SYSTEMS as SETUPS

# ── Defaults ──────────────────────────────────────────────────────────────────

def _axes(S, m: str) -> tuple:
    return tuple((a.lo, a.hi) for a in S.map_axes(m))


# The systems, their points, sweeps and maps are rdme.setups. A map moves two coordinates
# (x, y) through an anchor, everything else fixed there, over the axes' ranges in
# rdme.setups; every point in its plane is marked and every sweep lying in it drawn.
DEFAULTS = dict(
    system="E1", map="f3det.E.J",  # "E1", "f3det.E.J" | "E1", "f3.beta.J" | "EI", "f5.w_EI.w_EE"
    n_grid=41,                  # cells per axis
    hazard="poisson_cloglog",
    ic="silent",
    tol=1e-2,                   # age-grid truncation
    dt=0.1,                     # ms
    t_equi=10000.0,             # ms; f3fast sits on its unstable fixed point until ~5 s from
                                # the silent start, and reaches its cycle at ~6.5 s
                                # (2026-12-11); next to the Hopf cells relax slower
                                # still (stability.resolve_settling)
    t_meas=2000.0,              # ms; sigma is averaged over whole cycles
    t_lyap=None,                # ms of the largest Lyapunov exponent after the measurement
                                # (chaos.largest_lyapunov; doubles the batch); None: none
    # the map's axis ranges in rdme.setups: no option, but in the settings, so editing them
    # there names another cache file
    axes=lambda s: _axes(SETUPS[s["system"]], s["map"]),
    tile=512,                   # cells per unit: bounds the host memory of the traces
    device="cuda" if torch.cuda.is_available() else "cpu",
)
SIG_CAP = 1e5       # nats / s, top of the sigma colour scale; the largest cells reach
                    # 64 (E1 f3det.E.J), 5.4e4 (E1 f3.beta.J), 1.5e3 (EI) at dt = 0.1
show    = False     # open the figures at the end; they are saved either way


LYAP_RENORM = 10.0  # ms between renormalisations of the twin's separation
LAM_CHAOS = 1e-3    # 1/ms: chaotic where both halves of the exponent's average exceed it. The
                    # cycles beside the E-I Hopf-Hopf point stay below in each half (up to
                    # 0.97 /s), the weakest chaotic cell there is above (1.4, 2.4 /s; 2026-12-22)


def options(p):
    p.add_argument("--n-grid", type=int, default=DEFAULTS["n_grid"], help="cells per axis")
    p.add_argument("--t-lyap", type=float, default=DEFAULTS["t_lyap"],
                   help="ms of Lyapunov exponent after the measurement (default: none)")


# ── The map ───────────────────────────────────────────────────────────────────

def plane(s) -> SimpleNamespace:
    """ The map's geometry: its axes, the fixed coordinates, and the points and sweeps in it. """
    setup = SETUPS[s.system]
    mp = setup.maps[s.map]
    xk, yk = mp.axes
    xa, ya = setup.map_axes(s.map)
    on = setup.on_slice(mp.at, (xk, yk), mp.chart)
    return SimpleNamespace(
        setup=setup, mp=mp, xk=xk, yk=yk, xa=xa, ya=ya,
        xs=torch.linspace(xa.lo, xa.hi, s.n_grid), ys=torch.linspace(ya.lo, ya.hi, s.n_grid),
        plane=on,
        # the points in the plane and inside the map, name: (x, y); the sweeps lying in it
        presets={n: (c[xk], c[yk]) for n, c in on.items()
                 if xa.lo <= c[xk] <= xa.hi and ya.lo <= c[yk] <= ya.hi},
        sweeps={n: sw for n, sw in setup.sweeps.items()
                if sw.chart is mp.chart and sw.axis in (xk, yk) and sw.at in on})


def build(s):
    """ The map's batch at flat cell indices v, as the runs build it, for stability.scan_cut. """
    return lambda v, device: SETUPS[s.system].cut_batch(s.map, v, s.n_grid, dt=s.dt,
                                                        hazard=s.hazard, device=device, tol=s.tol)


def build_xy(s):
    """ The map's batch at any points xy (B, 2) of its plane, for stability.bifurcation_curves. """
    return lambda xy, device: SETUPS[s.system].plane_batch(s.map, xy, dt=s.dt, hazard=s.hazard,
                                                           device=device, tol=s.tol)


def units(s) -> list[range]:
    return chunks.tiles(len(SETUPS[s.system].cut_points(s.map, s.n_grid)), s.tile)


# ── Simulation ────────────────────────────────────────────────────────────────

def compute(s, idx: range) -> dict:
    """ One tile: the run at each cell, and its fixed points. """
    setup = SETUPS[s.system]
    cells = setup.cut_points(s.map, s.n_grid)[idx.start:idx.stop]
    mf = setup.cut_batch(s.map, cells, s.n_grid, dt=s.dt, hazard=s.hazard, device=s.device,
                         ic=s.ic, tol=s.tol)
    mf.trajectory(T=eq.n_steps(s.t_equi, s.dt, name="t_equi"), pb=False)
    tr = mf.entropy_trajectory(T=eq.n_steps(s.t_meas, s.dt, name="t_meas"), pb=False)
    r, sg = an.per_second(tr, s.dt)                                     # (B, T, P)
    out = an.cycle_summary(r, sg, s.dt)
    out["attractor"] = stab.classify_attractor(r[..., :len(setup.pops)])
    x = r[..., 0]                                     # r_E (Hz): its peaks, for the classes
    if s.t_lyap:
        o = ch.largest_lyapunov(mf, T=eq.n_steps(s.t_lyap, s.dt, name="t_lyap"),
                                renorm=eq.n_steps(LYAP_RENORM, s.dt, name="renorm"),
                                record=True)
        out["lam"], out["lam_halves"] = o["lam"], o["halves"].T              # (B,), (B, 2)
        x = o["m"][..., 0] / s.dt * 1e3               # the longer record, when there is one
    # the r_E peak heights per cell (a list of (n,) tensors): a cycle repeats a few, a torus
    # fills an interval -- kept so the classes can be settled without running again
    out["peaks"] = [torch.cat([h0, h1[-1:]]).float() for h0, h1 in map(ch.peak_return_map, x)]
    out["scan"] = stab.scan_cut(build(s), cells.tolist(), device=s.device)
    print(f"  cells {int(cells[0])}..{int(cells[-1])}: Q = {mf.Q}", flush=True)
    return out


def post(s, data: dict) -> dict:
    """ The Hopf and fold curves, which need the whole map. """
    g = plane(s)
    print(f"{s.system} {s.map}: bifurcation curves.", flush=True)
    return data | {"curves": stab.bifurcation_curves(data["scan"], build_xy(s), g.xs, g.ys,
                                                     device=s.device)}


# ── Analysis & Plot ───────────────────────────────────────────────────────────

CLASSES = list(stab.ATTRACTORS) + ["chaotic"]
CLASS_COLORS = {"async": "0.8", "cycle": "#6fbf73", "settling": "#f2c94c", "chaotic": "#8e44ad"}


def plot(s, d: dict) -> None:
    g = plane(s)
    XK, YK, PLANE, PRESETS, POPS = g.xk, g.yk, g.plane, g.presets, g.setup.pops
    xs, ys = g.xs.numpy(), g.ys.numpy()
    shape = (len(ys), len(xs))
    img = lambda v: v.reshape(shape).numpy()
    ext = (xs[0] - (xs[1] - xs[0]) / 2, xs[-1] + (xs[1] - xs[0]) / 2,
           ys[0] - (ys[1] - ys[0]) / 2, ys[-1] + (ys[1] - ys[0]) / 2)
    scan = d["scan"]
    has_stable = torch.tensor([bool((x["n_unstable"] == 0).any()) for x in scan])
    stable = img(has_stable.double())
    n_fp = img(torch.tensor([len(x["m"]) for x in scan], dtype=torch.float64))
    classes = stab.resolve_settling(d["attractor"], has_stable, d["amp_ratio"])
    chaotic = ((d["lam_halves"] > LAM_CHAOS).all(-1) if "lam" in d
               else torch.zeros(len(classes), dtype=torch.bool))
    classes = ["chaotic" if c else a for a, c in zip(classes, chaotic.tolist())]
    dx, dy = xs[1] - xs[0], ys[1] - ys[0]
    transient = [(xs[k % len(xs)], ys[k // len(xs)]) for k, a in enumerate(d["attractor"])
                 if a == "settling" and not chaotic[k]]

    P = -1                                     # the aggregate (the only column for E1)
    panels = [
        (img(d["sigma"][:, P]), "σ_tot (nats / neuron / s)",
         SymLogNorm(linthresh=0.1, vmin=0, vmax=SIG_CAP), "viridis"),
        (img(d["r_mean"][:, P]), "r̄_tot (Hz)",
         LogNorm(vmin=max(1e-2, float(d["r_mean"][:, P].min())),
                 vmax=float(d["r_mean"][:, P].max())), "magma"),
        (img(d["r_max"][:, 0]), f"peak r_{POPS[0]} (Hz)",
         LogNorm(vmin=max(1e-2, float(d["r_max"][:, 0].min())),
                 vmax=float(d["r_max"][:, 0].max())), "magma"),
        (img(torch.tensor([CLASSES.index(a) for a in classes], dtype=torch.float64)),
         "attractor", BoundaryNorm(np.arange(len(CLASSES) + 1) - 0.5, len(CLASSES)),
         ListedColormap([CLASS_COLORS[k] for k in CLASSES])),
    ]
    if "lam" in d:
        lam = d["lam"] * 1e3                                                  # 1/s
        top = max(1.0, float(lam.abs().max()))
        panels.append((img(lam), f"λ_max (1/s), over {s.t_lyap:g} ms",
                       SymLogNorm(linthresh=1.0, vmin=-top, vmax=top), "RdBu_r"))
    ncol = 3 if len(panels) > 4 else 2
    fig, axs = plt.subplots(2, ncol, figsize=(6 * ncol, 10), sharex=True, sharey=True)
    for ax in axs.flat[len(panels):]:
        ax.set_visible(False)
    fig.suptitle(f"{s.system}: mean field through {g.mp.at}  ·  {s.hazard}, dt = {s.dt:g} ms, "
                 f"{s.ic} start, T_equi {s.t_equi:g} + T_meas {s.t_meas:g} ms, averages over "
                 f"whole cycles of r_E\n"
                 f"white: Hopf (dotted: of an unstable fixed point), dashed: fold;  grey: "
                 f"the same from the cells;  hatched: still in its transient, classed from the "
                 f"fixed points",
                 fontsize=9)
    for ax, (v, label, norm, cmap) in zip(axs.flat, panels):
        im = ax.imshow(v, origin="lower", extent=ext, aspect="auto", norm=norm, cmap=cmap,
                       interpolation="nearest")
        cb = fig.colorbar(im, ax=ax, extend="max" if label.startswith("σ") else "neither")
        if label == "attractor":
            cb.set_ticks(range(len(CLASSES)), labels=CLASSES)
        ax.set_title(label, fontsize=10)
        if label != "attractor":
            for x0, y0 in transient:
                ax.add_patch(Rectangle((x0 - dx / 2, y0 - dy / 2), dx, dy, fill=False,
                                       hatch="////", edgecolor="w", lw=0))
        ax.contour(xs, ys, stable, levels=[0.5], colors="0.6", linewidths=0.8)
        if n_fp.max() > n_fp.min():
            ax.contour(xs, ys, n_fp, levels=np.arange(n_fp.min(), n_fp.max()) + 0.5,
                       colors="0.6", linewidths=0.8, linestyles="--")
        for cv in d["curves"]:
            xy = cv["xy"].numpy()
            if cv["kind"] == "fold":
                ax.plot(xy[:, 0], xy[:, 1], color="w", lw=1.5, ls="--")
                continue
            other = (cv["n_other"] > 0).numpy()
            for k in range(len(xy) - 1):           # solid where it is a loss of stability
                ax.plot(xy[k:k + 2, 0], xy[k:k + 2, 1], color="w", lw=2,
                        ls=":" if other[k] or other[k + 1] else "-")
        ax.set_xlim(ext[:2])
        ax.set_ylim(ext[2:])
        for sw in g.sweeps.values():
            p = PLANE[sw.at]
            if sw.axis == XK:
                ax.plot([sw.lo, sw.hi], [p[YK]] * 2, color="c", lw=1, ls=":")
            else:
                ax.plot([p[XK]] * 2, [sw.lo, sw.hi], color="c", lw=1, ls=":")
        for xy in set(PRESETS.values()):
            ax.plot(*xy, "o", ms=4, mfc="none", mec="c")
            if label == "attractor":         # points sharing a place share a label
                ax.annotate(" = ".join(n for n, v in PRESETS.items() if v == xy), xy,
                            fontsize=6, color="k", rotation=45, xytext=(3, 3),
                            textcoords="offset points")
    for ax in axs[1]:
        ax.set_xlabel(g.xa.label)
    for ax in axs[:, 0]:
        ax.set_ylabel(g.ya.label)
    fig.tight_layout()

    io.save_figs({"phase_map": fig}, __file__, cli.fig_sub(s, DEFAULTS))
    if show:
        plt.show()


if __name__ == "__main__":
    cli.main(__file__, DEFAULTS, units=units, compute=compute, plot=plot, options=options,
             post=post)
