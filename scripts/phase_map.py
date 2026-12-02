""" Mean-field 2-D phase maps of the oscillatory transition, one plane per system: E1 (single
excitatory population) in (J, E), and E-I in (w(E→I), w(E→E)) through Schwalger 2017 Fig. 5.
Mean field only, at one dt: exploration, not converged numbers.

Per cell: the aggregate entropy production and rate, averaged over whole cycles of r_E, the
peak r_E, and the attractor class; and, without simulating, whether the cell has a stable fixed
point (stability.scan_cut), whose boundary is the Hopf line (a saddle-node where the fixed-point
count changes instead). The 1-D cuts of sweep.py are drawn on the maps.

Cells next to the Hopf line relax too slowly to reach their attractor within the run (their
growth rate goes to zero there): they are classed by stability.resolve_settling, and hatched on
the sigma and rate panels, whose numbers there are averages over a transient. """

import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.colors import BoundaryNorm, ListedColormap, LogNorm, SymLogNorm
from matplotlib.patches import Rectangle

import rdme.analysis as an
import rdme.helpers as hlp
import rdme.plots as rp
import rdme.stability as stab
from rdme.mean_field import RDMIsingModelPoints, RDMWilsonCowanPoints

# ── Parameters ────────────────────────────────────────────────────────────────

E1_NEURON = dict(beta=0.5, theta=15.0, tau_m=20.0, u_r=0.0, tau_s=1.0)
EI_NEURON = dict(beta_E=0.4, beta_I=0.4, theta_E=15.0, theta_I=15.0,
                 tau_m_E=20.0, tau_m_I=20.0, u_r_E=0.0, u_r_I=0.0,
                 tau_s_E=3.0, tau_s_I=6.0)

# w_XY is X onto Y. Each map: the model, its x and y axes, everything else fixed, the presets
# to mark (name: (x, y)) and the 1-D cut of sweep.py (a fixed y, over an x range).
MAPS = {
    "E1": dict(model=RDMIsingModelPoints, pops=("E",),
               x=("J", "J (mV ms)", torch.linspace(0.0, 600.0, 41)),
               y=("E", "E (mV)", torch.linspace(0.0, 40.0, 41)),
               fixed=E1_NEURON,
               presets={"E1-15-async": (147.23, 15.0), "E1-15-onset": (350.0, 15.0),
                        "E1-15-cycle": (400.0, 15.0), "E1-30-async": (97.87, 30.0),
                        "E1-30-onset": (230.0, 30.0), "E1-30-cycle": (260.0, 30.0)},
               cut=(15.0, 140.0, 500.0)),
    "EI": dict(model=RDMWilsonCowanPoints, pops=("E", "I"),
               x=("w_EI", "w(E→I) (mV ms)", torch.linspace(0.0, 1920.0, 41)),
               y=("w_EE", "w(E→E) (mV ms)", torch.linspace(0.0, 1920.0, 41)),
               fixed=dict(E_ratio=0.8,
                          w_IE=-1200.0,    # I→E
                          w_II=-1200.0,    # I→I
                          E_exc=24.0, E_inh=24.0, **EI_NEURON),
               presets={"EI-cycle": (850.0, 960.0),
                        "EI-onset": (900.0, 960.0), "EI-fig5": (960.0, 960.0)},
               cut=(960.0, 700.0, 1100.0)),
}
SYSTEM = "EI"    # "E1" | "EI"

hazard  = "poisson_cloglog"
nu0, t_abs = 0.01, 4.0
IC      = "silent"
TOL     = 1e-2              # age-grid truncation

# numerical parameters
dt      = 0.1               # ms
T_EQUI, T_MEAS = 5000.0, 2000.0   # ms; a long equilibration, since next to the Hopf line
                                  # cells relax over seconds (stability.resolve_settling)
TILE    = 512               # cells per batch: bounds the host memory of the traces
FP_TILE = 256               # cells per scan_cut: bounds the GPU memory of the power iteration
SIG_CAP = 1e3               # nats / s, top of the sigma colour scale: deep in the bursts sigma
                            # runs to 1e12 at dt = 0.1, unresolved there and drowning the rest
DEVICE  = "cuda" if torch.cuda.is_available() else "cpu"

run_sim   = True
run_plot  = True
show      = False   # open the figures at the end; they are saved either way
overwrite = False   # the hash covers every parameter, so this is only for a change to the CODE


# ── Paths, dicts & switches ──────────────────────────────────────────────────

ROOT = Path(__file__).parents[1]
FIG  = Path(__file__).parent / "figures" / Path(__file__).stem / SYSTEM


def grid(name: str) -> tuple[torch.Tensor, torch.Tensor]:
    """ The flattened (x, y) of every cell, y-major: cell k is (x[k % nx], y[k // nx]). """
    c = MAPS[name]
    Y, X = torch.meshgrid(c["y"][2], c["x"][2], indexing="ij")
    return X.flatten(), Y.flatten()


def batch(name: str, idx: torch.Tensor, device: str, **kw):
    """ The map's model at the cells idx (flat indices). """
    c = MAPS[name]
    X, Y = grid(name)
    i = idx.long().cpu()
    return c["model"](**c["fixed"], **{c["x"][0]: X[i], c["y"][0]: Y[i]}, dt=dt,
                      hazard=hazard, nu0=nu0, t_abs=t_abs, device=device, **kw)


def cache(name: str, tag: str) -> Path:
    c = MAPS[name]
    key = dict(c["fixed"], x=c["x"][0], xs=c["x"][2], y=c["y"][0], ys=c["y"][2], dt=dt,
               hazard=hazard, nu0=nu0, t_abs=t_abs, tol=TOL)
    if tag == "sim":    # the fixed points do not depend on the run
        key |= dict(ic=IC, t_equi=T_EQUI, t_meas=T_MEAS)
    return hlp.cache_path(Path(__file__).stem, key, tag=f"{name}-{tag}", root=ROOT / "cache")


# ── Simulation ────────────────────────────────────────────────────────────────

if run_sim:
    name, c = SYSTEM, MAPS[SYSTEM]
    M, n = len(c["pops"]), len(c["x"][2]) * len(c["y"][2])

    path = cache(name, "sim")
    if overwrite or not path.exists():
        print(f"{name}: {n} mean fields at dt={dt:g} on {DEVICE}, {TILE} at a time.")
        t0, parts = time.time(), []
        for k in range(0, n, TILE):
            mf = batch(name, torch.arange(k, min(k + TILE, n)), DEVICE, ic=IC, tol=TOL)
            mf.trajectory(T=hlp.n_steps(T_EQUI, dt, name="T_EQUI"), pb=False)
            tr = mf.entropy_trajectory(T=hlp.n_steps(T_MEAS, dt, name="T_MEAS"), pb=False)
            hz = lambda v, v_tot: (torch.cat([v, v_tot[..., None]], -1) if M > 1 else v) / dt * 1e3
            r, s = hz(tr["m"], tr["m_tot"]), hz(tr["sigma"], tr["sigma_tot"])
            part = an.cycle_summary(r, s, dt)
            part["attractor"] = stab.classify_attractor(r[..., :M], ceiling=1e3 / t_abs)
            parts.append(part)
            del tr, r, s
            print(f"  cells {k}..{min(k + TILE, n) - 1}: Q = {mf.Q}, "
                  f"{time.time() - t0:.0f} s")
        out = {k: (torch.cat([p[k] for p in parts]) if torch.is_tensor(parts[0][k])
                   else sum((p[k] for p in parts), [])) for k in parts[0]}
        hlp.save_atomic(out, path)
        print(f"Saved to {path}.")

    path = cache(name, "fp")
    if overwrite or not path.exists():
        print(f"{name}: fixed points of {n} cells, {FP_TILE} at a time.")
        t0, scan = time.time(), []
        for k in range(0, n, FP_TILE):
            idx = torch.arange(k, min(k + FP_TILE, n), dtype=torch.float64)
            scan += stab.scan_cut(lambda v, device: batch(name, v, device), idx.tolist(),
                                  device=DEVICE)
            print(f"  cells {k}..{int(idx[-1])}: {time.time() - t0:.0f} s")
        n_fp = torch.tensor([len(s["m"]) for s in scan])
        stable = torch.tensor([bool((s["mu"] < 0).any()) for s in scan])
        hlp.save_atomic({"n_fp": n_fp, "stable": stable,
                         "mu_max": torch.tensor([float(s["mu"].max()) if len(s["mu"])
                                                 else float("nan") for s in scan])}, path)
        print(f"Saved to {path}.")


# ── Analysis & Plot ───────────────────────────────────────────────────────────

CLASSES = list(stab.ATTRACTORS)
CLASS_COLORS = {"async": "0.8", "cycle": "#6fbf73", "burst": "#e06c5f", "settling": "#f2c94c"}

if run_plot:
    name, c = SYSTEM, MAPS[SYSTEM]
    d = torch.load(cache(name, "sim"), weights_only=False)
    fp = torch.load(cache(name, "fp"), weights_only=False)
    xs, ys = c["x"][2].numpy(), c["y"][2].numpy()
    shape = (len(ys), len(xs))
    img = lambda v: v.reshape(shape).numpy()
    ext = (xs[0] - (xs[1] - xs[0]) / 2, xs[-1] + (xs[1] - xs[0]) / 2,
           ys[0] - (ys[1] - ys[0]) / 2, ys[-1] + (ys[1] - ys[0]) / 2)
    stable, n_fp = img(fp["stable"].double()), img(fp["n_fp"].double())
    classes = stab.resolve_settling(d["attractor"], fp["stable"], d["amp_ratio"])
    dx, dy = xs[1] - xs[0], ys[1] - ys[0]
    transient = [(xs[k % len(xs)], ys[k // len(xs)])
                 for k, a in enumerate(d["attractor"]) if a == "settling"]

    P = -1                                     # the aggregate (the only column for E1)
    panels = [
        (img(d["sigma"][:, P]), "σ_tot (nats / neuron / s)",
         SymLogNorm(linthresh=0.1, vmin=0, vmax=SIG_CAP), "viridis"),
        (img(d["r_mean"][:, P]), "r̄_tot (Hz)",
         LogNorm(vmin=max(1e-2, float(d["r_mean"][:, P].min())),
                 vmax=float(d["r_mean"][:, P].max())), "magma"),
        (img(d["r_max"][:, 0]), f"peak r_{c['pops'][0]} (Hz)",
         LogNorm(vmin=max(1e-2, float(d["r_max"][:, 0].min())),
                 vmax=float(d["r_max"][:, 0].max())), "magma"),
        (img(torch.tensor([CLASSES.index(a) for a in classes], dtype=torch.float64)),
         "attractor", BoundaryNorm(np.arange(len(CLASSES) + 1) - 0.5, len(CLASSES)),
         ListedColormap([CLASS_COLORS[k] for k in CLASSES])),
    ]
    fig, axs = plt.subplots(2, 2, figsize=(12, 10), sharex=True, sharey=True)
    fig.suptitle(f"{name}: mean field  ·  {hazard}, dt = {dt:g} ms, {IC} start, T_equi "
                 f"{T_EQUI:g} + T_meas {T_MEAS:g} ms, averages over whole cycles of r_E\n"
                 f"white line: a stable fixed point exists on one side and not the other "
                 f"(Hopf);  dashed: the fixed-point count changes (saddle-node);  hatched: "
                 f"still in its transient at the end of the run, classed from the fixed points",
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
        ax.contour(xs, ys, stable, levels=[0.5], colors="w", linewidths=1.5)
        if n_fp.max() > n_fp.min():
            ax.contour(xs, ys, n_fp, levels=np.arange(n_fp.min(), n_fp.max()) + 0.5,
                       colors="w", linewidths=1.2, linestyles="--")
        y0, x_lo, x_hi = c["cut"]
        ax.plot([x_lo, x_hi], [y0, y0], color="c", lw=1, ls=":")
        for pn, (px, py) in c["presets"].items():
            ax.plot(px, py, "o", ms=4, mfc="none", mec="c")
    for ax in axs[1]:
        ax.set_xlabel(c["x"][1])
    for ax in axs[:, 0]:
        ax.set_ylabel(c["y"][1])
    fig.tight_layout()

    rp.save({"phase_map": fig}, dir=FIG, stamp=False)
    if show:
        plt.show()
