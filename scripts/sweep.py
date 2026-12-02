""" Mean-field 1-D scans across the oscillatory transition, one cut per system: the E1 single
excitatory population along J at E = 15 mV, and the E-I network along w(E→I) through Schwalger
2017 Fig. 5. Mean field only (the spins were checked against it at the presets, see
standalone.py).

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
from rdme.mean_field import RDMIsingModelBatch, RDMWilsonCowanBatch

# ── Parameters ────────────────────────────────────────────────────────────────

# Schwalger, Deger & Gerstner 2017: the Fig. 3 neuron for E1 (Delta_u = 2 mV), the Fig. 5
# neuron for E-I (Delta_u = 2.5 mV, identical for E and I); see the standalone.py points
E1_NEURON = dict(beta=0.5, theta=15.0, tau_m=20.0, u_r=0.0, tau_s=1.0)
EI_NEURON = dict(beta_E=0.4, beta_I=0.4, theta_E=15.0, theta_I=15.0,
                 tau_m_E=20.0, tau_m_I=20.0, u_r_E=0.0, u_r_I=0.0,
                 tau_s_E=3.0, tau_s_I=6.0)

# w_XY is X onto Y. Each cut: the model, the swept parameter and its values, everything else
# fixed (`at` names it in the title), and the presets on it (name: value) to mark.
CUTS = {
    # J at E = 15 mV, tau_s = 1 ms; J_H = 294.45 (dt = 0.1); 0.48 .. 1.7 J_H
    "E1": dict(model=RDMIsingModelBatch, axis="J", label="J (mV ms)", at="E = 15 mV",
               values=torch.linspace(140.0, 500.0, 73),
               fixed=dict(E=15.0, **E1_NEURON), pops=("E",),
               presets={"E1-15-async": 147.23, "E1-15-onset": 350.0,
                        "E1-15-cycle": 400.0}),
    # w(E→I) through Fig. 5; J_H = 913.69; the Fig. 5 point itself at 960
    "EI": dict(model=RDMWilsonCowanBatch, axis="w_EI", label="w(E→I) (mV ms)",
               at="Schwalger 2017 Fig. 5",
               values=torch.linspace(700.0, 1100.0, 81),
               fixed=dict(E_ratio=0.8,
                          w_EE=960.0,      # E→E
                          w_IE=-1200.0,    # I→E
                          w_II=-1200.0,    # I→I
                          E_exc=24.0, E_inh=24.0, **EI_NEURON),
               pops=("E", "I"),
               presets={"EI-cycle": 850.0, "EI-onset": 900.0,
                        "EI-fig5": 960.0}),
}
SYSTEM = "EI"    # "E1" | "EI"

hazard  = "poisson_cloglog"
nu0, t_abs = 0.01, 4.0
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
FIG  = Path(__file__).parent / "figures" / Path(__file__).stem / SYSTEM


def model_kw(name: str) -> dict:
    c = CUTS[name]
    return dict(c["fixed"], dt=dt, hazard=hazard, nu0=nu0, t_abs=t_abs)


def build(name: str):
    """ build(values, device) for stability.scan_cut: the cut's batch at those values. """
    c = CUTS[name]
    return lambda v, device: c["model"](**model_kw(name), **{c["axis"]: v}, device=device)


def cache(name: str, tag: str) -> Path:
    c = CUTS[name]
    key = dict(model_kw(name), axis=c["axis"], values=c["values"], tol=TOL)
    key |= (dict(ic=IC, t_equi=T_EQUI, t_meas=T_MEAS, t_show=T_SHOW) if tag == "sim"
            else dict(bif_tol=BIF_TOL))    # the fixed points do not depend on the run
    return hlp.cache_path(Path(__file__).stem, key, tag=f"{name}-{tag}", root=ROOT / "cache")


# ── Simulation ────────────────────────────────────────────────────────────────

if run_sim:
    name, c = SYSTEM, CUTS[SYSTEM]
    M = len(c["pops"])
    path = cache(name, "sim")
    if overwrite or not path.exists():
        print(f"{name}: {len(c['values'])} mean fields at dt={dt:g} on {DEVICE}.")
        t0 = time.time()
        mf = c["model"](**model_kw(name), **{c["axis"]: c["values"]}, ic=IC, tol=TOL,
                        device=DEVICE)
        mf.trajectory(T=hlp.n_steps(T_EQUI, dt, name="T_EQUI"), pb=False)
        tr = mf.entropy_trajectory(T=hlp.n_steps(T_MEAS, dt, name="T_MEAS"), pb=False)
        hz = lambda x, x_tot: (torch.cat([x, x_tot[..., None]], -1) if M > 1 else x) / dt * 1e3
        r, s = hz(tr["m"], tr["m_tot"]), hz(tr["sigma"], tr["sigma_tot"])   # (B, T, P)
        out = an.cycle_summary(r, s, dt)
        out |= {"values": c["values"], "Q": mf.Q,
                "attractor": stab.classify_attractor(r[..., :M], ceiling=1e3 / t_abs),
                "r_show": r[:, -hlp.n_steps(T_SHOW, dt, name="T_SHOW"):, 0].float()}
        hlp.save_atomic(out, path)
        print(f"  Q = {mf.Q}, {time.time() - t0:.1f} s. Saved to {path}.")

    path = cache(name, "fp")
    if overwrite or not path.exists():
        print(f"{name}: fixed points and bifurcations.")
        t0 = time.time()
        scan = stab.scan_cut(build(name), c["values"].tolist(), device=DEVICE)
        bifs = stab.find_bifurcations(scan, build(name), tol=BIF_TOL)
        hlp.save_atomic({"scan": scan, "bifs": bifs}, path)
        print(f"  {time.time() - t0:.1f} s. Saved to {path}.")


# ── Analysis & Plot ───────────────────────────────────────────────────────────

CLASS_COLORS = {"async": "0.85", "cycle": "#cfe8cf", "burst": "#f4c7c3", "settling": "#fbeec1"}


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
    name, c = SYSTEM, CUTS[SYSTEM]
    pops = c["pops"] + (("tot",) if len(c["pops"]) > 1 else ())
    ref = torch.load(cache(name, "sim"), weights_only=False)
    fp = torch.load(cache(name, "fp"), weights_only=False)
    x = c["values"].numpy()
    stable = torch.tensor([bool((s["mu"] < 0).any()) for s in fp["scan"]])
    classes = stab.resolve_settling(ref["attractor"], stable, ref["amp_ratio"])
    edges = np.concatenate([[x[0]], (x[1:] + x[:-1]) / 2, [x[-1]]])

    print(f"\n=== {name}: bifurcations")
    for b in fp["bifs"]:
        extra = (f"unstable {b['side']}, {b['freq_hz']:.2f} Hz" if b["kind"] != "saddle-node"
                 else f"{b['counts'][0]} -> {b['counts'][1]} fixed points")
        print(f"  {c['axis']} = {b['value']:.3f}: {b['kind']}, {extra}")

    fig, axs = plt.subplots(4, 1, sharex=True, figsize=(10, 12),
                            gridspec_kw=dict(height_ratios=[1.2, 1, 1, 0.8]))
    fig.suptitle(f"{name}: mean field along {c['label']} at {c['at']}  ·  {hazard}, "
                 f"dt = {dt:g} ms, {IC} start, T_equi {T_EQUI:g} + T_meas {T_MEAS:g} ms",
                 fontsize=9)

    # r_E over the last T_SHOW ms, against the cut
    ax = axs[0]
    img = ref["r_show"].numpy().T
    ax.imshow(np.clip(img, 0.1, None), aspect="auto", origin="lower", cmap="magma",
              norm=LogNorm(vmin=0.1, vmax=max(1.0, float(img.max()))),
              extent=(x[0], x[-1], 0, T_SHOW))
    ax.set_ylabel(f"last {T_SHOW:g} ms")
    ax.set_title(f"r_{c['pops'][0]} (Hz, log colour)", fontsize=9)

    # rate: mean and range over the cycle
    ax = axs[1]
    for j, p in enumerate(pops):
        col = rp.POP_COLORS[p]
        ax.fill_between(x, ref["r_min"][:, j], ref["r_max"][:, j], color=col, alpha=0.15,
                        lw=0)
        ax.plot(x, ref["r_mean"][:, j], color=col, lw=1.8, label=f"r̄_{p}")
    ax.axhline(1e3 / t_abs, color="k", lw=0.8, ls=":", label="1/t_abs")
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
    ax.set_xlabel(c["label"])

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
        for pn, v in c["presets"].items():
            ax.axvline(v, color="0.3", ls=":", lw=0.8)
    for b in fp["bifs"]:
        axs[3].annotate(f"{b['kind']} {b['value']:.1f}", (b["value"], 0), fontsize=7,
                        xytext=(3, 6), textcoords="offset points")
    for pn, v in c["presets"].items():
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
