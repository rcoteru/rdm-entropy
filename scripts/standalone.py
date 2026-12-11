""" Mean field vs spin network for one system at a time, E1 (single excitatory population) or E-I
(two populations): the conventions table per population, the fixed points, then rate and
entropy production folded over the cycle, the last stretch of both, sigma against r and the
age distributions (mf_vs_sm); for E-I also the attractor in the (r_E, r_I) plane. """

import math
import time
from collections.abc import Sequence
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.figure import Figure
from scipy.sparse.linalg import ArpackNoConvergence

import rdme.analysis as an
import rdme.equations as eq
from rdme.runs import figs as rf
from rdme.runs import io
from rdme.setups import SYSTEMS as SETUPS

# ── Parameters ────────────────────────────────────────────────────────────────

# The models and their points are rdme.setups; per system here: fixed_points options, and the
# parameters shown in the title (name: label)
SYSTEMS = {
    "E1": dict(fp={},
               shown={k: k for k in ("J", "E", "beta", "theta", "tau_m", "u_r", "tau_s",
                                     "nu0", "t_abs")}),
    "EI": dict(fp={},
               shown={"w_EE": "w(E→E)", "w_EI": "w(E→I)", "w_IE": "w(I→E)", "w_II": "w(I→I)",
                      "E_exc": "E_exc", "E_inh": "E_inh"}),
}

SYSTEM = "E1"           # "E1" | "EI"
NAME   = "f3det"        # one of that system's points in rdme.setups

N       = 20000                 # spins in the network model
hazard  = "poisson_cloglog"     # "poisson_cloglog" | "poisson_logit" | "bernoulli"
IC      = "silent"              # "silent" | "random", the same start for both models
AGE_MAX = 25.0                  # ms, age window of the "random" start

# numerical parameters
dt     = 0.1       # ms, solver step; must divide t_abs
TOL    = 1e-2      # truncation tolerance: sets the mean field's Q and the spin EPR's lookahead
DEVICE = 'cpu'     # faster than cuda for a single system

T_EQUI, T_MEAS = 10000.0, 2000.0  # ms: equilibration, then entropy recording; T_MEAS holds
                                  # >= 30 periods on the oscillating presets; T_EQUI long
                                  # for f3fast, whose cycle grows at ~0.005 /ms
STORE_SPIKES = False   # keep the spin raster of the recording, for the spin ISI CV;
                       # int8 (T_MEAS/dt, N): 400 MB at the defaults

run_sim   = True
run_plot  = True
show      = False   # open the figures at the end; they are saved either way
overwrite = False   # the hash covers every parameter,
                    # so this is only for a change to the CODE


# ── Paths, dicts & switches ──────────────────────────────────────────────────

SYS    = SYSTEMS[SYSTEM]
SETUP  = SETUPS[SYSTEM]
FIG    = Path(__file__).parent / "figures" / Path(__file__).stem / NAME
POINT  = SETUP.point(NAME)
POPS   = SETUP.pops
M      = len(POPS)
PARAMS: dict = dict(POINT, dt=dt, hazard=hazard)
STEPS  = (eq.n_steps(T_EQUI, dt, name="T_EQUI"), eq.n_steps(T_MEAS, dt, name="T_MEAS"))
T_ABS  = POINT["t_abs"]

TITLE = (f'{NAME}  ·  hazard={hazard}  ·  dt={dt:g}  ·  ic={IC}  —  '
         + ', '.join(f'{lab}={POINT[k]:g}' for k, lab in SYS["shown"].items()))

# the parameters name the file, so a changed parameter never reads a stale cache
CACHE = io.cache_path(Path(__file__).stem,
                       dict(PARAMS, N=N, t_equi=T_EQUI, t_meas=T_MEAS, tol=TOL,
                            ic=IC, age_max=AGE_MAX,
                            # only when on, so a default run still finds its existing cache
                            **({"spikes": True} if STORE_SPIKES else {})),
                       tag=f"{SYSTEM}-{NAME}-{IC}", root=Path(__file__).parents[1] / "cache")


# ── Simulation ────────────────────────────────────────────────────────────────

if run_sim and (overwrite or not CACHE.exists()):

    steps1, steps2 = STEPS

    print("Initializing models.")
    sm = SETUP.sm(N, **PARAMS, ic=IC, age_max=AGE_MAX, tol=TOL, device=DEVICE)
    mf = SETUP.mf(**PARAMS, ic=IC, age_max=AGE_MAX, tol=TOL, device=DEVICE)

    # fixed points (bracketing for E1; for E-I Newton from the physical box, plus the exact 1-D
    # starts when w(I→I) = 0), and the leading mode of each one's Jacobian: ARPACK, or the
    # growth rate alone by power iteration where the leading modes are too degenerate for it
    # (growth rate mu < 0 is stable)
    roots = mf.fixed_points(**SYS["fp"])
    mu, omega = (torch.zeros(len(roots), dtype=torch.float64),
                 torch.zeros(len(roots), dtype=torch.float64))
    for i, r in enumerate(roots):
        try:
            o = mf.leading_modes(r, k=2)
            mu[i], omega[i] = o["mu"][0], o["omega"][0]
        except ArpackNoConvergence:
            mu[i], omega[i] = mf.leading_growth(r), float("nan")

    print(f"Running {T_EQUI + T_MEAS:g} ms of each model "
          f"({steps1 + steps2} steps at dt={dt:g}) on {DEVICE}.")
    print(f"Q = {mf.Q} age bins.")
    t0 = time.time()
    print("Running the mean field trajectories.")
    mf_traj1 = mf.trajectory(T=steps1)
    mf_traj2 = mf.entropy_trajectory(T=steps2)
    t1 = time.time()
    print("Running the spin model trajectories.")
    sm_traj1 = sm.trajectory(T=steps1)
    sm_traj2 = sm.entropy_trajectory(T=steps2, s=STORE_SPIKES)
    t2 = time.time()
    print(f"Mean field: {t1 - t0:.2f}s. Spin model: {t2 - t1:.2f}s.")

    out = {
        "params": PARAMS, "ic": IC, "t_equi": T_EQUI, "t_meas": T_MEAS,
        "steps": STEPS, "N": N, "Q": mf.Q,
        "mf_traj1": mf_traj1, "mf_traj2": mf_traj2,
        "sm_traj1": sm_traj1, "sm_traj2": sm_traj2,
        "p_mf": mf.p.cpu(),                 # (M, Q) age distributions, on the mean field's grid
        "phi_mf": mf.firing_prob().cpu(),   # (M, Q) final hazards, for the stationary ISI density
        "p_sm": sm.fdist(mf.Q).cpu(),
        "roots": roots.cpu(),               # (R, M) overlaps
        "mu": mu,                           # (R,) leading growth rate of each, 1/ms
        "omega": omega,                     # (R,) and its angular frequency, rad/ms
    }
    io.save_atomic(out, CACHE)
    print(f"Saved to {CACHE}.")


# ── Figures ───────────────────────────────────────────────────────────────────

def _np(x) -> np.ndarray:
    """ Tensor or array to a plottable array, with a trailing singleton axis dropped.

    The squeeze is not cosmetic: a single-population "m" is (T, 1), and plotting it
    next to an aggregate (T,) series would otherwise need a different call. """
    if torch.is_tensor(x):
        x = x.detach().cpu().numpy()
    x = np.asarray(x)
    return x[..., 0] if x.ndim == 2 and x.shape[1] == 1 else x


MODEL_STYLES = {"Spin Model": dict(ls="-", lw=1.5), "Mean Field": dict(ls="--", lw=2)}


def _level_edges(x: np.ndarray, n: int = 80) -> np.ndarray | int:
    """ About n histogram bins whose edges sit between the levels of a quantized sample (spin
    counts are integers, so their running means take discrete values), each bin holding the
    same number of levels; n plain bins when x is not quantized. """
    lv = np.unique(np.round(x, 6))
    if len(lv) < 2 or len(lv) > 20 * n:
        return n
    q = np.median(np.diff(lv))
    w = q * max(1, int(np.ceil((lv[-1] - lv[0]) / q / n)))
    return np.arange(lv[0] - q / 2, lv[-1] + w, w)


def mf_vs_sm(r_mf: torch.Tensor, s_mf: torch.Tensor,    # (T, M) Hz and nats / neuron / s
             r_sm: torch.Tensor, s_sm: torch.Tensor,    # (T, M) the same, spins
             p_mf: torch.Tensor, p_sm: torch.Tensor,    # (M, Q) final age distributions
             dt: float,
             *,
             pops: Sequence[str],                       # (M,) names of the columns
             panels: Sequence[Sequence[str]] | None = None,  # pops drawn together; default one each
             fixed_points: Sequence[tuple[torch.Tensor, bool]] = (),  # ((M,) Hz, stable)
             title: str = "",
             n_bins: int | None = None, # phase bins of the folded cycle; default one per step
             last_ms: float = 200.0,    # window of the trace figure
             smooth_ms: float = 1.0,    # running mean drawn over the raw spin traces
             amp_tol: float = 0.05,     # mean-field peak-to-peak / mean below this: settled
             ) -> dict[str, Figure]:
    """ Four figures, keyed "cycle", "trace", "plane", "age", with one column per entry of
    `panels` (e.g. (("E", "I"), ("tot",)) overlays E and I and gives the aggregate its own):

      cycle  rate and sigma over one period, each model folded on its own cycle (phase 0 =
             upward crossing of the mean of pops[0]'s rate), the mean field in one phase bin
             per step and the spins in a quarter as many, unless n_bins sets both. When the mean field has settled
             there is no cycle, and the figure is instead histograms of the spins' smoothed r
             and sigma with the mean field's value marked.
      trace  the last `last_ms` of r and sigma, the spins raw (faint) and smoothed.
      plane  sigma against r: the folded cycles as loops (or the mean field's point), the
             smoothed spin samples behind them, the fixed points at sigma = 0 (filled when
             stable).
      age    the final age distributions. """
    panels = panels or [(p,) for p in pops]
    col = {p: j for j, p in enumerate(pops)}
    color = {p: rf.POP_COLORS.get(p, f"C{j}") for j, p in enumerate(pops)}
    S, MF, SM = MODEL_STYLES, "Mean Field", "Spin Model"
    n_smooth = max(1, round(smooth_ms / dt))
    r_sm_s, s_sm_s = an.running_mean(r_sm, n_smooth), an.running_mean(s_sm, n_smooth)
    n_mf = an.cycle_window(r_mf[:, 0], rel_tol=amp_tol)[2]
    R, SIG = "r (Hz)", "σ (nats / neuron / s)"
    figs = {}

    def grid(name, kind, nrows, height, note="", **kw):
        n = len(panels)
        fig, axs = plt.subplots(nrows, n, squeeze=False, figsize=(max(9.0, 6.0 * n), height),
                                **kw)
        fig.suptitle("\n".join(x for x in (kind, title, note) if x), fontsize=8)
        figs[name] = fig
        return axs

    def finish(ax, ylabel=None, xlabel=None, title=None):
        if ylabel: ax.set_ylabel(ylabel)
        if xlabel: ax.set_xlabel(xlabel)
        if title: ax.set_title(title)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7)

    def names(ps):
        return ", ".join(ps)

    # cycle
    folded = None
    if n_mf >= 2:
        a, b, _ = an.cycle_window(r_mf[:, 0], rel_tol=amp_tol)
        P = (b - a) * dt / n_mf
        ref_sm, P_sm, n_sm = an.noisy_cycles(r_sm[:, 0], dt, P, rel_tol=amp_tol)
        axs = grid("cycle", "Folded cycle", 2, 6.5, sharex=True,
                   note=f"mean field {n_mf} cycles of {P:.2f} ms, spins {n_sm} of {P_sm:.2f} ms")
        ref = {MF: r_mf[:, 0], SM: ref_sm}
        data = {MF: (r_mf, s_mf), SM: (r_sm, s_sm)}
        # the mean field one bin per step; the spins a quarter of that, ~4x the samples a bin
        nb = n_bins or round((b - a) / n_mf)
        nb = {MF: nb, SM: nb if n_bins else max(50, nb // 4)}
        folded = {k: [(an.phase_profile(r[:, j], ref[k], nb[k]).numpy(),
                       an.phase_profile(s[:, j], ref[k], nb[k]).numpy())
                      for j in range(len(pops))] for k, (r, s) in data.items()}
        ph = {k: (np.arange(n) + 0.5) / n for k, n in nb.items()}
        for c, ps in enumerate(panels):
            for p in ps:
                for k in (SM, MF):
                    for i in (0, 1):
                        axs[i, c].plot(ph[k], folded[k][col[p]][i], color=color[p], **S[k],
                                       label=f"{p}, {k}")
            finish(axs[0, c], R, title=f"Firing rate {names(ps)}, folded over the cycle")
            finish(axs[1, c], SIG, f"phase (0 = upward crossing of mean r_{pops[0]})",
                   f"Entropy production {names(ps)}, folded over the cycle")
    else:
        axs = grid("cycle", "Distributions (the mean field has settled)", 2, 6.5)
        for c, ps in enumerate(panels):
            for i, (x_sm, x_mf, what) in enumerate(((r_sm_s, r_mf, R), (s_sm_s, s_mf, SIG))):
                ax = axs[i, c]
                for p in ps:
                    x = _np(x_sm[:, col[p]])
                    ax.hist(x, bins=_level_edges(x), density=True, color=color[p], alpha=0.4,
                            label=f"{p}, {SM}, {smooth_ms:g} ms mean")
                    ax.axvline(float(x_mf[:, col[p]].mean()), color=color[p], **S[MF],
                               label=f"{p}, {MF}")
                finish(ax, "density", what, f"{what.split(' ')[0]} {names(ps)}")

    # trace
    axs = grid("trace", f"Last {last_ms:g} ms", 2, 6.5, sharex=True)
    n = min(len(r_mf), round(last_ms / dt))
    t = np.arange(len(r_mf) - n, len(r_mf)) * dt
    for c, ps in enumerate(panels):
        for i, (raw, smo, mf, y) in enumerate(((r_sm, r_sm_s, r_mf, R),
                                               (s_sm, s_sm_s, s_mf, SIG))):
            ax = axs[i, c]
            for p in ps:
                j = col[p]
                ax.plot(t, _np(raw[-n:, j]), color=color[p], lw=0.5, alpha=0.2)
                ax.plot(t, _np(smo[-n:, j]), color=color[p], **S[SM],
                        label=f"{p}, {SM} ({smooth_ms:g} ms mean; raw faint)")
                ax.plot(t, _np(mf[-n:, j]), color=color[p], **S[MF], label=f"{p}, {MF}")
            finish(ax, y, "time (ms)" if i == 1 else None,
                   f"{'Firing rate' if i == 0 else 'Entropy production'} {names(ps)}")

    # plane
    axs = grid("plane", "Phase plane: σ against r", 1, 5)
    for c, ps in enumerate(panels):
        ax = axs[0, c]
        for p in ps:
            j = col[p]
            ax.plot(_np(r_sm_s[:, j]), _np(s_sm_s[:, j]), ".", color=color[p], alpha=0.04,
                    ms=2)
            if folded is not None:
                for k in (SM, MF):
                    r, s = folded[k][j]
                    ax.plot(np.append(r, r[0]), np.append(s, s[0]), color=color[p], **S[k],
                            label=f"{p}, {k}, folded cycle")
            else:
                ax.plot(float(r_mf[:, j].mean()), float(s_mf[:, j].mean()), "D",
                        color=color[p], ms=7, label=f"{p}, {MF}")
            for r, stable in fixed_points:
                ax.plot(float(r[j]), 0.0, "o", ms=9, mew=2, mec="k" if stable else color[p],
                        mfc=color[p] if stable else "none", ls="none",
                        label=f"{p}, fixed point ({'stable' if stable else 'unstable'})")
        finish(ax, f"σ (nats / neuron / s)", "r (Hz)",
               f"σ against r, {names(ps)} (dots: spins, {smooth_ms:g} ms mean)")

    # age
    axs = grid("age", "Age distributions", 1, 4)
    u = _np(torch.arange(p_mf.shape[-1], dtype=torch.float64) * dt)
    for c, ps in enumerate(panels):
        for p in ps:
            for k, pk in ((SM, p_sm), (MF, p_mf)):
                axs[0, c].plot(u, _np(pk[col[p]]), color=color[p], **S[k], label=f"{p}, {k}")
        finish(axs[0, c], "p(u)", "age u (ms)", f"Firing age distribution, {names(ps)}")

    for f in figs.values():
        f.tight_layout()
    return figs


# ── Analysis & Plot ───────────────────────────────────────────────────────────

def rows(traj: dict, a: int, b: int) -> dict:
    """ rate_and_epr of each population, and of the aggregate when there are two, over steps
    [a, b). """
    out = {p: an.rate_and_epr({"m_tot": traj["m"][a:b, k], "sigma_tot": traj["sigma"][a:b, k]},
                              dt, T_ABS) for k, p in enumerate(POPS)}
    if M > 1:
        out["tot"] = an.rate_and_epr({"m_tot": traj["m_tot"][a:b],
                                      "sigma_tot": traj["sigma_tot"][a:b]}, dt, T_ABS)
    return out


if run_plot:

    if not CACHE.exists():
        raise FileNotFoundError(f"{CACHE} not found. Run the simulation first.")

    print(f"Plotting {CACHE.name}.")
    d = torch.load(CACHE, weights_only=False)
    mf_traj2, sm_traj2 = d["mf_traj2"], d["sm_traj2"]
    r_mf = mf_traj2["m"].double() / dt * 1e3       # (T, M), Hz
    r_sm = sm_traj2["m"].double() / dt * 1e3
    s_mf = mf_traj2["sigma"].double() / dt * 1e3   # (T, M), nats per neuron per s
    s_sm = sm_traj2["sigma"].double() / dt * 1e3

    if True:  # conventions table: the mean field over whole cycles of r_E, spins over all
        cyc = an.rate_and_epr({"m_tot": mf_traj2["m"][:, 0],
                               "sigma_tot": mf_traj2["sigma"][:, 0]}, dt, T_ABS, cycles=True)
        a, b, n = an.cycle_window(cyc["r"])
        out = {"Mean Field": rows(mf_traj2, a, b),
               "Spin Model": rows(sm_traj2, 0, len(r_sm))}

        # ISI CV: the mean field's from the stationary ISI density of its final hazard, only
        # when settled (on a cycle or while ringing that hazard is not an ISI distribution);
        # the spins' from recorded ISIs, only if the spikes were stored
        settled = cyc["state"] == "settled"
        edges = [0, int(POINT.get("E_ratio", 1.0) * N), N][:M + 1]
        cv = {"Mean Field": {p: an.isi_cv(d["phi_mf"][k], dt) if settled else None
                             for k, p in enumerate(POPS)},
              "Spin Model": {p: an.isi_cv_spikes(sm_traj2["s"][:, edges[k]:edges[k + 1]], dt)
                                if "s" in sm_traj2 else None
                             for k, p in enumerate(POPS)}}
        if cyc["state"] == "settling":
            cycles = f"settling ({cyc['amp_ratio']:.3f})"
        else:
            cycles = str(cyc["n_cycles"])

        print(f"\n{TITLE}")
        print(f"mean field from r_E: {cycles} cycles ({cyc['state']})")
        print(f"\n{'model':<11} {'pop':>4} {'r (Hz)':>9} {'r range (Hz)':>20} "
              f"{'σ (nats/s)':>12} {'σ/r (nats/spike)':>17} {'r·t_abs':>8} {'ISI CV':>7}")
        for k, o in out.items():
            for p, q in o.items():
                c = cv[k].get(p)
                rng = f"[{q['r_min']:.3f}, {q['r_max']:.3f}]"
                print(f"{k:<11} {p:>4} {q['r_mean']:9.3f} {rng:>20} {q['sigma_mean']:12.6g} "
                      f"{q['sigma_per_spike']:17.6g} {q['dead_frac']:8.4f} "
                      f"{'n/a' if c is None else f'{c:.4f}':>7}")

        # period against mean ISI (= 1/r_mean) per population
        per_mf = (b - a) * dt / n if n else float("nan")
        print("\nperiod vs mean ISI (1/r_mean), ms:")
        for k, o in out.items():
            for j, p in enumerate(POPS):
                per = (per_mf if k == "Mean Field" or not n
                       else an.noisy_cycles(r_sm[:, j], dt, per_mf)[1])
                how = ("whole cycles of r_E" if k == "Mean Field"
                       else "crossings of the smoothed rate")
                print(f"  {k:<11} {p}: period {per:9.3f} ({how})   mean ISI "
                      f"{1e3 / o[p]['r_mean']:9.3f}")

        print("\nmean-field fixed points (leading mode of the Jacobian):")
        for r, u, w in zip(d["roots"], d["mu"], d["omega"]):
            rates = "  ".join(f"r_{p} {r[k] / dt * 1e3:9.4f}" for k, p in enumerate(POPS))
            print(f"  {rates} Hz   μ {u:+.6f} /ms  f {abs(w) / (2 * math.pi) * 1e3:7.3f} Hz  "
                  f"({'stable' if u < 0 else 'unstable'})")

    figs = {}
    if True:  # cycle, last stretch, sigma against r, age distributions
        hz = lambda x: x.double() / dt * 1e3
        fps = [(hz(r), bool(u < 0)) for r, u in zip(d["roots"], d["mu"])]
        if M == 1:
            figs |= mf_vs_sm(r_mf, s_mf, r_sm, s_sm, d["p_mf"], d["p_sm"], dt, pops=POPS,
                                fixed_points=fps, title=TITLE)
        else:
            # E and I overlaid, the aggregate (E_ratio-weighted, as m_tot) in its own column
            e = POINT["E_ratio"]
            w = torch.tensor([e, 1 - e], dtype=torch.float64)
            tot = lambda x, x_tot: torch.cat([x, hz(x_tot)[:, None]], 1)
            ages = lambda p: torch.cat([p.double(), (w @ p.double())[None]])
            figs |= mf_vs_sm(tot(r_mf, mf_traj2["m_tot"]), tot(s_mf, mf_traj2["sigma_tot"]),
                                tot(r_sm, sm_traj2["m_tot"]), tot(s_sm, sm_traj2["sigma_tot"]),
                                ages(d["p_mf"]), ages(d["p_sm"]), dt, pops=POPS + ("tot",),
                                panels=(POPS, ("tot",)),
                                fixed_points=[(torch.cat([r, (w @ r)[None]]), s)
                                              for r, s in fps],
                                title=TITLE)

    if M == 2:  # attractor in the (r_E, r_I) plane, with the mean field's fixed points
        fig, ax = plt.subplots(figsize=(7, 6))
        ax.plot(r_sm[:, 0], r_sm[:, 1], '.', color='C0', alpha=0.15, markersize=2,
                label='Spin Model')
        ax.plot(r_mf[:, 0], r_mf[:, 1], color='C1', linewidth=1.5, label='Mean Field')
        for r, u in zip(d["roots"], d["mu"]):
            stable = u < 0
            ax.plot(r[0] / dt * 1e3, r[1] / dt * 1e3, marker='o', markersize=9, zorder=3,
                    color='k' if stable else 'C3', markerfacecolor='k' if stable else 'none',
                    linestyle='none',
                    label=f"fixed point μ={u:+.5f} /ms "
                          f"({'stable' if stable else 'unstable'})")
        ax.set_xlabel('r_E (Hz)')
        ax.set_ylabel('r_I (Hz)')
        ax.set_title(f'Attractor in the (r_E, r_I) plane\n{TITLE}', fontsize=8)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
        fig.tight_layout()
        figs["attractor"] = fig

    rf.save(figs, dir=FIG)
    if show:
        plt.show()
