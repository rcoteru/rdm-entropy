""" Mean field vs spin network for one system at a time, E1 (single excitatory population) or E-I
(two populations): the conventions table per population, the fixed points, then rate and
entropy production folded over the cycle, the last stretch of both, sigma against r and the
age distributions (plots.mf_vs_sm); for E-I also the attractor in the (r_E, r_I) plane. """

import math
import time
from pathlib import Path

import matplotlib.pyplot as plt
import torch
from scipy.sparse.linalg import ArpackNoConvergence

import rdme.analysis as an
import rdme.helpers as hlp
import rdme.plots as rp
from rdme.mean_field import RDMIsingModel, RDMWilsonCowan
from rdme.spin_model import SpinIsingModel, SpinWilsonCowan

# ── Parameters ────────────────────────────────────────────────────────────────

# Schwalger, Deger & Gerstner 2017, Fig. 3 neuron (E1): LIF with exponential escape noise,
# c = 10 Hz, Delta_u = 2 mV, u_th = 15 mV, tau_m = 20 ms, t_ref = 4 ms; reset to rest (u_r = 0)
# and exponential synapses of 3 ms (E) and 6 ms (I), Table 1
E1_NEURON = dict(beta=0.5, theta=15.0, tau_int=20.0, u_r=0.0, tau_s=3.0, nu0=0.01, t_abs=4.0)
# Fig. 5 neuron (E-I), identical for E and I: as above but Delta_u = 2.5 mV (beta = 0.4 /mV)
EI_NEURON = dict(beta_E=0.4, beta_I=0.4, theta_E=15.0, theta_I=15.0,
                 tau_int_E=20.0, tau_int_I=20.0, u_r_E=0.0, u_r_I=0.0,
                 tau_s_E=3.0, tau_s_I=6.0, nu0=0.01, t_abs=4.0)

# model points: J and the weights physical (mV ms, not divided by dt), on the rate in 1/ms;
# nu0 in 1/ms (Poisson reference rate), t_abs / tau_int / tau_s in ms, u_r in mV
E1_POINTS = {
    "default": dict(J=15.0, E=0.0, beta=6.0, theta=0.5,
                    tau_int=15.0, u_r=-15.0, tau_s=3.0,
                    nu0=1.0, t_abs=1.0),
    # Schwalger 2017 Fig. 3: uncoupled; paper reports 6.6 Hz / CV 0.66 at E = 15 mV and
    # 37 Hz / CV 0.2 at E = 30 mV
    "fig3-E15": dict(E1_NEURON, J=0.0, E=15.0),
    "fig3-E30": dict(E1_NEURON, J=0.0, E=30.0),
    # Single excitatory population on the Fig. 3 neuron; only J and E change. J is set from
    # the mean field's Hopf point J_H (leading complex pair on the unit circle, poisson_exact,
    # dt = 0.1); no fold below the half-ceiling r t_abs = 0.5 at either drive. No resolved
    # cycle preset: at 1.25, 1.5 and 1.75 J_H the mean field's sigma moves by 9-21 % from
    # dt = 0.1 to 0.05.
    # E = 15 mV: J_H = 276.64
    "E1-15-async":  dict(E1_NEURON, J=138.32, E=15.0),   # 0.5 J_H
    "E1-15-onset":  dict(E1_NEURON, J=304.31, E=15.0),   # 1.1 J_H
    "E1-15-strong": dict(E1_NEURON, J=553.29, E=15.0),   # 2 J_H; burst unresolved at dt = 0.1
    # E = 30 mV: J_H = 139.34
    "E1-30-async":  dict(E1_NEURON, J=69.67, E=30.0),    # 0.5 J_H
    "E1-30-onset":  dict(E1_NEURON, J=153.27, E=30.0),   # 1.1 J_H
    "E1-30-strong": dict(E1_NEURON, J=278.68, E=30.0),   # 2 J_H; burst unresolved at dt = 0.1
    # E-I "EI-fig5" collapsed onto one population: its neuron (Delta_u = 2.5 mV) with
    # J = w(E→E) + w(I→E) = 960 - 1200, which is what both populations receive there since
    # the neurons are identical and the rows equal
    "I1-fig5-collapsed": dict(E1_NEURON, beta=0.4, J=-240.0, E=24.0),
}

# NAMING: w_XY is X onto Y -- RDMWilsonCowan / SpinWilsonCowan store [[w_EE, w_IE],
# [w_EI, w_II]] with rows = targets -- so every weight below carries its arrow.
EI_POINTS = {
    "default": dict(w_EE=960.0, 
                    w_EI=960.0, 
                    w_IE=-1200.0, 
                    w_II=-1200.0,
                    E_exc=24.0, 
                    E_inh=24.0),
    # Schwalger 2017 Fig. 5 as published. Identical neurons and equal rows: both populations
    # get the same input, so the mean field collapses onto one population with
    # J = 960 - 1200 = -240 (E1 "I1-fig5-collapsed")
    "EI-fig5": dict(EI_NEURON,
                    w_EE=960.0,     # E→E
                    w_EI=960.0,     # E→I
                    w_IE=-1200.0,   # I→E
                    w_II=-1200.0,   # I→I
                    E_exc=24.0, E_inh=24.0),
    # E-I presets along w(E→I) through Fig. 5. Neuron, w(E→E) = 960, w(I→E) = -1200,
    # w(I→I) = -1200 and E_exc = E_inh = 24 mV all as published; only w(E→I) moves. On this
    # cut the mean field has one Hopf, at J_H = 885.98 (19.91 Hz; r_E 21.75 / r_I 18.69 Hz),
    # unstable BELOW J_H, and the cycle grows continuously from it, with the silent start and
    # a start at the fixed point agreeing everywhere (no bistability; ei_bifurcations.py and a
    # mean-field attractor map, 2026-11-19). The onset regime is narrow -- r_E max passes the
    # 1/t_abs = 250 Hz ceiling near 0.94 J_H -- so the presets are placed by behaviour, not
    # by fixed fractions of J_H. r_max is dt-resolved down to ~0.97 J_H (dt = 0.2/0.1/0.05).
    "EI-onset": dict(EI_NEURON,
                     w_EE=960.0,     # E→E
                     w_EI=875.0,     # E→I; 0.988 J_H: small cycle, r_E max ~62 Hz
                     w_IE=-1200.0,   # I→E
                     w_II=-1200.0,   # I→I
                     E_exc=24.0, E_inh=24.0),
    "EI-cycle": dict(EI_NEURON,
                     w_EE=960.0,     # E→E
                     w_EI=865.0,     # E→I; 0.976 J_H: cycle, r_E max ~100 Hz, still resolved
                     w_IE=-1200.0,   # I→E
                     w_II=-1200.0,   # I→I
                     E_exc=24.0, E_inh=24.0),
    "EI-burst": dict(EI_NEURON,
                     w_EE=960.0,     # E→E
                     w_EI=800.0,     # E→I; 0.903 J_H: bursts past the ceiling, r_max NOT
                                     # resolved in dt (428/678/1022 Hz at dt 0.2/0.1/0.05)
                     w_IE=-1200.0,   # I→E
                     w_II=-1200.0,   # I→I
                     E_exc=24.0, E_inh=24.0),
}
# the async preset is Fig. 5 itself: w(E→I) = 960 = 1.084 J_H, stable (mu = -0.0365 /ms)
EI_POINTS["EI-async"] = EI_POINTS["EI-fig5"]

# per system: the models, the presets, extra model parameters, fixed_points options, and the
# parameters shown in the title (name: label)
SYSTEMS = {
    "E1": dict(mf=RDMIsingModel, sm=SpinIsingModel, points=E1_POINTS, pops=("E",),
               extra={}, fp=dict(n_grid=2001),
               shown={k: k for k in ("J", "E", "beta", "theta", "tau_int", "u_r", "tau_s",
                                     "nu0", "t_abs")}),
    "EI": dict(mf=RDMWilsonCowan, sm=SpinWilsonCowan, points=EI_POINTS, pops=("E", "I"),
               extra=dict(E_ratio=0.8),   # excitatory fraction; in the mean field it only
                                          # weights the aggregates
               fp={},
               shown={"w_EE": "w(E→E)", "w_EI": "w(E→I)", "w_IE": "w(I→E)", "w_II": "w(I→I)",
                      "E_exc": "E_exc", "E_inh": "E_inh"}),
}

SYSTEM = "EI"           # "E1" | "EI"
NAME   = "EI-cycle"     # one of that system's points

N       = 20000     # spins in the network model
hazard  = "poisson_exact"   # "poisson_exact" | "poisson" | "bernoulli"
IC      = "silent"          # "silent" | "random", the same start for both models
AGE_MAX = 25.0              # ms, age window of the "random" start

# numerical parameters
dt     = 0.1       # ms, solver step; must divide t_abs
TOL    = 1e-2      # truncation tolerance: sets the mean field's Q and the spin EPR's lookahead
DEVICE = 'cpu'     # faster than cuda for a single system

T_EQUI, T_MEAS = 1000.0, 2000.0  # ms: equilibration, then entropy recording; T_MEAS holds
                                 # >= 30 periods on the oscillating presets
STORE_SPIKES = False   # keep the spin raster of the recording, for the spin ISI CV;
                       # int8 (T_MEAS/dt, N): 400 MB at the defaults

run_sim   = True
run_plot  = True
overwrite = False   # the hash covers every parameter,
                    # so this is only for a change to the CODE


# ── Paths, dicts & switches ──────────────────────────────────────────────────

SYS    = SYSTEMS[SYSTEM]
POINT  = SYS["points"][NAME]
POPS   = SYS["pops"]
M      = len(POPS)
PARAMS: dict = dict(POINT, **SYS["extra"], dt=dt, hazard=hazard)
STEPS  = (hlp.n_steps(T_EQUI, dt, name="T_EQUI"), hlp.n_steps(T_MEAS, dt, name="T_MEAS"))
T_ABS  = POINT["t_abs"]

TITLE = (f'{NAME}  ·  hazard={hazard}  ·  dt={dt:g}  ·  ic={IC}  —  '
         + ', '.join(f'{lab}={POINT[k]:g}' for k, lab in SYS["shown"].items()))

# the parameters name the file, so a changed parameter never reads a stale cache
CACHE = hlp.cache_path(Path(__file__).stem,
                       dict(PARAMS, N=N, t_equi=T_EQUI, t_meas=T_MEAS, tol=TOL,
                            ic=IC, age_max=AGE_MAX,
                            # only when on, so a default run still finds its existing cache
                            **({"spikes": True} if STORE_SPIKES else {})),
                       tag=f"{SYSTEM}-{NAME}-{IC}", root=Path(__file__).parents[1] / "cache")


# ── Simulation ────────────────────────────────────────────────────────────────

if run_sim and (overwrite or not CACHE.exists()):

    steps1, steps2 = STEPS

    print("Initializing models.")
    sm = SYS["sm"](N, **PARAMS, ic=IC, age_max=AGE_MAX, tol=TOL, device=DEVICE)
    mf = SYS["mf"](**PARAMS, ic=IC, age_max=AGE_MAX, tol=TOL, device=DEVICE)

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
    hlp.save_atomic(out, CACHE)
    print(f"Saved to {CACHE}.")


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
        edges = [0, int(SYS["extra"].get("E_ratio", 1.0) * N), N][:M + 1]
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

    if True:  # cycle, last stretch, sigma against r, age distributions
        hz = lambda x: x.double() / dt * 1e3
        fps = [(hz(r), bool(u < 0)) for r, u in zip(d["roots"], d["mu"])]
        if M == 1:
            rp.mf_vs_sm(r_mf, s_mf, r_sm, s_sm, d["p_mf"], d["p_sm"], dt, pops=POPS,
                        fixed_points=fps, title=TITLE)
        else:
            # E and I overlaid, the aggregate (E_ratio-weighted, as m_tot) in its own column
            e = SYS["extra"]["E_ratio"]
            w = torch.tensor([e, 1 - e], dtype=torch.float64)
            tot = lambda x, x_tot: torch.cat([x, hz(x_tot)[:, None]], 1)
            ages = lambda p: torch.cat([p.double(), (w @ p.double())[None]])
            rp.mf_vs_sm(tot(r_mf, mf_traj2["m_tot"]), tot(s_mf, mf_traj2["sigma_tot"]),
                        tot(r_sm, sm_traj2["m_tot"]), tot(s_sm, sm_traj2["sigma_tot"]),
                        ages(d["p_mf"]), ages(d["p_sm"]), dt, pops=POPS + ("tot",),
                        panels=(POPS, ("tot",)),
                        fixed_points=[(torch.cat([r, (w @ r)[None]]), s) for r, s in fps],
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

    rp.show()
