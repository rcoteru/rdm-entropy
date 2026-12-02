""" dt convergence of the mean field on the E1 operating points, for both route-B kernels:
sigma, r_mean, r_max and the period at dt = 2 ... 1/32; the observed orders, the
Richardson limit, and whether poisson_logit and poisson_cloglog reach the same limit (they are
one continuous-time model under two discretization maps, so they must). """

from pathlib import Path

import matplotlib.pyplot as plt
import torch

import rdme.analysis as an
import rdme.helpers as hlp
from rdme.mean_field import RDMIsingModel

# ── Parameters ────────────────────────────────────────────────────────────────

# two of the E1 points of standalone.py, a fixed point and a cycle (single excitatory population on the Schwalger 2017 Fig. 3
# neuron with tau_s = 1 ms; J_H = 294.45 at E = 15 mV, 195.73 at E = 30 mV, dt = 0.1)
NEURON = dict(beta=0.5, theta=15.0, tau_m=20.0, u_r=0.0, tau_s=1.0, nu0=0.01, t_abs=4.0)
POINTS = {
    "E1-15-async": dict(NEURON, J=147.23, E=15.0),    # 0.5 J_H, stable fixed point
    "E1-15-cycle": dict(NEURON, J=400.0, E=15.0),     # 1.36 J_H
}

HAZARDS = ("poisson_cloglog", "poisson_logit")
IC      = "silent"
AGE_MAX = 25.0              # ms, only read by the "random" start

# numerical parameters
DTS    = (2.0, 1.0, 0.5, 0.25, 0.125, 0.0625, 0.03125)  # ms, halving; each must divide t_abs
TOL    = 1e-2
DEVICE = 'cpu'
T_EQUI, T_MEAS = 5000.0, 3000.0   # ms, as in E1_sigma_order.py
P_RANGE = (0.5, 3.0)        # an observed order outside this is "out of range"
RTOL    = 1e-5              # a sequence whose spread is below this, relative, is converged
ZERO    = 1e-6              # sigma below this many nats per spike (sigma / r_mean) is zero

run_sim  = True
run_plot = True


# ── Paths, dicts & switches ──────────────────────────────────────────────────

ROOT = Path(__file__).parents[1]
FIG  = Path(__file__).parent / "figures" / "E1-dt_convergence"
KEYS = ("m_tot", "sigma_tot")
OBS  = {"sigma": "σ (nats / neuron / s)", "r_mean": "mean r (Hz)", "r_max": "max r (Hz)",
        "period": "period (ms)"}


def params(name: str, hazard: str, dt: float) -> dict:
    return dict(POINTS[name], dt=dt, hazard=hazard)


def cache(name: str, hazard: str, dt: float) -> Path:
    return hlp.cache_path(Path(__file__).stem,
                          dict(params(name, hazard, dt), t_equi=T_EQUI, t_meas=T_MEAS,
                               tol=TOL, ic=IC, age_max=AGE_MAX),
                          tag=f"{name}-{hazard}-dt{dt:g}", root=ROOT / "cache")


# ── Simulation ────────────────────────────────────────────────────────────────

if run_sim:
    for name in POINTS:
        for hazard in HAZARDS:
            for dt in DTS:
                path = cache(name, hazard, dt)
                if path.exists():
                    continue
                print(f"Running {name}, {hazard}, dt={dt:g}.")
                p = params(name, hazard, dt)
                mf = RDMIsingModel(**p, ic=IC, age_max=AGE_MAX, tol=TOL, device=DEVICE)
                mf.trajectory(T=hlp.n_steps(T_EQUI, dt, name="T_EQUI"))
                tr = mf.entropy_trajectory(T=hlp.n_steps(T_MEAS, dt, name="T_MEAS"))
                hlp.save_atomic({"params": p, "Q": mf.Q,
                                 "traj": {k: tr[k].cpu() for k in KEYS}}, path)


# ── Analysis & Plot ───────────────────────────────────────────────────────────

if run_plot:

    FIG.mkdir(parents=True, exist_ok=True)
    lines = []

    def out(s=""):
        print(s)
        lines.append(s)

    def limit(v, atol=0.0):
        """ (Richardson limit, observed order, verdict) of a sequence at halving dt, read off
        its finest three steps: the coarse ones show the pre-asymptotic approach, which is
        printed (see orders) but does not decide the verdict. "zero" when
        every value is within atol of 0, "converged" when the spread is below RTOL relative --
        there the differences are rounding and the observed order means nothing. """
        v = v[-3:]
        if any(x != x for x in v):                 # nan: no period on a settled state
            return float("nan"), float("nan"), "n/a"
        if max(abs(x) for x in v) <= atol:
            return 0.0, float("nan"), "zero"
        if max(v) - min(v) <= RTOL * abs(v[-1]):
            return v[-1], float("nan"), "converged"
        p, why = an.observed_order(v, P_RANGE)
        lim = float("nan") if why else an.richardson(v, p_range=P_RANGE)[0]
        return lim, p, why or "ok"

    fig, axs = plt.subplots(len(POINTS), len(OBS), figsize=(4 * len(OBS), 2.6 * len(POINTS)),
                            squeeze=False)
    for i, name in enumerate(POINTS):
        out(f"=== {name}")
        V = {}
        for hazard in HAZARDS:
            V[hazard] = {k: [] for k in OBS}
            states = []
            for dt in DTS:
                d = torch.load(cache(name, hazard, dt), weights_only=False)
                tr = {k: v.double() for k, v in d["traj"].items()}
                res = an.rate_and_epr(tr, dt, NEURON["t_abs"], cycles=True)
                a, b, n = an.cycle_window(res["r"])
                V[hazard]["sigma"].append(res["sigma_mean"])
                V[hazard]["r_mean"].append(res["r_mean"])
                V[hazard]["r_max"].append(res["r_max"])
                V[hazard]["period"].append((b - a) * dt / n if n else float("nan"))
                states.append(res["state"])
            out(f"  {hazard}: states {states}")
            V[hazard]["atol"] = {k: 0.0 for k in OBS} | {"sigma": ZERO * V[hazard]["r_mean"][-1]}
            for k in OBS:
                v = V[hazard][k]
                lim, p, why = limit(v, V[hazard]["atol"][k])
                o = an.orders(torch.tensor(v, dtype=torch.float64)).tolist()
                out(f"    {k:7s} " + "  ".join(f"{x:.6g}" for x in v)
                    + f"   p {p:.2f} ({why})   dt->0 {lim:.6g}   orders "
                    + " ".join(f"{x:.2f}" for x in o))
        out("  same limit? (dt->0 of logit vs cloglog; else the finest dt)")
        for k in OBS:
            lc, _, wc = limit(V["poisson_cloglog"][k], V["poisson_cloglog"]["atol"][k])
            ll, _, wl = limit(V["poisson_logit"][k], V["poisson_logit"]["atol"][k])
            fc, fl = V["poisson_cloglog"][k][-1], V["poisson_logit"][k][-1]
            if wc == wl == "zero":
                out(f"    {k:7s} both zero (below {ZERO:g} nats per spike)")
            elif wc in ("ok", "converged") and wl in ("ok", "converged"):
                out(f"    {k:7s} rel diff of limits {(ll - lc) / lc:+.2e}")
            elif fc == fc:
                out(f"    {k:7s} rel diff at dt={DTS[-1]:g} {(fl - fc) / fc:+.2e}  "
                    f"(cloglog {wc}, logit {wl})")

        for j, (k, lab) in enumerate(OBS.items()):
            ax = axs[i, j]
            for hazard, c in zip(HAZARDS, ("C0", "C1")):
                ax.plot(DTS, V[hazard][k], "o-", color=c, label=hazard)
                lim = limit(V[hazard][k], V[hazard]["atol"][k])[0]
                if lim == lim:
                    ax.plot(0, lim, "*", color=c, ms=10)
            ax.set_xlim(left=-0.02)
            ax.grid(alpha=0.3)
            if i == 0:
                ax.set_title(lab, fontsize=10)
            if i == len(POINTS) - 1:
                ax.set_xlabel("dt (ms)")
        axs[i, 0].set_ylabel(name)
    axs[0, 0].legend(fontsize=8)
    fig.suptitle(f"E1 mean field: dt convergence of both kernels (★ = Richardson limit; "
                 f"{IC} start, T_equi {T_EQUI:g} ms, T_meas {T_MEAS:g} ms, whole cycles)",
                 fontsize=10)
    fig.tight_layout()
    fig.savefig(FIG / "dt_convergence.png", dpi=120)
    plt.close(fig)

    (FIG / "tables.txt").write_text(
        f"E1_dt_convergence.py; mean field only; {HAZARDS}; {IC} start; dt {DTS}; "
        f"T_equi {T_EQUI:g} ms, T_meas {T_MEAS:g} ms; averages over whole cycles "
        f"(analysis.cycle_window on r); orders and Richardson from analysis.observed_order / "
        f"richardson on the finest three steps with p in {P_RANGE}; converged below a relative spread of {RTOL:g}, "
        f"sigma zero below {ZERO:g} nats per spike\n\n" + "\n".join(lines) + "\n")
