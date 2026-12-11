""" dt convergence of the mean field on the E1 operating points, for both route-B kernels:
sigma, r_mean, r_max and the period at dt = 2 ... 1/32; the observed orders, the
Richardson limit, and whether poisson_logit and poisson_cloglog reach the same limit (they are
one continuous-time model under two discretization maps, so they must).

    uv run scripts/dt_convergence.py run
    uv run scripts/dt_convergence.py plot

(rdme.runs.cli: `list` for the names, `-h` per subcommand for the options.) """

import matplotlib.pyplot as plt
import torch

import rdme.analysis as an
import rdme.equations as eq
from rdme.runs import cli, io
from rdme.setups import SYSTEMS as SETUPS

# ── Defaults ──────────────────────────────────────────────────────────────────

DEFAULTS = dict(
    system="E1",
    preset=["f3det.J.async", "f3det.J.cycle"],   # a fixed point and a cycle
    hazards=["poisson_cloglog", "poisson_logit"],
    ic="silent",
    age_max=25.0,               # ms, only read by the "random" start
    dts=[2.0, 1.0, 0.5, 0.25, 0.125, 0.0625, 0.03125],  # ms, halving; each must divide t_abs
    tol=1e-2,
    t_equi=5000.0,              # ms, as sigma_order.py runs E1
    t_meas=3000.0,
    device="cpu",
)
P_RANGE = (0.5, 3.0)        # an observed order outside this is "out of range"
RTOL    = 1e-5              # a sequence whose spread is below this, relative, is converged
ZERO    = 1e-6              # sigma below this many nats per spike (sigma / r_mean) is zero

KEYS = ("m_tot", "sigma_tot")
OBS  = {"sigma": "σ (nats / neuron / s)", "r_mean": "mean r (Hz)", "r_max": "max r (Hz)",
        "period": "period (ms)"}
show = False   # open the figures at the end; they are saved either way


def options(p):
    p.add_argument("--dts", type=float, nargs="+", default=DEFAULTS["dts"],
                   help="ms, halving, at least three; each must divide t_abs")
    p.add_argument("--hazards", nargs="+", default=DEFAULTS["hazards"],
                   choices=cli.SHARED["hazard"]["choices"])


def units(s) -> list[tuple]:
    """ One run per (point, hazard, dt). """
    if len(s.dts) < 3:
        raise SystemExit(f"--dts: at least three steps for an observed order, not {s.dts}")
    return [(name, hazard, dt) for name in s.preset for hazard in s.hazards for dt in s.dts]


# ── Simulation ────────────────────────────────────────────────────────────────

def compute(s, u: tuple) -> dict:
    name, hazard, dt = u
    setup = SETUPS[s.system]
    p = dict(setup.point(name), dt=dt, hazard=hazard)
    print(f"Running {name}, {hazard}, dt={dt:g}.", flush=True)
    mf = setup.mf(**p, ic=s.ic, age_max=s.age_max, tol=s.tol, device=s.device)
    mf.trajectory(T=eq.n_steps(s.t_equi, dt, name="t_equi"), pb=False)
    tr = mf.entropy_trajectory(T=eq.n_steps(s.t_meas, dt, name="t_meas"), pb=False)
    return {"run": [{"params": p, "Q": mf.Q, "traj": {k: tr[k].cpu() for k in KEYS}}]}


# ── Analysis & Plot ───────────────────────────────────────────────────────────

def plot(s, data: dict) -> None:
    POINTS = {n: SETUPS[s.system].point(n) for n in s.preset}
    HAZARDS, DTS = s.hazards, s.dts
    runs = dict(zip(units(s), data["run"]))
    lines = []

    def out(x=""):
        print(x)
        lines.append(x)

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
                d = runs[(name, hazard, dt)]
                tr = {k: v.double() for k, v in d["traj"].items()}
                res = an.rate_and_epr(tr, dt, POINTS[name]["t_abs"], cycles=True)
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
        # one continuous-time model under every kernel: each against the first
        h0 = HAZARDS[0]
        for h in HAZARDS[1:]:
            out(f"  same limit? (dt->0 of {h} vs {h0}; else the finest dt)")
            for k in OBS:
                lc, _, wc = limit(V[h0][k], V[h0]["atol"][k])
                ll, _, wl = limit(V[h][k], V[h]["atol"][k])
                fc, fl = V[h0][k][-1], V[h][k][-1]
                if wc == wl == "zero":
                    out(f"    {k:7s} both zero (below {ZERO:g} nats per spike)")
                elif wc in ("ok", "converged") and wl in ("ok", "converged"):
                    out(f"    {k:7s} rel diff of limits {(ll - lc) / lc:+.2e}")
                elif fc == fc:
                    out(f"    {k:7s} rel diff at dt={DTS[-1]:g} {(fl - fc) / fc:+.2e}  "
                        f"({h0} {wc}, {h} {wl})")

        for j, (k, lab) in enumerate(OBS.items()):
            ax = axs[i, j]
            for c, hazard in zip((f"C{n}" for n in range(len(HAZARDS))), HAZARDS):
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
    fig.suptitle(f"{s.system} mean field: dt convergence of each kernel (★ = Richardson limit; "
                 f"{s.ic} start, T_equi {s.t_equi:g} ms, T_meas {s.t_meas:g} ms, whole cycles)",
                 fontsize=10)
    fig.tight_layout()

    io.save_figs({"dt_convergence": fig}, __file__, s.system, dpi=120)
    (io.fig_dir(__file__, s.system) / "tables.txt").write_text(
        f"dt_convergence.py; mean field only; {tuple(HAZARDS)}; {s.ic} start; dt {tuple(DTS)}; "
        f"T_equi {s.t_equi:g} ms, T_meas {s.t_meas:g} ms; averages over whole cycles "
        f"(analysis.cycle_window on r); orders and Richardson from analysis.observed_order / "
        f"richardson on the finest three steps with p in {P_RANGE}; converged below a relative spread of {RTOL:g}, "
        f"sigma zero below {ZERO:g} nats per spike\n\n" + "\n".join(lines) + "\n")
    if show:
        plt.show()


if __name__ == "__main__":
    cli.main(__file__, DEFAULTS, units=units, compute=compute, plot=plot, options=options)
