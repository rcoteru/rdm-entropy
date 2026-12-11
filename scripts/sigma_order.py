""" Convergence order of the mean field's sigma in dt, on the oscillating points of one system
(rdme.setups): per population and, for E-I, the aggregate, sigma, r_mean, r_max and the period
at halving dt (by default 0.2, 0.1, 0.05), the observed orders and the Richardson values of
sigma; the per-halving increments of H_fwd and H_rev against r_mean ln 2, and from them a
resolved / unresolved verdict per point; and the phase profile of the per-step sigma. 

    uv run scripts/sigma_order.py run --system E1
    uv run scripts/sigma_order.py plot --system E1

(rdme.runs.cli: `list` for the names, `-h` per subcommand for the options.) """

import math

import matplotlib.pyplot as plt
import torch

import rdme.analysis as an
import rdme.equations as eq
from rdme.runs import cli, io
from rdme.setups import SYSTEMS as SETUPS

# ── Defaults ──────────────────────────────────────────────────────────────────

# per system: the points of rdme.setups to run, and the run lengths (T_equi, T_meas), ms
RUNS = {
    "E1": dict(points=["f3det.J.onset", "f3det.J.cycle"],
               t=(5000.0, 3000.0)),
    "EI": dict(points=["f5.w_EI.onset", "f5.w_EI.cycle"],
               t=(1000.0, 2000.0)),
}
DEFAULTS = dict(
    system="E1",                # "E1" | "EI"
    # the system's RUNS unless given
    preset=lambda s: RUNS[s["system"]]["points"],
    t_equi=lambda s: RUNS[s["system"]]["t"][0],
    t_meas=lambda s: RUNS[s["system"]]["t"][1],
    hazard="poisson_cloglog",
    ic="silent",
    age_max=25.0,               # ms, only read by the "random" start
    dts=[0.2, 0.1, 0.05],       # ms, halving; each must divide t_abs
    tol=1e-2,
    device="cpu",
)
N_BINS  = 400               # phase bins of the profiles
P_RANGE = (0.5, 3.0)        # an observed order outside this is "out of range"
REM_TOL = 0.05              # H_rev remainder above this fraction of r_mean ln 2 is unresolved.
                            # 5 % for the presets (2026-11-19); likely lowered for the paper

KEYS = ("m", "sigma", "H_fwd", "H_rev", "m_tot", "sigma_tot", "H_fwd_tot", "H_rev_tot")
show = False   # open the figures at the end; they are saved either way


def options(p):
    p.add_argument("--dts", type=float, nargs="+", default=DEFAULTS["dts"],
                   help="ms, halving, at least three; each must divide t_abs")


def units(s) -> list[tuple]:
    """ One run per (point, dt). """
    if len(s.dts) < 3:
        raise SystemExit(f"--dts: at least three steps for an observed order, not {s.dts}")
    return [(name, dt) for name in s.preset for dt in s.dts]


# ── Simulation ────────────────────────────────────────────────────────────────

def compute(s, u: tuple) -> dict:
    name, dt = u
    setup = SETUPS[s.system]
    p = dict(setup.point(name), dt=dt, hazard=s.hazard)
    print(f"Running {name} at dt={dt:g}.", flush=True)
    mf = setup.mf(**p, ic=s.ic, age_max=s.age_max, tol=s.tol, device=s.device)
    mf.trajectory(T=eq.n_steps(s.t_equi, dt, name="t_equi"), pb=False)
    tr = mf.entropy_trajectory(T=eq.n_steps(s.t_meas, dt, name="t_meas"), pb=False)
    return {"run": [{"params": p, "Q": mf.Q, "traj": {k: tr[k].cpu() for k in KEYS}}]}


# ── Analysis & Plot ───────────────────────────────────────────────────────────

def series(tr: dict, pop: str, key: str, dt: float, pops: tuple) -> torch.Tensor:
    """ A per-step trace of one population (or the aggregate), per unit time (1/s). """
    x = tr[key + "_tot"] if pop == "tot" else tr[key][:, pops.index(pop)]
    return x.double() / dt * 1e3


def plot(s, data: dict) -> None:
    SYSTEM, SETUP, DTS = s.system, SETUPS[s.system], s.dts
    hazard, IC, T_EQUI, T_MEAS = s.hazard, s.ic, s.t_equi, s.t_meas
    POINTS = {n: SETUP.point(n) for n in s.preset}
    POPS = SETUP.pops + (("tot",) if len(SETUP.pops) > 1 else ())
    runs = dict(zip(units(s), data["run"]))
    series_ = lambda tr, pop, key, dt: series(tr, pop, key, dt, POPS)
    # a sequence at the steps DTS, and its successive differences
    at = lambda v: "  ".join(f"dt={dt:g} {x:.6g}" for dt, x in zip(DTS, v))
    diffs = lambda v: ", ".join(f"{a - b:+.4g}" for a, b in zip(v, v[1:]))
    figs = {}
    lines = []
    P0 = POPS[0]    # the population whose cycles set the window and the phase

    def out(x=""):
        print(x)
        lines.append(x)

    for name in POINTS:
        R = {}
        for dt in DTS:
            tr = runs[(name, dt)]["traj"]
            # whole cycles of r_E, one window for every population
            a, b, n = an.cycle_window(series_(tr, P0, "m", dt))
            R[dt] = {"n": n, "ratio": an.cycle_amplitude_ratio(series_(tr, P0, "m", dt)),
                     "per": (b - a) * dt / n if n else float("nan")}
            for p in POPS:
                r, sg = series_(tr, p, "m", dt), series_(tr, p, "sigma", dt)
                hf, hr = series_(tr, p, "H_fwd", dt), series_(tr, p, "H_rev", dt)
                R[dt][p] = dict(r=r, s=sg, rbar=r[a:b].mean().item(), rmax=r[a:b].max().item(),
                                sig=sg[a:b].mean().item(), Hf=hf[a:b].mean().item(),
                                Hr=hr[a:b].mean().item(),
                                chk=(hr[a:b] - hf[a:b] - sg[a:b]).abs().max().item())

        pr = [R[dt]["per"] for dt in DTS]
        p_per, why_per = an.observed_order(pr, P_RANGE)
        out(f"=== {name}   cycles of r_{P0} {[R[dt]['n'] for dt in DTS]}  "
            f"amp ratio {[round(R[dt]['ratio'], 4) for dt in DTS]}  "
            f"max|H_rev - H_fwd - sigma| "
            f"{max(R[dt][p]['chk'] for dt in DTS for p in POPS):.2e} nats/s")
        out(f"  period (ms)  {at(pr)}   p = {p_per:.3f} {why_per}  (diffs {diffs(pr)})")
        unresolved = [f"period order {why_per}"] if why_per else []
        for p in POPS:
            out(f"  [{p}]")
            for lab, key in (("sigma (nats/s)", "sig"), ("r_mean (Hz)", "rbar"),
                             ("r_max (Hz)", "rmax")):
                v = [R[dt][p][key] for dt in DTS]
                o, why = an.observed_order(v, P_RANGE)
                out(f"    {lab:<15} {at(v)}   p = {o:.3f} {why}  (diffs {diffs(v)})")
            sig = [R[dt][p]["sig"] for dt in DTS]
            o, why = an.observed_order(sig, P_RANGE)
            if why:
                out(f"    Richardson: not asymptotic ({why})")
            else:
                ext = {q: an.richardson(sig, p=q, p_range=P_RANGE)[0] for q in (o, 1, 2)}
                out(f"    Richardson sigma ({DTS[-2]:g}, {DTS[-1]:g}): observed p {ext[o]:.6g}   "
                    f"p=1 {ext[1]:.6g}   p=2 {ext[2]:.6g}")
            # the divergent part of the path entropies: r_mean ln 2 per halving
            rem = []
            for c, f in zip(DTS, DTS[1:]):
                rl = R[f][p]["rbar"] * math.log(2)
                dHf = R[f][p]["Hf"] - R[c][p]["Hf"]
                dHr = R[f][p]["Hr"] - R[c][p]["Hr"]
                rem.append(dHr - rl)
                out(f"    H {c:g}->{f:g}: dH_fwd {dHf:+.5g}  dH_rev {dHr:+.5g}  r_mean ln2 "
                    f"{rl:.5g}  remainders fwd {dHf - rl:+.5g}  rev {dHr - rl:+.5g}")
            rl = R[DTS[-1]][p]["rbar"] * math.log(2)
            if rem[-1] > REM_TOL * rl:
                unresolved.append(f"{p}: dH_rev - r_mean ln 2 = {rem[-1]:+.4g} > {REM_TOL:g} "
                                  f"r_mean ln 2 (remainders "
                                  f"{', '.join(f'{x:+.4g}' for x in rem)})")
        out(f"  verdict: {'UNRESOLVED (' + '; '.join(unresolved) + ')' if unresolved else 'resolved'}")

        # where in the cycle sigma sits, per population; diagnostic only
        if all(R[dt]["n"] for dt in DTS):
            ph = (torch.arange(N_BINS) + 0.5) / N_BINS
            fig, axs = plt.subplots(2, len(SETUP.pops), sharex=True, squeeze=False,
                                    figsize=(6 * len(SETUP.pops), 7))
            for j, p in enumerate(SETUP.pops):
                for dt in DTS:
                    r0 = R[dt][P0]["r"]
                    axs[0, j].plot(ph, an.phase_profile(R[dt][p]["s"], r0, N_BINS),
                                   label=f"dt = {dt:g} ms")
                    axs[1, j].plot(ph, an.phase_profile(R[dt][p]["r"], r0, N_BINS),
                                   label=f"dt = {dt:g} ms")
                axs[0, j].set_title(f"{name}, {p}: per-step σ against the phase of r_{P0} "
                                    f"({N_BINS} bins; diagnostic only)", fontsize=8)
                axs[0, j].set_ylabel("σ per unit time (nats / neuron / s)")
                axs[1, j].set_ylabel(f"r_{p} (Hz)")
                axs[1, j].set_xlabel(f"phase (0 = upward crossing of mean r_{P0})")
            for ax in axs.flat:
                ax.grid(alpha=0.3)
                ax.legend(fontsize=8)
            fig.tight_layout()
            figs[name] = fig

    io.save_figs(figs, __file__, SYSTEM, dpi=120)
    (io.fig_dir(__file__, SYSTEM) / "tables.txt").write_text(
        f"sigma_order.py, {SYSTEM}; mean field only; {hazard}; {IC} start; T_equi {T_EQUI:g} ms, "
        f"T_meas {T_MEAS:g} ms; averages over whole cycles of r_{P0} (analysis.cycle_window); "
        f"unresolved if the period's order is outside {P_RANGE} or the sign changes, or if a "
        f"population's H_rev grows faster than r_mean ln 2 by more than {REM_TOL:g} r_mean ln 2 "
        f"at the finer halving (the E1 cycle points have remainders from -4.5 % to +1 %)\n\n"
        + "\n".join(lines) + "\n")
    if show:
        plt.show()


if __name__ == "__main__":
    cli.main(__file__, DEFAULTS, units=units, compute=compute, plot=plot, options=options)
