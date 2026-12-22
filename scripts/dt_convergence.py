""" dt convergence of the mean field on the points of one system (rdme.setups), for every kernel
given: per population and, for E-I, the aggregate, sigma, r_mean and r_max, and the period of
r_E, at halving dt; the observed orders and the Richardson limits, read off the finest three
steps; whether the kernels reach the same limit (they are one continuous-time model under
different discretization maps, so they must); and per kernel and point a resolved / unresolved
verdict, from the period's order and from the per-halving increment of H_rev against
r_mean ln 2, the divergent part of the path entropies. Figures: the dt sequences of the
aggregate, and on oscillating points the phase profile of the per-step sigma at each dt.

    uv run scripts/dt_convergence.py run --system E1
    uv run scripts/dt_convergence.py plot --system E1

(rdme.runs.cli: `list` for the names, `-h` per subcommand for the options.) """

import math
from itertools import pairwise

import matplotlib.pyplot as plt
import torch

import rdme.analysis as an
import rdme.equations as eq
from rdme.runs import cli, io
from rdme.setups import SYSTEMS as SETUPS

# ── Defaults ──────────────────────────────────────────────────────────────────

# per system: the points of rdme.setups to run and the steps (ms, halving; each must divide t_abs)
RUNS = {
    "E1": dict(points=["f3det.J.async", "f3det.J.onset", "f3det.J.cycle"],
               dts=[2.0, 1.0, 0.5, 0.25, 0.125, 0.0625, 0.03125]),
    "EI": dict(points=["f5.w_EI.onset", "f5.w_EI.cycle"],
               dts=[0.2, 0.1, 0.05]),
}
DEFAULTS = dict(
    system="E1",                # "E1" | "EI"
    # the system's RUNS unless given
    preset=lambda s: RUNS[s["system"]]["points"],
    dts=lambda s: RUNS[s["system"]]["dts"],
    # the points' parameters in rdme.setups: no option, but in the settings, so moving a point
    # there names another cache file
    points=lambda s: {n: SETUPS[s["system"]].point(n) for n in s["preset"]},
    t_equi=10000.0,             # ms; f3fast sits on its unstable fixed point until ~5 s from
                                # the silent start, and reaches its cycle at ~6.5 s (2026-12-11)
    t_meas=2000.0,              # ms; sigma is averaged over whole cycles
    hazards=["poisson_cloglog", "poisson_logit"],
    ic="silent",
    age_max=25.0,               # ms, only read by the "random" start
    tol=1e-2,
    device="cpu",
)
P_RANGE = (0.5, 3.0)        # an observed order outside this is "out of range"
RTOL    = 1e-5              # a sequence whose spread is below this, relative, is converged
ZERO    = 1e-6              # sigma below this many nats per spike (sigma / r_mean) is zero
REM_TOL = 0.05              # H_rev remainder above this fraction of r_mean ln 2 is unresolved.
                            # 5 % for the presets (2026-11-19); likely lowered for the paper
AMP_TOL = 0.05              # amplitude ratio this far from 1: still settling
N_BINS  = 400               # phase bins of the profiles

KEYS = ("m", "sigma", "H_fwd", "H_rev", "m_tot", "sigma_tot", "H_fwd_tot", "H_rev_tot")
OBS  = {"sigma": "σ (nats / neuron / s)", "r_mean": "mean r (Hz)", "r_max": "max r (Hz)",
        "period": "period (ms)"}
show = False   # open the figures at the end; they are saved either way


def options(p):
    p.add_argument("--dts", type=float, nargs="+",
                   help="ms, halving, at least three; each must divide t_abs (default: the "
                        "system's)")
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

def series(tr: dict, pop: str, key: str, dt: float, pops: tuple) -> torch.Tensor:
    """ A per-step trace of one population (or the aggregate), per unit time (1/s). """
    x = tr[key + "_tot"] if pop == "tot" else tr[key][:, pops.index(pop)]
    return x.double() / dt * 1e3


def measure(tr: dict, dt: float, pops: tuple) -> dict:
    """ One run over whole cycles of r of pops[0] (one window for every population): its
    state, cycles, amplitude ratio and period, and per population the traces of r and sigma
    and the averages of sigma, r, H_fwd and H_rev, with max |H_rev - H_fwd - sigma|. """
    r0 = series(tr, pops[0], "m", dt, pops)
    a, b, n = an.cycle_window(r0)
    ratio = an.cycle_amplitude_ratio(r0)
    o = dict(n=n, ratio=ratio, period=(b - a) * dt / n if n else float("nan"),
             state="settled" if n == 0 else "cycle" if abs(ratio - 1) <= AMP_TOL
             else "settling")
    for p in pops:
        r, sg = series(tr, p, "m", dt, pops), series(tr, p, "sigma", dt, pops)
        hf, hr = series(tr, p, "H_fwd", dt, pops), series(tr, p, "H_rev", dt, pops)
        o[p] = dict(r=r, s=sg, sigma=sg[a:b].mean().item(), r_mean=r[a:b].mean().item(),
                    r_max=r[a:b].max().item(), Hf=hf[a:b].mean().item(),
                    Hr=hr[a:b].mean().item(),
                    chk=(hr[a:b] - hf[a:b] - sg[a:b]).abs().max().item())
    return o


def limit(v, atol=0.0):
    """ (Richardson limit, observed order, verdict) of a sequence at halving dt, read off its
    finest three steps: the coarse ones show the pre-asymptotic approach, which is printed (see
    orders) but does not decide the verdict. "zero" when every value is within atol of 0,
    "converged" when the spread is below RTOL relative -- there the differences are rounding
    and the observed order means nothing. """
    v = v[-3:]
    if any(math.isnan(x) for x in v):                 # nan: no period on a settled state
        return float("nan"), float("nan"), "n/a"
    if max(abs(x) for x in v) <= atol:
        return 0.0, float("nan"), "zero"
    if max(v) - min(v) <= RTOL * abs(v[-1]):
        return v[-1], float("nan"), "converged"
    p, why = an.observed_order(v, P_RANGE)
    lim = float("nan") if why else an.richardson(v, p_range=P_RANGE)[0]
    return lim, p, why or "ok"


def profile(R: dict, name: str, hazard: str, dts, pops: tuple, p0: str):
    """ sigma and r of each population against the phase of r_p0, one line per dt. """
    ph = (torch.arange(N_BINS) + 0.5) / N_BINS
    fig, axs = plt.subplots(2, len(pops), sharex=True, squeeze=False,
                            figsize=(6 * len(pops), 7))
    for j, p in enumerate(pops):
        for dt in dts:
            r0 = R[dt][p0]["r"]
            axs[0, j].plot(ph, an.phase_profile(R[dt][p]["s"], r0, N_BINS),
                           label=f"dt = {dt:g} ms")
            axs[1, j].plot(ph, an.phase_profile(R[dt][p]["r"], r0, N_BINS),
                           label=f"dt = {dt:g} ms")
        axs[0, j].set_title(f"{name}, {hazard}, {p}: per-step σ against the phase of r_{p0} "
                            f"({N_BINS} bins; diagnostic only)", fontsize=8)
        axs[0, j].set_ylabel("σ per unit time (nats / neuron / s)")
        axs[1, j].set_ylabel(f"r_{p} (Hz)")
        axs[1, j].set_xlabel(f"phase (0 = upward crossing of mean r_{p0})")
    for ax in axs.flat:
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.tight_layout()
    return fig


def paper(V: dict, dts, hazards, pop: str, dt_mark: float = 0.1):
    """ The figure for the paper: per point (one panel each), the relative error of sigma
    (solid) and of the mean rate (dashed) against dt, log-log, each kernel against its own
    Richardson limit (limit). Where sigma's limit is zero (a fixed point) sigma / r_mean is
    drawn instead, in nats per spike. Guides proportional to dt and dt^2; dt_mark, the step of
    the sweeps and maps, as a vertical line. V[name][hazard][pop] as plot builds it. """
    colors = {"cloglog": "#0072B2", "logit": "#D55E00"}      # Okabe-Ito blue, vermillion
    d = torch.tensor(dts, dtype=torch.float64)
    with plt.rc_context(io.PAPER_RC):
        fig, axs = plt.subplots(1, len(V), figsize=(6.0, 2.3), sharex=True,
                                constrained_layout=True, squeeze=False)
        axs = axs[0]
        for ax, (name, Vn) in zip(axs, V.items()):
            lo = []
            for hazard in hazards:
                v, kern = Vn[hazard][pop], hazard.removeprefix("poisson_")
                c, face = colors[kern], colors[kern] if kern == "cloglog" else "white"
                for k, ls in (("sigma", "-"), ("r_mean", "--")):
                    x = torch.tensor(v[k], dtype=torch.float64)
                    lim, _, why = limit(v[k], v["atol"][k])
                    if why == "zero":                   # a fixed point: sigma per spike
                        err = x.abs() / torch.tensor(v["r_mean"], dtype=torch.float64)
                    else:
                        err = (x - lim).abs() / abs(lim)
                    ok = err > 0                        # the limit itself, when converged
                    ax.plot(d[ok], err[ok], ls, marker="o", color=c, mfc=face, mew=0.8)
                    lo.append(float(err[ok].min()))
            # guides from the finest step over two halvings, below the data
            g = d[-3:]
            y0 = min(lo) / 12
            for q, va in ((1, "top"), (2, "bottom")):
                ax.plot(g, y0 * (g / g[-1]) ** q, ":", color="0.4", lw=0.8)
                ax.text(g[0], y0 * (g[0] / g[-1]) ** q,
                        r" $\propto\Delta t$" if q == 1 else r" $\propto\Delta t^2$",
                        fontsize=6, color="0.3", va=va, ha="left")
            if any(limit(Vn[h][pop]["sigma"], Vn[h][pop]["atol"]["sigma"])[2] == "zero"
                   for h in hazards):
                ax.text(0.04, 0.5, "σ: per spike, σ / r̄\n(nats; limit 0)", fontsize=6,
                        color="0.3", transform=ax.transAxes, va="center")
            ax.axvline(dt_mark, color="0.7", lw=0.6, zorder=0)
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.set_xticks([1 / 32, 1 / 8, 1 / 2, 2], ["1/32", "1/8", "1/2", "2"])
            ax.minorticks_off()
            ax.set_xticks([], minor=True)
            ax.set_title(name.rsplit(".", 1)[-1])
            ax.set_xlabel(r"$\Delta t$ (ms)")
        axs[0].set_ylabel(r"relative error $|X - X^*|\,/\,X^*$")
        H = [plt.Line2D([], [], color=colors[k], marker="o", ls="none",
                        mfc=colors[k] if k == "cloglog" else "white", label=k)
             for k in (h.removeprefix("poisson_") for h in hazards)]
        S = [plt.Line2D([], [], color="k", ls=ls, label=lab)
             for ls, lab in (("-", r"$\sigma$"), ("--", r"$\bar r$"))]
        fig.legend(handles=H + S, frameon=False, loc="outside upper center", ncol=4,
                   handlelength=1.6)
    return fig


def plot(s, data: dict) -> None:
    SETUP = SETUPS[s.system]
    POINTS = {n: SETUP.point(n) for n in s.preset}
    HAZARDS, DTS = s.hazards, s.dts
    POPS = SETUP.pops + (("tot",) if len(SETUP.pops) > 1 else ())
    P0, AGG = POPS[0], POPS[-1]   # P0's cycles set the window and the phase; AGG is drawn
    runs = dict(zip(units(s), data["run"]))
    figs, lines, VV = {}, [], {}

    def out(x=""):
        print(x)
        lines.append(x)

    def row(label, v, atol=0.0, extra=""):
        lim, p, why = limit(v, atol)
        o = an.orders(torch.tensor(v, dtype=torch.float64)).tolist()
        out(f"    {label:<7} " + "  ".join(f"{x:.6g}" for x in v)
            + f"   p {p:.2f} ({why})   dt->0 {lim:.6g}{extra}   orders "
            + " ".join(f"{x:.2f}" for x in o))

    fig, axs = plt.subplots(len(POINTS), len(OBS), figsize=(4 * len(OBS), 2.6 * len(POINTS)),
                            squeeze=False)
    for i, name in enumerate(POINTS):
        out(f"=== {name}   dt {' '.join(f'{dt:g}' for dt in DTS)}")
        V = {}          # hazard: population: observable: values at DTS
        for hazard in HAZARDS:
            R = {dt: measure(runs[(name, hazard, dt)]["traj"], dt, POPS) for dt in DTS}
            out(f"  {hazard}: states {[R[dt]['state'] for dt in DTS]}  cycles of r_{P0} "
                f"{[R[dt]['n'] for dt in DTS]}  amp ratio "
                f"{[round(R[dt]['ratio'], 4) for dt in DTS]}  max|H_rev - H_fwd - sigma| "
                f"{max(R[dt][p]['chk'] for dt in DTS for p in POPS):.2e} nats/s")
            pr = [R[dt]["period"] for dt in DTS]
            row("period", pr)
            why_per = limit(pr)[2]
            unresolved = ([] if why_per in ("ok", "converged", "n/a")
                          else [f"period order {why_per}"])
            V[hazard] = {}
            for p in POPS:
                out(f"   [{p}]")
                v = {k: [R[dt][p][k] for dt in DTS] for k in ("sigma", "r_mean", "r_max")}
                v["period"] = pr
                v["atol"] = {k: 0.0 for k in OBS} | {"sigma": ZERO * v["r_mean"][-1]}
                V[hazard][p] = v
                ext = [an.richardson(v["sigma"], p=q, p_range=P_RANGE)[0] for q in (1, 2)]
                row("sigma", v["sigma"], v["atol"]["sigma"],
                    f" (p=1 {ext[0]:.6g}, p=2 {ext[1]:.6g})")
                row("r_mean", v["r_mean"])
                row("r_max", v["r_max"])
                # the divergent part of the path entropies: r_mean ln 2 per halving
                rem = []
                for c, f in pairwise(DTS):
                    rl = R[f][p]["r_mean"] * math.log(2)
                    dHf, dHr = R[f][p]["Hf"] - R[c][p]["Hf"], R[f][p]["Hr"] - R[c][p]["Hr"]
                    rem.append(dHr - rl)
                    out(f"    H {c:g}->{f:g}: dH_fwd {dHf:+.5g}  dH_rev {dHr:+.5g}  r_mean ln2 "
                        f"{rl:.5g}  remainders fwd {dHf - rl:+.5g}  rev {dHr - rl:+.5g}")
                rl = R[DTS[-1]][p]["r_mean"] * math.log(2)
                if rem[-1] > REM_TOL * rl:
                    unresolved.append(f"{p}: dH_rev - r_mean ln 2 = {rem[-1]:+.4g} > "
                                      f"{REM_TOL:g} r_mean ln 2 at the finest halving")
            out(f"  {hazard} verdict: "
                + (f"UNRESOLVED ({'; '.join(unresolved)})" if unresolved else "resolved"))

            # where in the cycle sigma sits, per population; diagnostic only
            if all(R[dt]["n"] for dt in DTS):
                figs[f"{name}-{hazard}"] = profile(R, name, hazard, DTS, SETUP.pops, P0)

        # one continuous-time model under every kernel: each against the first
        h0 = HAZARDS[0]
        for h in HAZARDS[1:]:
            out(f"  same limit? (dt->0 of {h} vs {h0}; else the finest dt)")
            for p in POPS:
                for k in OBS:
                    lc, _, wc = limit(V[h0][p][k], V[h0][p]["atol"][k])
                    ll, _, wl = limit(V[h][p][k], V[h][p]["atol"][k])
                    fc, fl = V[h0][p][k][-1], V[h][p][k][-1]
                    lab = f"{p} {k}"
                    if wc == wl == "zero":
                        out(f"    {lab:<10} both zero (below {ZERO:g} nats per spike)")
                    elif wc in ("ok", "converged") and wl in ("ok", "converged"):
                        out(f"    {lab:<10} rel diff of limits {(ll - lc) / lc:+.2e}")
                    elif not math.isnan(fc):
                        out(f"    {lab:<10} rel diff at dt={DTS[-1]:g} {(fl - fc) / fc:+.2e}  "
                            f"({h0} {wc}, {h} {wl})")

        for j, (k, lab) in enumerate(OBS.items()):
            ax = axs[i, j]
            for c, hazard in zip((f"C{n}" for n in range(len(HAZARDS))), HAZARDS):
                v = V[hazard][AGG]
                ax.plot(DTS, v[k], "o-", color=c, label=hazard)
                lim = limit(v[k], v["atol"][k])[0]
                if not math.isnan(lim):
                    ax.plot(0, lim, "*", color=c, ms=10)
            ax.set_xlim(left=-0.02)
            ax.grid(alpha=0.3)
            if i == 0:
                ax.set_title(lab, fontsize=10)
            if i == len(POINTS) - 1:
                ax.set_xlabel("dt (ms)")
        axs[i, 0].set_ylabel(name)
        VV[name] = V
    axs[0, 0].legend(fontsize=8)
    fig.suptitle(f"{s.system} mean field, population {AGG}: dt convergence of each kernel "
                 f"(★ = Richardson limit; {s.ic} start, T_equi {s.t_equi:g} ms, T_meas "
                 f"{s.t_meas:g} ms, whole cycles of r_{P0})", fontsize=10)
    fig.tight_layout()

    io.save_figs({"dt_convergence": fig} | figs, __file__, s.system, dpi=120)
    io.save_figs({"dt_convergence_paper": paper(VV, DTS, HAZARDS, AGG)}, __file__, s.system,
                 ext="pdf")
    (io.fig_dir(__file__, s.system) / "tables.txt").write_text(
        f"dt_convergence.py, {s.system}; mean field only; {tuple(HAZARDS)}; {s.ic} start; "
        f"dt {tuple(DTS)}; T_equi {s.t_equi:g} ms, T_meas {s.t_meas:g} ms; averages over whole "
        f"cycles of r_{P0} (analysis.cycle_window); orders and Richardson from "
        f"analysis.observed_order / richardson on the finest three steps with p in {P_RANGE}; "
        f"converged below a relative spread of {RTOL:g}, sigma zero below {ZERO:g} nats per "
        f"spike; unresolved if the period's order is out of range or changes sign, or if a "
        f"population's H_rev grows faster than r_mean ln 2 by more than {REM_TOL:g} r_mean ln 2 "
        f"at the finest halving\n\n" + "\n".join(lines) + "\n")
    if show:
        plt.show()


if __name__ == "__main__":
    cli.main(__file__, DEFAULTS, units=units, compute=compute, plot=plot, options=options)
