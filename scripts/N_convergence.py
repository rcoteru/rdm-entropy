""" Spin network against the mean field on the E1 operating points, as N grows: r_mean, the
spread of r, the period and sigma of the spin model at N = 1e3 ... 1e5 (two seeds each),
against the mean field at the same hazard and dt, so the discretization error is common and
cancels. The mean field is the N -> infinity limit: the excess variance should fall as 1/N, and
r_mean, the period and sigma should reach the mean field's values. 

    uv run scripts/N_convergence.py run
    uv run scripts/N_convergence.py plot

(rdme.runs.cli: `list` for the names, `-h` per subcommand for the options.) """

import math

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
    # the points' parameters in rdme.setups: no option, but in the settings, so moving a point
    # there names another cache file
    points=lambda s: {n: SETUPS[s["system"]].point(n) for n in s["preset"]},
    hazard="poisson_cloglog",
    ic="silent",                # the same start for both models
    age_max=25.0,               # ms, only read by the "random" start
    N=[1000, 3162, 10000, 31623, 100000],
    seeds=[0, 1],
    dt=0.1,                     # ms, shared by both models
    tol=1e-2,                   # sets the mean field's Q and the spin EPR's lookahead
    t_equi=10000.0,             # ms; f3fast sits on its unstable fixed point until ~5 s from
                                # the silent start, and reaches its cycle at ~6.5 s (2026-12-11)
    t_meas=5000.0,              # ms; the spin sigma is a plain average: within ~1.3 % of the
                                # mean field at 5000 ms on f3det.J.cycle, -2.5 % at 2000
    device=None,                # both models; None: the mean field on the CPU, the spins on
                                # the GPU if there is one
)
N_BLOCKS  = 50     # blocks of T_MEAS for the error bar of the spin sigma and r_mean; on a
                   # cycle at most this many, each a whole number of mean-field periods
show = False       # open the figures at the end; they are saved either way


def options(p):
    p.add_argument("--N", type=int, nargs="+", default=DEFAULTS["N"], help="spins")
    p.add_argument("--seeds", type=int, nargs="+", default=DEFAULTS["seeds"])


def units(s) -> list[tuple]:
    """ Per point the mean field, then every N and seed. """
    return [u for name in s.preset
            for u in [(name, "mf")] + [(name, N, seed) for N in s.N for seed in s.seeds]]


# ── Simulation ────────────────────────────────────────────────────────────────

def record(s, model, **extra) -> dict:
    model.trajectory(T=eq.n_steps(s.t_equi, s.dt, name="t_equi"), pb=False)
    tr = model.entropy_trajectory(T=eq.n_steps(s.t_meas, s.dt, name="t_meas"), pb=False)
    return extra | {"m_tot": tr["m_tot"].float(), "sigma_tot": tr["sigma_tot"].float()}


def compute(s, u: tuple) -> dict:
    setup = SETUPS[s.system]
    name = u[0]
    params = dict(setup.point(name), dt=s.dt, hazard=s.hazard)
    if u[1] == "mf":
        print(f"Running {name}, mean field.", flush=True)
        mf = setup.mf(**params, ic=s.ic, age_max=s.age_max, tol=s.tol,
                      device=s.device or "cpu")
        return {"run": [record(s, mf, Q=mf.Q)]}
    _, N, seed = u
    device = s.device or ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running {name}, N={N}, seed {seed}.", flush=True)
    torch.manual_seed(seed)
    sm = setup.sm(N, **params, ic=s.ic, age_max=s.age_max, tol=s.tol, device=device)
    out = record(s, sm, N=N, seed=seed)
    del sm
    if device == "cuda":
        torch.cuda.empty_cache()
    return {"run": [out]}


# ── Analysis & Plot ───────────────────────────────────────────────────────────

def power_fit(x: list[float], y: torch.Tensor) -> tuple[float, float]:
    """ (exponent, prefactor) of y ~ a x^p by least squares in log-log, over y > 0. """
    x = torch.tensor(x, dtype=torch.float64)
    ok = torch.isfinite(y) & (y > 0)
    if int(ok.sum()) < 2:
        return float("nan"), float("nan")
    A = torch.stack([x[ok].log(), torch.ones(int(ok.sum()), dtype=torch.float64)], 1)
    sol = torch.linalg.lstsq(A, y[ok].log().unsqueeze(-1)).solution
    return float(sol[0]), float(sol[1].exp())


def spin_row(d: dict, period_mf: float, dt: float) -> dict:
    """ Plain averages over the whole recording (a noisy trace has no cycles to align to), with
    block errors; the period from the smoothed rate's crossings, hinted by the mean field's.

    On a cycle every block spans a whole number of mean-field periods: a block that does not
    samples a different slice of the cycle each time, and the block spread then measures the
    cycle's own swing rather than the noise. """
    r = d["m_tot"].double() / dt * 1e3
    s = d["sigma_tot"].double() / dt * 1e3
    L = len(r) // N_BLOCKS
    if not math.isnan(period_mf):
        L = round(max(1, (len(r) * dt / N_BLOCKS) // period_mf) * period_mf / dt)
    nb = len(r) // L
    blk = lambda x: float(x[:nb * L].reshape(nb, L).mean(1).std() / nb ** 0.5)
    per = (an.noisy_cycles(r, dt, period_mf)[1] if not math.isnan(period_mf)
           else float("nan"))
    return dict(r=float(r.mean()), r_se=blk(r), var=float(r.var()), period=per,
                sigma=float(s.mean()), sigma_se=blk(s))


def plot(s, data: dict) -> None:
    POINTS = {n: SETUPS[s.system].point(n) for n in s.preset}
    NS, SEEDS, dt = tuple(s.N), tuple(s.seeds), s.dt
    hazard, IC, T_EQUI, T_MEAS = s.hazard, s.ic, s.t_equi, s.t_meas
    runs = dict(zip(units(s), data["run"]))
    lines = []

    def out(x=""):
        print(x)
        lines.append(x)

    COLS = ("r", "var", "period", "sigma")
    LAB  = {"r": "mean r (Hz)", "var": "Var r (Hz²)", "period": "period (ms)",
            "sigma": "σ (nats / neuron / s)"}
    fig, axs = plt.subplots(len(POINTS), len(COLS) + 1,
                            figsize=(3.8 * (len(COLS) + 1), 2.6 * len(POINTS)), squeeze=False)

    for i, name in enumerate(POINTS):
        d = runs[(name, "mf")]
        res = an.rate_and_epr({"m_tot": d["m_tot"].double(),
                               "sigma_tot": d["sigma_tot"].double()}, dt, POINTS[name]["t_abs"], cycles=True)
        a, b, n = an.cycle_window(res["r"])
        MF = dict(r=res["r_mean"], var=float(res["r"][a:b].var()),
                  period=(b - a) * dt / n if n else float("nan"), sigma=res["sigma_mean"])

        S = {N: [spin_row(runs[(name, N, seed)], MF["period"], dt)
                 for seed in SEEDS] for N in NS}
        mean = lambda N, k, S=S: sum(x[k] for x in S[N]) / len(SEEDS)
        # error of a seed-averaged value: the block errors combined, or the seed spread for
        # the variance and period, which have no block error
        se = lambda N, k, S=S: (math.sqrt(sum(x[k + "_se"] ** 2 for x in S[N])) / len(SEEDS)
                           if k + "_se" in S[N][0] else
                           float(torch.tensor([x[k] for x in S[N]]).std()) / len(SEEDS) ** 0.5)

        out(f"=== {name}   mean field: {res['state']}, r {MF['r']:.5g} Hz, sd "
            f"{math.sqrt(MF['var']):.5g} Hz, period {MF['period']:.5g} ms, "
            f"sigma {MF['sigma']:.6g} nats/s")
        out(f"    {'N':>7} {'r (Hz)':>10} {'rel dev':>9} {'sd (Hz)':>9} {'excess var':>11} "
            f"{'period':>9} {'rel dev':>9} {'sigma':>11} {'± se':>9} {'rel dev':>9} "
            f"{'z':>6}")
        for N in NS:
            r, sg, ss, per = mean(N, "r"), mean(N, "sigma"), se(N, "sigma"), mean(N, "period")
            rel = lambda x, y: (x - y) / y if y else float("nan")
            out(f"    {N:7d} {r:10.5g} {rel(r, MF['r']):+9.2e} {math.sqrt(mean(N, 'var')):9.4g} "
                f"{mean(N, 'var') - MF['var']:11.4g} {per:9.5g} {rel(per, MF['period']):+9.2e} "
                f"{sg:11.5g} {ss:9.2g} {rel(sg, MF['sigma']):+9.2e} "
                f"{(sg - MF['sigma']) / ss:+6.1f}")
        excess = torch.tensor([mean(N, "var") - MF["var"] for N in NS], dtype=torch.float64)
        bias = torch.tensor([abs(mean(N, "r") - MF["r"]) for N in NS], dtype=torch.float64)
        dsig = torch.tensor([abs(mean(N, "sigma") - MF["sigma"]) for N in NS],
                            dtype=torch.float64)
        p_v, a_v = power_fit(NS, excess)
        out(f"    excess var ~ N^{p_v:+.2f} (1/N wants -1);  |r - r_MF| ~ N^"
            f"{power_fit(NS, bias)[0]:+.2f};  |sigma - sigma_MF| ~ N^"
            f"{power_fit(NS, dsig)[0]:+.2f}")

        for j, k in enumerate(COLS):
            ax = axs[i, j]
            ax.errorbar(NS, [mean(N, k) for N in NS], yerr=[se(N, k) for N in NS],
                        fmt="o-", ms=4, capsize=2, label="spins")
            if not math.isnan(MF[k]):
                ax.axhline(MF[k], color="k", ls="--", lw=1, label="mean field")
            ax.set_xscale("log")
            ax.grid(alpha=0.3)
            if i == 0:
                ax.set_title(LAB[k], fontsize=10)
        ax = axs[i, -1]
        ax.loglog(NS, excess.clamp_min(1e-300), "o", ms=4)
        if not math.isnan(p_v):
            ax.loglog(NS, [a_v * N ** p_v for N in NS], "-", lw=1, label=f"N^{p_v:+.2f}")
            ax.legend(fontsize=8)
        ax.grid(alpha=0.3)
        if i == 0:
            ax.set_title("Var r − Var r_MF (Hz²)", fontsize=10)
        axs[i, 0].set_ylabel(name)
    for ax in axs[-1]:
        ax.set_xlabel("N")
    axs[0, 0].legend(fontsize=8)
    fig.suptitle(f"{s.system}: spin network vs mean field in N  ·  {hazard}, dt = {dt:g} ms, {IC} "
                 f"start, T_equi {T_EQUI:g} ms, T_meas {T_MEAS:g} ms, seeds {SEEDS}",
                 fontsize=10)
    fig.tight_layout()

    io.save_figs({"N_convergence": fig}, __file__, s.system, dpi=120)
    (io.fig_dir(__file__, s.system) / "tables.txt").write_text(
        f"N_convergence.py; {hazard}; dt {dt:g} ms; {IC} start; T_equi {T_EQUI:g} ms, "
        f"T_meas {T_MEAS:g} ms; N {NS}, seeds {SEEDS}; mean field over whole cycles "
        f"(analysis.cycle_window), spins plain averages with block errors (whole mean-field periods on a cycle), spin "
        f"period from analysis.noisy_cycles; z = (sigma - sigma_MF) / se\n\n"
        + "\n".join(lines) + "\n")
    if show:
        plt.show()


if __name__ == "__main__":
    cli.main(__file__, DEFAULTS, units=units, compute=compute, plot=plot, options=options)
