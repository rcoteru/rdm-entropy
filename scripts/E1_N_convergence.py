""" Spin network against the mean field on the E1 operating points, as N grows: r_mean, the
spread of r, the period and sigma of the spin model at N = 1e3 ... 1e5 (two seeds each),
against the mean field at the same hazard and dt, so the discretization error is common and
cancels. The mean field is the N -> infinity limit: the excess variance should fall as 1/N, and
r_mean, the period and sigma should reach the mean field's values. """

import math
from pathlib import Path

import matplotlib.pyplot as plt
import torch

import rdme.analysis as an
import rdme.helpers as hlp
from rdme.mean_field import RDMIsingModel
from rdme.spin_model import SpinIsingModel

# ── Parameters ────────────────────────────────────────────────────────────────

# two of the E1 points of standalone.py, a fixed point and a cycle (single excitatory population on the Schwalger 2017 Fig. 3
# neuron with tau_s = 1 ms; J_H = 294.45 at E = 15 mV, 195.73 at E = 30 mV, dt = 0.1)
NEURON = dict(beta=0.5, theta=15.0, tau_m=20.0, u_r=0.0, tau_s=1.0, nu0=0.01, t_abs=4.0)
POINTS = {
    "E1-15-async": dict(NEURON, J=147.23, E=15.0),    # 0.5 J_H, stable fixed point
    "E1-15-cycle": dict(NEURON, J=400.0, E=15.0),     # 1.36 J_H
}

hazard  = "poisson_cloglog"
IC      = "silent"          # the same start for both models
AGE_MAX = 25.0              # ms, only read by the "random" start

NS    = (1000, 3162, 10000, 31623, 100000)
SEEDS = (0, 1)

# numerical parameters
dt     = 0.1       # ms, shared by both models
TOL    = 1e-2      # sets the mean field's Q and the spin EPR's lookahead
T_EQUI, T_MEAS = 2000.0, 5000.0   # ms; T_MEAS long because the spin sigma is a plain average
                                  # with a partial-period phase error (~5 % at 2500 ms)
N_BLOCKS  = 50     # blocks of T_MEAS for the error bar of the spin sigma and r_mean; on a
                   # cycle at most this many, each a whole number of mean-field periods
MF_DEVICE = 'cpu'
SM_DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

run_sim  = True
run_plot = True


# ── Paths, dicts & switches ──────────────────────────────────────────────────

ROOT = Path(__file__).parents[1]
FIG  = Path(__file__).parent / "figures" / "E1-N_convergence"
T_ABS = NEURON["t_abs"]
STEPS = (hlp.n_steps(T_EQUI, dt, name="T_EQUI"), hlp.n_steps(T_MEAS, dt, name="T_MEAS"))


def params(name: str) -> dict:
    return dict(POINTS[name], dt=dt, hazard=hazard)


def cache(name: str, N: int | None = None, seed: int | None = None) -> Path:
    """ The mean field's file with N = None, a spin run's otherwise. """
    key = dict(params(name), t_equi=T_EQUI, t_meas=T_MEAS, tol=TOL, ic=IC, age_max=AGE_MAX)
    tag = f"{name}-mf" if N is None else f"{name}-N{N}-s{seed}"
    if N is not None:
        key |= dict(N=N, seed=seed)
    return hlp.cache_path(Path(__file__).stem, key, tag=tag, root=ROOT / "cache")


# ── Simulation ────────────────────────────────────────────────────────────────

def record(model, path: Path, **extra) -> None:
    model.trajectory(T=STEPS[0], pb=False)
    tr = model.entropy_trajectory(T=STEPS[1], pb=False)
    hlp.save_atomic(extra | {"m_tot": tr["m_tot"].float(), "sigma_tot": tr["sigma_tot"].float()},
                    path)


if run_sim:
    for name in POINTS:
        path = cache(name)
        if not path.exists():
            print(f"Running {name}, mean field.")
            mf = RDMIsingModel(**params(name), ic=IC, age_max=AGE_MAX, tol=TOL,
                               device=MF_DEVICE)
            record(mf, path, Q=mf.Q)
        for N in NS:
            for seed in SEEDS:
                path = cache(name, N, seed)
                if path.exists():
                    continue
                print(f"Running {name}, N={N}, seed {seed}.")
                torch.manual_seed(seed)
                sm = SpinIsingModel(N, **params(name), ic=IC, age_max=AGE_MAX, tol=TOL,
                                    device=SM_DEVICE)
                record(sm, path, N=N, seed=seed)
                del sm
                if SM_DEVICE == 'cuda':
                    torch.cuda.empty_cache()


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


def spin_row(d: dict, period_mf: float) -> dict:
    """ Plain averages over the whole recording (a noisy trace has no cycles to align to), with
    block errors; the period from the smoothed rate's crossings, hinted by the mean field's.

    On a cycle every block spans a whole number of mean-field periods: a block that does not
    samples a different slice of the cycle each time, and the block spread then measures the
    cycle's own swing rather than the noise. """
    r = d["m_tot"].double() / dt * 1e3
    s = d["sigma_tot"].double() / dt * 1e3
    L = len(r) // N_BLOCKS
    if period_mf == period_mf:
        L = round(max(1, (len(r) * dt / N_BLOCKS) // period_mf) * period_mf / dt)
    nb = len(r) // L
    blk = lambda x: float(x[:nb * L].reshape(nb, L).mean(1).std() / nb ** 0.5)
    per = (an.noisy_cycles(r, dt, period_mf)[1] if period_mf == period_mf
           else float("nan"))
    return dict(r=float(r.mean()), r_se=blk(r), var=float(r.var()), period=per,
                sigma=float(s.mean()), sigma_se=blk(s))


if run_plot:

    FIG.mkdir(parents=True, exist_ok=True)
    lines = []

    def out(s=""):
        print(s)
        lines.append(s)

    COLS = ("r", "var", "period", "sigma")
    LAB  = {"r": "mean r (Hz)", "var": "Var r (Hz²)", "period": "period (ms)",
            "sigma": "σ (nats / neuron / s)"}
    fig, axs = plt.subplots(len(POINTS), len(COLS) + 1,
                            figsize=(3.8 * (len(COLS) + 1), 2.6 * len(POINTS)), squeeze=False)

    for i, name in enumerate(POINTS):
        d = torch.load(cache(name), weights_only=False)
        res = an.rate_and_epr({"m_tot": d["m_tot"].double(),
                               "sigma_tot": d["sigma_tot"].double()}, dt, T_ABS, cycles=True)
        a, b, n = an.cycle_window(res["r"])
        MF = dict(r=res["r_mean"], var=float(res["r"][a:b].var()),
                  period=(b - a) * dt / n if n else float("nan"), sigma=res["sigma_mean"])

        S = {N: [spin_row(torch.load(cache(name, N, s), weights_only=False), MF["period"])
                 for s in SEEDS] for N in NS}
        mean = lambda N, k: sum(x[k] for x in S[N]) / len(SEEDS)
        # error of a seed-averaged value: the block errors combined, or the seed spread for
        # the variance and period, which have no block error
        se = lambda N, k: (math.sqrt(sum(x[k + "_se"] ** 2 for x in S[N])) / len(SEEDS)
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
            if MF[k] == MF[k]:
                ax.axhline(MF[k], color="k", ls="--", lw=1, label="mean field")
            ax.set_xscale("log")
            ax.grid(alpha=0.3)
            if i == 0:
                ax.set_title(LAB[k], fontsize=10)
        ax = axs[i, -1]
        ax.loglog(NS, excess.clamp_min(1e-300), "o", ms=4)
        if p_v == p_v:
            ax.loglog(NS, [a_v * N ** p_v for N in NS], "-", lw=1, label=f"N^{p_v:+.2f}")
            ax.legend(fontsize=8)
        ax.grid(alpha=0.3)
        if i == 0:
            ax.set_title("Var r − Var r_MF (Hz²)", fontsize=10)
        axs[i, 0].set_ylabel(name)
    for ax in axs[-1]:
        ax.set_xlabel("N")
    axs[0, 0].legend(fontsize=8)
    fig.suptitle(f"E1: spin network vs mean field in N  ·  {hazard}, dt = {dt:g} ms, {IC} "
                 f"start, T_equi {T_EQUI:g} ms, T_meas {T_MEAS:g} ms, seeds {SEEDS}",
                 fontsize=10)
    fig.tight_layout()
    fig.savefig(FIG / "N_convergence.png", dpi=120)
    plt.close(fig)

    (FIG / "tables.txt").write_text(
        f"E1_N_convergence.py; {hazard}; dt {dt:g} ms; {IC} start; T_equi {T_EQUI:g} ms, "
        f"T_meas {T_MEAS:g} ms; N {NS}, seeds {SEEDS}; mean field over whole cycles "
        f"(analysis.cycle_window), spins plain averages with block errors (whole mean-field periods on a cycle), spin "
        f"period from analysis.noisy_cycles; z = (sigma - sigma_MF) / se\n\n"
        + "\n".join(lines) + "\n")
