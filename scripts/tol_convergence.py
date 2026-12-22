""" Truncation convergence of the mean field on the points of one system (rdme.setups): the
age grid ends where the survival falls below tol (it sets Q), and a batch pads every member to
its largest Q, so a map's numbers depend on tol and, slightly, on the tile. Per point, alone,
at decreasing tol: per population and, for E-I, the aggregate, sigma, r_mean and r_max, and
the period of the first population, each against its value at the finest tol. Padding only
adds age bins past tol's, so where these converge in tol the padding of a batch cannot move
them either.

    uv run scripts/tol_convergence.py run --system E1
    uv run scripts/tol_convergence.py plot --system E1

(rdme.runs.cli: `list` for the names, `-h` per subcommand for the options.) """

import matplotlib.pyplot as plt
import torch

import rdme.analysis as an
import rdme.equations as eq
from rdme.runs import cli, io
from rdme.setups import SYSTEMS as SETUPS

# ── Defaults ──────────────────────────────────────────────────────────────────

# per system, the points of rdme.setups to run: the corners of its maps
POINTS = {
    "E1": ["f3det.J.async", "f3det.J.cycle", "f3fast.J.cycle", "f3fast.J.burst",
           "f3fast.J.beating", "f3fast"],
    "EI": ["f5.w_EI.cycle", "f5chaos"],
}
DEFAULTS = dict(
    system="E1",                # "E1" | "EI"
    preset=lambda s: POINTS[s["system"]],
    # the points' parameters in rdme.setups: no option, but in the settings, so moving a point
    # there names another cache file
    points=lambda s: {n: SETUPS[s["system"]].point(n) for n in s["preset"]},
    tols=[1e-1, 3e-2, 1e-2, 3e-3, 1e-3, 1e-4],  # decreasing; the last is the reference
    hazard="poisson_cloglog",
    ic="silent",
    dt=0.1,                     # ms
    t_equi=10000.0,             # ms, as the maps
    t_meas=2000.0,              # ms; sigma is averaged over whole cycles
    device="cpu",               # faster than cuda for a single system
)
KEYS = ("m", "sigma", "m_tot", "sigma_tot")
OBS = {"sigma": "σ", "r_mean": "mean r", "r_max": "max r", "period": "period"}
ZERO  = 1e-6    # sigma below this many nats per spike (sigma / r_mean) at the finest tol is
                # zero, as in dt_convergence: then sigma / r_mean itself is drawn
FLOOR = 1e-16   # differences of exactly zero are drawn here, at rounding level
show = False   # open the figures at the end; they are saved either way


def options(p):
    p.add_argument("--tols", type=float, nargs="+", default=DEFAULTS["tols"],
                   help="decreasing; the last is the reference")


def units(s) -> list[tuple]:
    """ One run per (point, tol). """
    return [(name, tol) for name in s.preset for tol in s.tols]


# ── Simulation ────────────────────────────────────────────────────────────────

def compute(s, u: tuple) -> dict:
    name, tol = u
    setup = SETUPS[s.system]
    print(f"Running {name}, tol = {tol:g}.", flush=True)
    mf = setup.mf(**setup.point(name), dt=s.dt, hazard=s.hazard, ic=s.ic, tol=tol,
                  device=s.device)
    mf.trajectory(T=eq.n_steps(s.t_equi, s.dt, name="t_equi"), pb=False)
    tr = mf.entropy_trajectory(T=eq.n_steps(s.t_meas, s.dt, name="t_meas"), pb=False)
    return {"run": [{"Q": mf.Q, "traj": {k: tr[k].cpu() for k in KEYS}}]}


# ── Analysis & Plot ───────────────────────────────────────────────────────────

def measure(tr: dict, dt: float, npop: int) -> dict:
    """ Over whole cycles of the first population (analysis.cycle_summary): per population and
    the aggregate (with more than one), sigma, r_mean and r_max; the period. """
    r, sg = an.per_second({k: v[None] for k, v in tr.items()}, dt)
    o = an.cycle_summary(r, sg, dt)
    out = {k: o[k][0].tolist() for k in ("sigma", "r_mean", "r_max")}
    out["period"] = [float(o["period"][0])] * r.shape[-1]
    return out


def plot(s, data: dict) -> None:
    setup = SETUPS[s.system]
    pops = setup.pops + (("tot",) if len(setup.pops) > 1 else ())
    runs = dict(zip(units(s), data["run"]))
    tols = torch.tensor(s.tols, dtype=torch.float64)
    lines = []

    def out(x=""):
        print(x)
        lines.append(x)

    fig, axs = plt.subplots(1, len(s.preset), figsize=(3.6 * len(s.preset), 3.6), sharey=True,
                            squeeze=False)
    for ax, name in zip(axs[0], s.preset):
        M = [measure(runs[(name, t)]["traj"], s.dt, len(setup.pops)) for t in s.tols]
        Q = [runs[(name, t)]["Q"] for t in s.tols]
        out(f"=== {name}   tol {' '.join(f'{t:g}' for t in s.tols)}   Q {Q}")
        for j, p in enumerate(pops):
            for k, lab in OBS.items():
                if k == "period" and j:
                    continue
                v = torch.tensor([m[k][j] for m in M], dtype=torch.float64)
                if v.isnan().all():                             # no period: a fixed point
                    continue
                r = torch.tensor([m["r_mean"][j] for m in M], dtype=torch.float64)
                zero = k == "sigma" and abs(float(v[-1])) <= ZERO * float(r[-1])
                # against the finest tol; where sigma's limit is zero, sigma per spike itself
                err = v.abs() / r if zero else (v - v[-1]).abs() / v[-1].abs()
                out(f"  {p:<4} {lab:<7} " + "  ".join(f"{x:.6g}" for x in v.tolist())
                    + ("   per spike (limit 0) " if zero else "   rel diff to the finest ")
                    + " ".join(f"{x:.1e}" for x in (err if zero else err[:-1]).tolist()))
                if p == pops[-1] or (k == "period" and j == 0):
                    n = len(err) if zero else len(err) - 1
                    ax.plot(tols[:n], err[:n].clamp(min=FLOOR), "o-" if k == "sigma" else "s--",
                            label=("σ / r̄ (nats / spike; limit 0)" if zero else lab)
                            + (f" ({p})" if k != "period" and len(pops) > 1 else ""))
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.invert_xaxis()
        ax.axvline(1e-2, color="0.7", lw=0.6, zorder=0)
        ax.axhspan(FLOOR / 2, 1e-13, color="0.92", zorder=0)
        ax.set_ylim(bottom=FLOOR / 2)
        ax.set_title(name, fontsize=9)
        ax.legend(fontsize=6, loc="upper right")
        ax.set_xlabel("tol")
        ax.grid(alpha=0.3)
    axs[0, 0].set_ylabel(f"relative difference to tol = {s.tols[-1]:g}")
    fig.suptitle(f"{s.system} mean field: truncation convergence, each point alone  ·  "
                 f"{s.hazard}, dt = {s.dt:g} ms, {s.ic} start, T_equi {s.t_equi:g} + T_meas "
                 f"{s.t_meas:g} ms, whole cycles  ·  grey line: the maps' tol; shaded: rounding "
                 f"level (exact agreement drawn at {FLOOR:g})", fontsize=9)
    fig.tight_layout()
    io.save_figs({"tol_convergence": fig}, __file__, s.system, dpi=120)
    (io.fig_dir(__file__, s.system) / "tables.txt").write_text(
        f"tol_convergence.py, {s.system}; mean field, each point alone; {s.hazard}, dt "
        f"{s.dt:g}, {s.ic} start, T_equi {s.t_equi:g} + T_meas {s.t_meas:g} ms; averages over "
        f"whole cycles (analysis.cycle_summary)\n\n" + "\n".join(lines) + "\n")
    if show:
        plt.show()


if __name__ == "__main__":
    cli.main(__file__, DEFAULTS, units=units, compute=compute, plot=plot, options=options)
