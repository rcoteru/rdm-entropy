""" Mean-field continuation along a stretch of one sweep of rdme.setups: up and down the cut, each
value starting from the state the previous value ended in, to follow the branches a single
start misses and the hysteresis between them. Mean field only, at one dt.

Each direction is `chains` interleaved chains run as one batch: chain c visits the values c,
c + chains, c + 2 chains, ... of the n-point grid over [lo, hi] (from the top going down), so
one step moves the cut by `chains` grid spacings. The first value of each chain starts from
--ic. The whole stretch shares one age grid (the largest Q on it), so a state carries over
unchanged from one value to the next.

Per value, as in sweep.py: t_equi of settling, then t_meas measured; the rate (mean, min, max)
and the entropy production over whole cycles of r_E, and the attractor class. Once both
directions are in, the fixed points over the grid (stability.scan_cut, in post).

    uv run scripts/continuation.py run --sweep f3fast.J --lo 340 --hi 620
    uv run scripts/continuation.py plot --sweep f3fast.J --lo 340 --hi 620

(rdme.runs.cli: `list` for the names, `-h` per subcommand for the options.) """

import time

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.patches import Patch

import rdme.analysis as an
import rdme.chaos as ch
import rdme.equations as eq
import rdme.stability as stab
from rdme.runs import cli, io
from rdme.setups import SYSTEMS as SETUPS

# ── Defaults ──────────────────────────────────────────────────────────────────

DEFAULTS = dict(
    system="E1", sweep="f3fast.J",
    lo=340.0, hi=620.0,         # the stretch of the cut, in its own units
    n=240,                      # values on it, a multiple of chains
    chains=8,                   # interleaved chains per direction; a step is chains spacings
    hazard="poisson_cloglog",
    ic="silent",                # the start of each chain's first value
    tol=1e-2,                   # age-grid truncation
    dt=0.1,                     # ms
    t_equi=2000.0,              # ms per value; from its neighbour's state a value starts near
                                # its attractor, except where the branch it was on ends
    t_meas=1000.0,              # ms; sigma is averaged over whole cycles
    device="cuda" if torch.cuda.is_available() else "cpu",
)
DIRECTIONS = ("up", "down")
show = False   # open the figures at the end; they are saved either way


def options(p):
    p.add_argument("--lo", type=float, default=DEFAULTS["lo"])
    p.add_argument("--hi", type=float, default=DEFAULTS["hi"])
    p.add_argument("--n", type=int, default=DEFAULTS["n"], help="values, a multiple of chains")
    p.add_argument("--chains", type=int, default=DEFAULTS["chains"])
    p.add_argument("--ic", choices=eq.INITIAL_CONDITIONS, default=DEFAULTS["ic"])


def grid(s) -> torch.Tensor:
    assert s.n % s.chains == 0, f"n = {s.n} is not a multiple of chains = {s.chains}"
    return torch.linspace(s.lo, s.hi, s.n, dtype=torch.float64)


def build(s, Q: int | None = None):
    """ The sweep's batch at values v, on age grid Q (None: its own). """
    return lambda v, device: SETUPS[s.system].cut_batch(s.sweep, v, dt=s.dt, hazard=s.hazard,
                                                        device=device, tol=s.tol, ic=s.ic, Q=Q)


def units(s) -> list[range]:
    return [range(i, i + 1) for i in range(len(DIRECTIONS))]


# ── Simulation ────────────────────────────────────────────────────────────────

def compute(s, idx: range) -> dict:
    """ One direction: the steps in order, each one value per chain. """
    direction = DIRECTIONS[idx.start]
    setup = SETUPS[s.system]
    vals = grid(s)
    Q = build(s)(vals, "cpu").Q                       # the stretch's one age grid
    order = torch.arange(s.n) if direction == "up" else torch.arange(s.n - 1, -1, -1)
    steps, prev, outs = order.view(-1, s.chains), None, []
    t0 = time.time()
    for i, row in enumerate(steps):
        mf = build(s, Q)(vals[row], s.device)
        if prev is not None:
            for k in ("p", "S", "z", "m"):
                setattr(mf, k, getattr(prev, k).clone())
        mf.trajectory(T=eq.n_steps(s.t_equi, s.dt, name="t_equi"), pb=False)
        tr = mf.entropy_trajectory(T=eq.n_steps(s.t_meas, s.dt, name="t_meas"), pb=False)
        r, sg = an.per_second(tr, s.dt)
        o = an.cycle_summary(r, sg, s.dt)
        o["attractor"] = stab.classify_attractor(r[..., :len(setup.pops)])
        o["peaks"] = ch.peaks(r[..., 0])
        o["values"] = vals[row]
        outs.append(o)
        prev = mf
        print(f"  {direction} step {i + 1}/{len(steps)} at {float(vals[row[0]]):.1f}: "
              f"{time.time() - t0:.0f} s", flush=True)
    out = {k: (torch.cat([o[k] for o in outs]) if torch.is_tensor(outs[0][k])
               else [x for o in outs for x in o[k]]) for k in outs[0]}
    out["direction"] = [direction] * s.n
    return out


def post(s, data: dict) -> dict:
    """ The fixed points over the grid. """
    return data | {"scan": stab.scan_cut(build(s), grid(s).tolist(), device=s.device)}


# ── Plot ──────────────────────────────────────────────────────────────────────

COLORS = {"up": "#D55E00", "down": "#0072B2"}       # Okabe-Ito vermillion, blue


def plot(s, d: dict) -> None:
    setup = SETUPS[s.system]
    sw = setup.sweeps[s.sweep]
    label = setup.axes[sw.axis].label
    x_fp = np.array([sc["value"] for sc in d["scan"]])
    dirs = np.array(d["direction"])
    fig, axs = plt.subplots(2, 1, sharex=True, figsize=(9, 6), constrained_layout=True)
    fig.suptitle(f"{s.system}: continuation along {label} through {sw.at}  ·  {s.hazard}, "
                 f"dt = {s.dt:g} ms,\n{s.chains} chains (step {(s.hi - s.lo) / (s.n - 1) * s.chains:.3g}),"
                 f" T_equi {s.t_equi:g} + T_meas {s.t_meas:g} ms per value", fontsize=9)
    # the fixed points, branch by rank in rate
    R = max(len(sc["r"]) for sc in d["scan"])
    r_fp = np.full((len(x_fp), R), np.nan)
    ok = np.zeros((len(x_fp), R), dtype=bool)
    n_un = np.zeros(len(x_fp), dtype=int)
    for i, sc in enumerate(d["scan"]):
        n = len(sc["r"])
        r_fp[i, :n] = sc["r"][:, 0].numpy()
        ok[i, :n] = (sc["n_unstable"] == 0).numpy()
        n_un[i] = int(sc["n_unstable"].sum())
    stable = ok.any(1)
    # transient: a run classed async where no stable fixed point exists, still on the
    # unstable one or leaving it. Next to a Hopf its growth rate goes to zero, so no finite
    # run leaves it there, from any start: not a branch, so the lines break there
    on_stable = dict(zip(np.round(x_fp, 9), stable))
    values = d["values"].numpy()
    st_v = np.array([on_stable[v] for v in np.round(values, 9)])
    cls = np.array(stab.attractor_class(d["attractor"], torch.tensor(st_v), d["amp_ratio"],
                                        d.get("peaks"))["cls"])
    transient = (cls == "async") & ~st_v
    # neither a fixed point nor a cycle of one or two peaks: locked or aperiodic (no lambda)
    other = ~np.isin(cls, ("async", "cycle"))
    for direction in DIRECTIONS:
        m = dirs == direction
        o = np.argsort(values[m])
        x, tr = values[m][o], transient[m][o]
        kw = dict(color=COLORS[direction], lw=1.2, ls="-" if direction == "up" else "--",
                  label=f"{direction} ({'→' if direction == 'up' else '←'})")
        for a, y in zip(axs, (d["r_mean"][m, 0].numpy()[o], d["sigma"][m, -1].numpy()[o])):
            a.plot(x, np.where(tr, np.nan, y), **kw)
            a.plot(x[tr], y[tr], "x", color=COLORS[direction], ms=5, mew=1)
            a.plot(x[other[m][o]], y[other[m][o]], "o", color=COLORS[direction], ms=3, mfc="none")
            kw.pop("label", None)
    axs[0].plot([], [], "x", color="0.3", ms=5, mew=1,
                label="transient: still on, or leaving, an unstable fixed point")
    axs[0].plot([], [], "o", color="0.3", ms=3, mfc="none", label="locked or aperiodic")
    # solid where stable, dotted where not; grey bands where a stable one exists; dashed lines
    # where the count of stable ones changes, dotted where only the count of unstable
    # eigenvalues does
    for k in range(R):
        axs[0].plot(x_fp, np.where(ok[:, k], r_fp[:, k], np.nan), "-", color="k", lw=3,
                    alpha=0.3, label="fixed point, stable" if k == 0 else None, zorder=1)
        axs[0].plot(x_fp, np.where(~ok[:, k], r_fp[:, k], np.nan), ":", color="k", lw=1.2,
                    label="fixed point, unstable" if k == 0 else None, zorder=1)
    edges = np.concatenate([[x_fp[0]], (x_fp[1:] + x_fp[:-1]) / 2, [x_fp[-1]]])
    for i in np.flatnonzero(stable):
        for a in axs:
            a.axvspan(edges[i], edges[i + 1], color="0.92", lw=0, zorder=0)
    for i in np.flatnonzero(np.diff(ok.sum(1)) | np.diff(n_un)):
        major = ok[i].sum() != ok[i + 1].sum()
        for a in axs:
            a.axvline(edges[i + 1], color="0.3" if major else "0.55", ls="--" if major else ":",
                      lw=0.8)
        axs[1].annotate(f"{edges[i + 1]:.4g}", (edges[i + 1], 1), xycoords=("data", "axes fraction"),
                        fontsize=7, rotation=90, ha="right", va="top", color="0.3")
    axs[0].set_ylabel(f"mean r_{setup.pops[0]} (Hz)")
    axs[1].set_ylabel("σ (nats / neuron / s)")
    axs[0].set_yscale("log")
    axs[1].set_yscale("symlog", linthresh=0.1)
    axs[1].set_ylim(bottom=0)
    for a in axs:
        a.grid(alpha=0.3)
    h, lab = axs[0].get_legend_handles_labels()
    axs[0].legend(h + [Patch(fc="0.92", ec="0.5", lw=0.6)], lab + ["a stable fixed point exists"], fontsize=8, loc="lower right",
                  frameon=False)
    axs[1].set_xlabel(label)
    io.save_figs({"continuation": fig}, __file__,
                 f"{cli.tag(s)}-{s.lo:g}-{s.hi:g}-{s.chains}ch-dt{s.dt:g}")
    if show:
        plt.show()


if __name__ == "__main__":
    cli.main(__file__, DEFAULTS, units=units, compute=compute, plot=plot, post=post,
             options=options)
