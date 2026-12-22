""" The runs of sweep.py along one sweep from different starts (--ic), on one figure: the mean
rate of the first population and the aggregate sigma against the cut, one line per start,
with every fixed point (filled where stable) and the bifurcations of the silent run. Where the
lines part, more than one attractor exists at that value. A run that has not reached a cycle
where no stable fixed point exists is transient (still on the unstable one, or leaving it:
next to a Hopf no finite run leaves it): drawn as a cross, the line broken. Also printed: the
stretches where each start's mean rate differs from the silent start's by more than
--rel-tol.

It reads the cache files sweep.py left for that sweep whose settings differ only in ic, and
computes nothing. With several such groups (another dt, say), the one with the most starts is
drawn, or --match picks one by setting=value pairs, e.g. --match dt=0.05; the figure folder
then carries the pairs.

    uv run scripts/sweep_ic_overlay.py --system E1 --sweep f3fast.J """

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from rdme.runs import chunks, io
from rdme.setups import SYSTEMS as SETUPS

# Okabe-Ito: the model's starts fixed, the from:<value> ones in turn
COLORS = {"silent": "#000000", "random": "#E69F00", "fp": "#0072B2"}
FROM_COLORS = ["#D55E00", "#009E73", "#CC79A7", "#56B4E9", "#F0E442"]


def groups(system: str, sweep: str) -> dict[tuple, dict[str, dict]]:
    """ The sweep's cache files, grouped by every setting but ic: {settings: {ic: data}}. """
    root = chunks.cache_root(Path(__file__).resolve().parents[1] / "cache")
    out: dict[tuple, dict[str, dict]] = {}
    for f in sorted(root.glob(f"sweep_{system}-{sweep}-*_*.pt")):
        c = torch.load(f, weights_only=False)
        if c["settings"]["sweep"] != sweep:
            continue
        rest = tuple(sorted((k, v) for k, v in c["settings"].items() if k != "ic"))
        out.setdefault(rest, {})[c["settings"]["ic"]] = c["data"]
    return out


def stretches(x: np.ndarray, mask: np.ndarray) -> list[tuple[float, float]]:
    """ The runs of True in mask, as (first, last) values of x. """
    i = np.flatnonzero(np.diff(np.concatenate([[0], mask.astype(int), [0]])))
    return [(float(x[a]), float(x[b - 1])) for a, b in zip(i[::2], i[1::2])]


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--system", choices=list(SETUPS), default="E1")
    p.add_argument("--sweep", default="f3fast.J", help="a sweep of the system")
    p.add_argument("--match", nargs="*", default=[], help="setting=value pairs")
    p.add_argument("--rel-tol", type=float, default=0.02,
                   help="relative difference in mean rate that counts as another attractor")
    a = p.parse_args()
    setup = SETUPS[a.system]
    if a.sweep not in setup.sweeps:
        p.error(f"no sweep {a.sweep} in {a.system}; one of: {', '.join(setup.sweeps)}")
    sw, pop = setup.sweeps[a.sweep], setup.pops[0]
    match = dict(m.partition("=")[::2] for m in a.match)
    G = {k: v for k, v in groups(a.system, a.sweep).items()
         if all(str(dict(k).get(m)) == v for m, v in match.items())}
    if not G:
        p.error(f"no cache files of sweep.py for {a.system} {a.sweep} with {match or 'any settings'}")
    rest, D = max(G.items(), key=lambda kv: len(kv[1]))     # the group with the most starts
    if len(G) > 1:
        print(f"{len(G)} groups of settings; drawn, the one with {len(D)} starts: {dict(rest)}")
    S = dict(rest)
    order = sorted(D, key=lambda k: (k != "silent", k != "random", k != "fp", k))
    froms = [k for k in order if k not in COLORS]
    color = COLORS | {k: FROM_COLORS[i % len(FROM_COLORS)] for i, k in enumerate(froms)}
    width = {k: 3.5 * 0.7 ** i for i, k in enumerate(order)}   # the first widest, under the rest
    ref = D.get("silent", D[order[0]])

    fig, axs = plt.subplots(2, 1, sharex=True, figsize=(9, 6), constrained_layout=True)
    fig.suptitle(f"{a.system} {a.sweep}: mean field from {len(D)} starts  ·  {S['hazard']}, "
                 f"dt = {S['dt']:g} ms, T_equi {S['t_equi']:g} + T_meas {S['t_meas']:g} ms\n"
                 f"dashed: bifurcations of the {'silent' if 'silent' in D else order[0]} run",
                 fontsize=9)
    print(f"{a.system} {a.sweep}: where each start's mean r_{pop} differs from "
          f"{'silent' if 'silent' in D else order[0]}'s by more than {a.rel_tol:g}")
    for k in order:
        d = D[k]
        x = d["values"].numpy()
        stable = np.array([bool((sc["n_unstable"] == 0).any()) for sc in d["scan"]])
        tr = (np.array(d["attractor"]) != "cycle") & ~stable
        kw = dict(color=color[k], lw=width[k], label=k)
        for ax, y in zip(axs, (d["r_mean"][:, 0].numpy(), d["sigma"][:, -1].numpy())):
            ax.plot(x, np.where(tr, np.nan, y), **kw)
            ax.plot(x[tr], y[tr], "x", color=color[k], ms=5, mew=1)
            kw.pop("label", None)
        diff = np.abs(np.log(d["r_mean"][:, 0].numpy() / ref["r_mean"][:, 0].numpy())) > a.rel_tol
        print(f"  {k:>10}: " + (", ".join(f"{lo:g} .. {hi:g}" for lo, hi in stretches(x, diff))
                                 or "nowhere"))
    step = max(1, len(ref["scan"]) // 80)               # ~80 markers across
    for sc in ref["scan"][::step]:                      # every fixed point, filled where stable
        for r, n_un in zip(sc["r"][:, 0].tolist(), sc["n_unstable"].tolist()):
            axs[0].plot(sc["value"], r, "o", ms=3, mew=0.7, color="0.45",
                        mfc="0.45" if n_un == 0 else "none")
    axs[0].plot([], [], "o", ms=3, color="0.45", label="fixed point (filled: stable)")
    axs[0].plot([], [], "x", color="0.3", ms=5, mew=1, label="transient")
    for b in ref["bifs"]:
        for ax in axs:
            ax.axvline(b["value"], color="0.6", ls="--", lw=0.7)
    axs[0].set_ylabel(f"mean r_{pop} (Hz)")
    axs[1].set_ylabel("σ (nats / neuron / s)")
    axs[0].set_yscale("log")
    axs[1].set_yscale("symlog", linthresh=0.1)
    axs[1].set_ylim(bottom=0)
    for ax in axs:
        ax.grid(alpha=0.3)
    axs[0].legend(ncol=len(order) + 2, fontsize=8, frameon=False, loc="upper left")
    axs[1].set_xlabel(setup.axes[sw.axis].label)
    tag = "".join(f"-{k}{v}" for k, v in sorted(match.items()))
    io.save_figs({"sweep_ic_overlay": fig}, __file__, f"{a.system}-{a.sweep}{tag}")


if __name__ == "__main__":
    main()
