""" The three figures the exploration scripts in `scripts/` redraw every time: a set of
labelled curves on one axes, a column of stacked time-series panels, and a row of scatter
plots with one panel per model. Each takes the trajectory dicts the models already return,
and each hands back the matplotlib objects it made, so anything these do not cover is a
normal matplotlib call on the returned axes rather than a new keyword here.

Deliberately not for the paper figures: those live in `paper/`, are drawn by hand against
`pub_style` below, and should not inherit a default that a script changed. """

from __future__ import annotations

import datetime as _datetime
import os
import re
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.axes import Axes
from matplotlib.figure import Figure

import rdme.analysis as an

# Axis labels for the keys the trajectory dicts carry, so the quantity's units are written
# down once rather than in every script. Unknown keys fall back to the key itself.
LABELS = {
    "m":         'Mean Activity',
    "m_tot":     'Mean Activity',
    "sigma":     'Entropy Production (nats/neuron/bin)',
    "sigma_tot": 'Entropy Production (nats/neuron/bin)',
    "H_fwd":     'Forward Entropy (nats)',
    "H_fwd_tot": 'Forward Entropy (nats)',
    "H_rev":     'Backward Entropy (nats)',
    "H_rev_tot": 'Backward Entropy (nats)',
}

TITLES = {
    "m":         'Activity',
    "m_tot":     'Activity',
    "sigma":     'Entropy Production',
    "sigma_tot": 'Entropy Production',
    "H_fwd":     'Forward Entropy',
    "H_fwd_tot": 'Forward Entropy',
    "H_rev":     'Backward Entropy',
    "H_rev_tot": 'Backward Entropy',
}


def _np(x) -> np.ndarray:
    """ Tensor or array to a plottable array, with a trailing singleton axis dropped.

    The squeeze is not cosmetic: a single-population "m" is (T, 1), and plotting it
    next to an aggregate (T,) series would otherwise need a different call. """
    if torch.is_tensor(x):
        x = x.detach().cpu().numpy()
    x = np.asarray(x)
    return x[..., 0] if x.ndim == 2 and x.shape[1] == 1 else x


def _time_axis(n: int, dt: float | None) -> tuple[np.ndarray, str]:
    """ Steps, or ms when dt is given. Comparing runs at different dt is the whole point of
    several of these scripts, and only the ms axis makes that comparison mean anything. """
    if dt is None:
        return np.arange(n), 'Time Steps'
    return np.arange(n) * dt, 'Time (ms)'


def curves(ys: Mapping[str, object],
           x=None,
           *,
           dt: float | None = None,
           title: str | None = None,
           xlabel: str | None = None,
           ylabel: str | None = None,
           ax: Axes | None = None,
           figsize: tuple[float, float] = (10, 4),
           **kw) -> Axes:
    """ Labelled curves on one axes: `ys` maps legend label to a 1-D sequence.

    `x` is shared by all of them; leaving it out indexes by position, and passing `dt` instead
    puts that index in ms. Extra keywords go to every `plot` call. """
    if ax is None:
        _, ax = plt.subplots(figsize=figsize)
    kw.setdefault("linewidth", 2)

    xs = None if x is None else _np(x)
    for label, y in ys.items():
        y = _np(y)
        ax.plot(xs if xs is not None else _time_axis(len(y), dt)[0], y, label=label, **kw)

    if xlabel is None and x is None:
        xlabel = _time_axis(0, dt)[1]

    ax.set_title(title or "")
    ax.set_xlabel(xlabel or "")
    ax.set_ylabel(ylabel or "")
    if len(ys) > 1:
        ax.legend()
    ax.grid()
    return ax


def panels(series: Mapping[str, Mapping[str, object]],
           keys: Sequence[str],
           *,
           dt: float | None = None,
           suptitle: str | None = None,
           titles: Mapping[str, str] | None = None,
           ylabels: Mapping[str, str] | None = None,
           col_names: Sequence[str] | None = None,
           figsize: tuple[float, float] | None = None,
           ) -> tuple[Figure, np.ndarray]:
    """ One stacked panel per key, each overlaying every entry of `series`, x shared.

    `series` maps a legend label to a trajectory dict -- the dicts the models return, passed
    straight through, e.g. {'Mean Field': mf_traj, 'Spin Model': sm_traj}. `keys` picks the
    rows; `LABELS`/`TITLES` name them unless `titles`/`ylabels` override.

    A key whose array is (T, P) is drawn as P columns, one per population, so the per-
    population and the total views are the same call on different keys. Every key in one
    figure has to agree on P, which is a real constraint rather than a limitation of the
    helper: a row of a shared-x grid cannot have its own column count.

    Returns (fig, axes) with axes always 2-D, (len(keys), P). """
    data = {label: {k: _np(traj[k]) for k in keys} for label, traj in series.items()}

    widths = {a.shape[1] if a.ndim == 2 else 1 for d in data.values() for a in d.values()}
    if len(widths) != 1:
        raise ValueError(f"keys {list(keys)} disagree on the number of columns: {sorted(widths)}")
    n_cols = widths.pop()

    if figsize is None:
        figsize = (6 * n_cols if n_cols > 1 else 12, 3 * len(keys))
    fig, axes = plt.subplots(len(keys), n_cols, sharex=True, sharey='row',
                             figsize=figsize, squeeze=False)

    for i, key in enumerate(keys):
        for c in range(n_cols):
            ax = axes[i, c]
            for label, d in data.items():
                y = d[key][:, c] if d[key].ndim == 2 else d[key]
                xs, _ = _time_axis(len(y), dt)
                ax.plot(xs, y, label=label, linewidth=2)

            title = (titles or {}).get(key, TITLES.get(key, key))
            if col_names is not None:
                title = f"{title} - {col_names[c]}"
            ax.set_title(title)
            ax.set_ylabel((ylabels or {}).get(key, LABELS.get(key, key)))
            ax.grid()
            if i == 0 and len(series) > 1:
                ax.legend()
            if i == len(keys) - 1:
                ax.set_xlabel(_time_axis(0, dt)[1])

    if suptitle:
        fig.suptitle(suptitle)
    fig.tight_layout()
    return fig, axes


def scatter_grid(data: Mapping[str, tuple],
                 *,
                 suptitle: str | None = None,
                 xlabel: str | None = None,
                 ylabel: str | None = None,
                 s: float = 1,
                 figsize: tuple[float, float] | None = None,
                 **kw) -> tuple[Figure, np.ndarray]:
    """ One scatter panel per entry of `data`, side by side on shared axes limits.

    `data` maps a panel title to an (x, y) pair. Shared limits are the point: these panels
    exist to be compared with each other, and two orbits on independently scaled axes look
    alike whatever they are doing. Returns (fig, axes), axes 1-D. """
    if figsize is None:
        figsize = (5 * len(data), 5)
    fig, axes = plt.subplots(1, len(data), figsize=figsize, sharex=True, sharey=True,
                             squeeze=False)
    axes = axes[0]

    for ax, (title, (x, y)) in zip(axes, data.items()):
        ax.set_title(title)
        ax.scatter(_np(x), _np(y), s=s, **kw)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.grid()

    if suptitle:
        fig.suptitle(suptitle)
    fig.tight_layout()
    return fig, axes


def maps(fields: Mapping[str, object],
         *,
         extent: tuple[float, float, float, float],
         xlabel: str | None = None,
         ylabel: str | None = None,
         suptitle: str | None = None,
         ncols: int = 2,
         cbar_labels: Mapping[str, str] | None = None,
         figsize: tuple[float, float] | None = None,
         **kw) -> tuple[Figure, np.ndarray]:
    """ A grid of phase maps: `fields` maps a panel title to a 2-D array over the same axes.

    `extent` is matplotlib's (x_min, x_max, y_min, y_max) and is shared, which is the whole
    reason this is one call -- the panels are different quantities over one parameter plane,
    and the plane has to be drawn the same way in each. Each panel gets its own colorbar,
    labelled by the panel title unless `cbar_labels` says otherwise.

    Only the outer axes are labelled, so the inner ones are not repeated. Returns (fig, axes)
    with axes 2-D. Extra keywords go to every `imshow`. """
    kw.setdefault("origin", 'lower')
    kw.setdefault("aspect", 'auto')

    n_rows = -(-len(fields) // ncols)
    if figsize is None:
        figsize = (6 * ncols, 3 * n_rows)
    fig, axes = plt.subplots(n_rows, ncols, sharex=True, sharey=True,
                             figsize=figsize, squeeze=False)

    for i, (title, field) in enumerate(fields.items()):
        ax = axes[i // ncols, i % ncols]
        ax.set_title(title)
        im = ax.imshow(_np(field), extent=extent, **kw)
        fig.colorbar(im, ax=ax, label=(cbar_labels or {}).get(title, title))
        if i % ncols == 0:
            ax.set_ylabel(ylabel or "")
        if i // ncols == n_rows - 1:
            ax.set_xlabel(xlabel or "")
        # no grid: over a filled map the lines sit on top of the data and read as structure

    for j in range(len(fields), n_rows * ncols):      # blank any unused cell
        axes[j // ncols, j % ncols].set_axis_off()

    if suptitle:
        fig.suptitle(suptitle)
    fig.tight_layout()
    return fig, axes


def return_maps(ms: Mapping[str, object], **kw) -> tuple[Figure, np.ndarray]:
    """ m_t against m_{t+1}, one panel per entry of `ms`. Thin shorthand for the scatter_grid
    call the scripts all write out: the lag is the only thing it decides. """
    kw.setdefault("xlabel", r'$m_t$')
    kw.setdefault("ylabel", r'$m_{t+1}$')
    pairs = {label: (_np(m)[:-1], _np(m)[1:]) for label, m in ms.items()}
    return scatter_grid(pairs, **kw)


# Mean field against spins
# ~~~~~~~~~~~~~~~~~~~~~~~~
#
# The figure set of the *_mf_vs_sm scripts, one code path for any number of populations. The
# spin traces are per-step samples whose noise is larger than the signal in sigma, so every
# figure either averages them (over cycles, or a short running mean) or shows them faint
# behind the average. The spins' cycle phase comes from analysis.noisy_cycles. In every panel
# the colour is the population and the line style the model.

POP_COLORS = {"E": "C3", "I": "C0", "tot": "k"}
MODEL_STYLES = {"Spin Model": dict(ls="-", lw=1.5), "Mean Field": dict(ls="--", lw=2)}


def _level_edges(x: np.ndarray, n: int = 80) -> np.ndarray | int:
    """ About n histogram bins whose edges sit between the levels of a quantized sample (spin
    counts are integers, so their running means take discrete values), each bin holding the
    same number of levels; n plain bins when x is not quantized. """
    lv = np.unique(np.round(x, 6))
    if len(lv) < 2 or len(lv) > 20 * n:
        return n
    q = np.median(np.diff(lv))
    w = q * max(1, int(np.ceil((lv[-1] - lv[0]) / q / n)))
    return np.arange(lv[0] - q / 2, lv[-1] + w, w)


def mf_vs_sm(r_mf: torch.Tensor, s_mf: torch.Tensor,    # (T, M) Hz and nats / neuron / s
             r_sm: torch.Tensor, s_sm: torch.Tensor,    # (T, M) the same, spins
             p_mf: torch.Tensor, p_sm: torch.Tensor,    # (M, Q) final age distributions
             dt: float,
             *,
             pops: Sequence[str],                       # (M,) names of the columns
             panels: Sequence[Sequence[str]] | None = None,  # pops drawn together; default one each
             fixed_points: Sequence[tuple[torch.Tensor, bool]] = (),  # ((M,) Hz, stable)
             title: str = "",
             n_bins: int | None = None, # phase bins of the folded cycle; default one per step
             last_ms: float = 200.0,    # window of the trace figure
             smooth_ms: float = 1.0,    # running mean drawn over the raw spin traces
             amp_tol: float = 0.05,     # mean-field peak-to-peak / mean below this: settled
             ) -> dict[str, Figure]:
    """ Four figures, keyed "cycle", "trace", "plane", "age", with one column per entry of
    `panels` (e.g. (("E", "I"), ("tot",)) overlays E and I and gives the aggregate its own):

      cycle  rate and sigma over one period, each model folded on its own cycle (phase 0 =
             upward crossing of the mean of pops[0]'s rate), the mean field in one phase bin
             per step and the spins in a quarter as many, unless n_bins sets both. When the mean field has settled
             there is no cycle, and the figure is instead histograms of the spins' smoothed r
             and sigma with the mean field's value marked.
      trace  the last `last_ms` of r and sigma, the spins raw (faint) and smoothed.
      plane  sigma against r: the folded cycles as loops (or the mean field's point), the
             smoothed spin samples behind them, the fixed points at sigma = 0 (filled when
             stable).
      age    the final age distributions. """
    panels = panels or [(p,) for p in pops]
    col = {p: j for j, p in enumerate(pops)}
    color = {p: POP_COLORS.get(p, f"C{j}") for j, p in enumerate(pops)}
    S, MF, SM = MODEL_STYLES, "Mean Field", "Spin Model"
    n_smooth = max(1, round(smooth_ms / dt))
    r_sm_s, s_sm_s = an.running_mean(r_sm, n_smooth), an.running_mean(s_sm, n_smooth)
    n_mf = an.cycle_window(r_mf[:, 0], rel_tol=amp_tol)[2]
    R, SIG = "r (Hz)", "σ (nats / neuron / s)"
    figs = {}

    def grid(name, kind, nrows, height, note="", **kw):
        n = len(panels)
        fig, axs = plt.subplots(nrows, n, squeeze=False, figsize=(max(9.0, 6.0 * n), height),
                                **kw)
        fig.suptitle("\n".join(x for x in (kind, title, note) if x), fontsize=8)
        figs[name] = fig
        return axs

    def finish(ax, ylabel=None, xlabel=None, title=None):
        if ylabel: ax.set_ylabel(ylabel)
        if xlabel: ax.set_xlabel(xlabel)
        if title: ax.set_title(title)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7)

    def names(ps):
        return ", ".join(ps)

    # cycle
    folded = None
    if n_mf >= 2:
        a, b, _ = an.cycle_window(r_mf[:, 0], rel_tol=amp_tol)
        P = (b - a) * dt / n_mf
        ref_sm, P_sm, n_sm = an.noisy_cycles(r_sm[:, 0], dt, P, rel_tol=amp_tol)
        axs = grid("cycle", "Folded cycle", 2, 6.5, sharex=True,
                   note=f"mean field {n_mf} cycles of {P:.2f} ms, spins {n_sm} of {P_sm:.2f} ms")
        ref = {MF: r_mf[:, 0], SM: ref_sm}
        data = {MF: (r_mf, s_mf), SM: (r_sm, s_sm)}
        # the mean field one bin per step; the spins a quarter of that, ~4x the samples a bin
        nb = n_bins or round((b - a) / n_mf)
        nb = {MF: nb, SM: nb if n_bins else max(50, nb // 4)}
        folded = {k: [(an.phase_profile(r[:, j], ref[k], nb[k]).numpy(),
                       an.phase_profile(s[:, j], ref[k], nb[k]).numpy())
                      for j in range(len(pops))] for k, (r, s) in data.items()}
        ph = {k: (np.arange(n) + 0.5) / n for k, n in nb.items()}
        for c, ps in enumerate(panels):
            for p in ps:
                for k in (SM, MF):
                    for i in (0, 1):
                        axs[i, c].plot(ph[k], folded[k][col[p]][i], color=color[p], **S[k],
                                       label=f"{p}, {k}")
            finish(axs[0, c], R, title=f"Firing rate {names(ps)}, folded over the cycle")
            finish(axs[1, c], SIG, f"phase (0 = upward crossing of mean r_{pops[0]})",
                   f"Entropy production {names(ps)}, folded over the cycle")
    else:
        axs = grid("cycle", "Distributions (the mean field has settled)", 2, 6.5)
        for c, ps in enumerate(panels):
            for i, (x_sm, x_mf, what) in enumerate(((r_sm_s, r_mf, R), (s_sm_s, s_mf, SIG))):
                ax = axs[i, c]
                for p in ps:
                    x = _np(x_sm[:, col[p]])
                    ax.hist(x, bins=_level_edges(x), density=True, color=color[p], alpha=0.4,
                            label=f"{p}, {SM}, {smooth_ms:g} ms mean")
                    ax.axvline(float(x_mf[:, col[p]].mean()), color=color[p], **S[MF],
                               label=f"{p}, {MF}")
                finish(ax, "density", what, f"{what.split(' ')[0]} {names(ps)}")

    # trace
    axs = grid("trace", f"Last {last_ms:g} ms", 2, 6.5, sharex=True)
    n = min(len(r_mf), round(last_ms / dt))
    t = np.arange(len(r_mf) - n, len(r_mf)) * dt
    for c, ps in enumerate(panels):
        for i, (raw, smo, mf, y) in enumerate(((r_sm, r_sm_s, r_mf, R),
                                               (s_sm, s_sm_s, s_mf, SIG))):
            ax = axs[i, c]
            for p in ps:
                j = col[p]
                ax.plot(t, _np(raw[-n:, j]), color=color[p], lw=0.5, alpha=0.2)
                ax.plot(t, _np(smo[-n:, j]), color=color[p], **S[SM],
                        label=f"{p}, {SM} ({smooth_ms:g} ms mean; raw faint)")
                ax.plot(t, _np(mf[-n:, j]), color=color[p], **S[MF], label=f"{p}, {MF}")
            finish(ax, y, "time (ms)" if i == 1 else None,
                   f"{'Firing rate' if i == 0 else 'Entropy production'} {names(ps)}")

    # plane
    axs = grid("plane", "Phase plane: σ against r", 1, 5)
    for c, ps in enumerate(panels):
        ax = axs[0, c]
        for p in ps:
            j = col[p]
            ax.plot(_np(r_sm_s[:, j]), _np(s_sm_s[:, j]), ".", color=color[p], alpha=0.04,
                    ms=2)
            if folded is not None:
                for k in (SM, MF):
                    r, s = folded[k][j]
                    ax.plot(np.append(r, r[0]), np.append(s, s[0]), color=color[p], **S[k],
                            label=f"{p}, {k}, folded cycle")
            else:
                ax.plot(float(r_mf[:, j].mean()), float(s_mf[:, j].mean()), "D",
                        color=color[p], ms=7, label=f"{p}, {MF}")
            for r, stable in fixed_points:
                ax.plot(float(r[j]), 0.0, "o", ms=9, mew=2, mec="k" if stable else color[p],
                        mfc=color[p] if stable else "none", ls="none",
                        label=f"{p}, fixed point ({'stable' if stable else 'unstable'})")
        finish(ax, f"σ (nats / neuron / s)", "r (Hz)",
               f"σ against r, {names(ps)} (dots: spins, {smooth_ms:g} ms mean)")

    # age
    axs = grid("age", "Age distributions", 1, 4)
    u = _np(torch.arange(p_mf.shape[-1], dtype=torch.float64) * dt)
    for c, ps in enumerate(panels):
        for p in ps:
            for k, pk in ((SM, p_sm), (MF, p_mf)):
                axs[0, c].plot(u, _np(pk[col[p]]), color=color[p], **S[k], label=f"{p}, {k}")
        finish(axs[0, c], "p(u)", "age u (ms)", f"Firing age distribution, {names(ps)}")

    for f in figs.values():
        f.tight_layout()
    return figs


# 1-D parameter sweeps
# ~~~~~~~~~~~~~~~~~~~~
#
# The standard figure set of the sweep scripts: what the simulation settles onto, what the
# linearization says it should settle onto, and the entropy production along the way. Model-
# specific, unlike everything above, and here rather than in a script because ising-E_sweep
# and ising-J_sweep differ only in which parameter is on the x axis.

def sweep_figures(axis: torch.Tensor | np.ndarray,    # (B,) the swept parameter
                  m_tot: torch.Tensor | np.ndarray,   # (B, T) activity, full in time
                  *,
                  dt: float,
                  label: str,                    # x-axis label, e.g. 'Recurrent coupling  J'
                  banner: str = "",              # parameter string for the suptitles
                  fp: Mapping[str, object] | None = None,   # stability.branch_scan output
                  means: Mapping[str, object] | None = None,  # {'sigma_tot': (B,), ...}
                  tail_ms: float = 1000.0,       # tail of each cell shown in the scatter, in ms
                  max_freq: float | None = 0.2,  # spectrogram y-limit (1/ms); None = Nyquist
                  ) -> dict[str, Figure]:
    """ Bifurcation, stability and entropy-production figures over one swept axis.

    `m_tot` is wanted whole rather than reduced: the scatter needs its tail and the
    spectrogram needs all of it. Everything else is a time average, so `means` takes the
    reduced quantities instead. `fp` may be None, in which case the panels that need the
    fixed points say so rather than vanishing -- a missing branch diagram should be visible.

    `tail_ms` is in ms rather than in points because the scatter is there to show the spread of
    the attractor, which is a number of periods: a fixed point count covers a different stretch
    of the orbit at every dt, so the same figure at two solver steps would be showing two
    different things.

    Returns the figures by name so the caller can adjust or save them. """
    from mpl_toolkits.axes_grid1 import make_axes_locatable

    axis, m_tot = _np(axis), _np(m_tot)
    m_avg = m_tot.mean(axis=1)

    stable = (_np(fp["rho"]) < 1.0) if fp is not None else None
    # Every point along the axis where stability changes hands, marked on each panel: the
    # scatter should fan out at one. Found as sign changes rather than as max(x where
    # stable), because which side is the unstable one is a property of the axis -- J and E
    # destabilize as they grow, theta and beta restabilize -- and a one-sided rule silently
    # marks the far end of the axis for half of them.
    crits = []
    if fp is not None and stable is not None and stable.any() and not stable.all():
        order = np.argsort(_np(fp["x"]))
        xs, ss = _np(fp["x"])[order], stable[order]
        crits = [0.5 * (xs[i] + xs[i + 1]) for i in np.nonzero(ss[1:] != ss[:-1])[0]]

    def new_figure(title: str, n_rows: int, height: float):
        """ One figure per topic, all sharing the swept axis and the parameter banner. """
        fig, axes = plt.subplots(n_rows, 1, figsize=(11, height), sharex=True)
        axes = [axes] if n_rows == 1 else list(axes)
        fig.suptitle(f'{title}    —    {banner}' if banner else title, fontsize=13)
        for ax in axes:
            ax.grid()
            for c in crits:
                ax.axvline(c, color='0.4', linewidth=1, linestyle=':')
        axes[-1].set_xlabel(label)
        return fig, axes

    figs = {}

    # ── Bifurcation ───────────────────────────────────────────────────────────
    # The simulated attractor and the fixed points it is built from, on a common axis: in
    # the stable region the scatter collapses onto the branch, past the threshold the branch
    # stays at the centre of the oscillation the scatter spreads over.

    figs["bifurcation"], (ax_scatter, ax_branch) = new_figure('Bifurcation', 2, 8)

    n_points = max(1, min(m_tot.shape[1], round(tail_ms / dt)))
    ax_scatter.set_title(f'Simulated activity (last {n_points * dt:g} ms per cell, '
                         f'{n_points} points at dt={dt:g})')
    tail = m_tot[:, -n_points:]
    ax_scatter.scatter(np.repeat(axis, tail.shape[1]), tail.reshape(-1)/dt,
                       s=1, alpha=0.2, color='k', linewidths=0)
    ax_scatter.plot(axis, m_avg/dt, linewidth=1, color='C1', label='time average')
    ax_scatter.set_ylabel('m/dt  (1/ms)')
    ax_scatter.legend()

    ax_branch.set_title('Mean-field fixed points  (filled = stable, open = unstable)')
    if fp is not None and stable is not None:
        ax_branch.plot(axis, m_avg/dt, color='C1', linewidth=1, label='simulated time average')
        for mask, style, lab in [
                (stable,  {"marker": 'o', "color": 'C0'}, 'stable'),
                (~stable, {"marker": 'o', "facecolors": 'none', "edgecolors": 'C3'}, 'unstable')]:
            if mask.any():
                ax_branch.scatter(_np(fp["x"])[mask], _np(fp["m_star"])[mask]/dt, s=22,
                                  label=lab, **style)
        ax_branch.legend()
    else:
        ax_branch.set_title('No fixed points: run the fixed-point stage')
    ax_branch.set_ylabel('m*/dt  (1/ms)')

    # ── Stability ─────────────────────────────────────────────────────────────
    # The spectrum of the one-step Jacobian at each fixed point, against the oscillation the
    # simulation actually shows: |λ| says whether the fixed point is an attractor, arg(λ)
    # says at what frequency it fails to be one, and the spectrogram is the check on both.

    figs["stability"], (ax_mod, ax_spec) = new_figure('Stability', 2, 8)

    ax_mod.set_title('Leading eigenvalues of the one-step Jacobian at each fixed point')
    if fp is not None and stable is not None:
        lead = _np(fp["lead"])
        # the subleading moduli give the margin: a gap means the leading pair really is the
        # mode that goes unstable, no gap means the crossing is not a clean Hopf
        for k in range(1, lead.shape[1]):
            ax_mod.scatter(_np(fp["x"]), abs(lead[:, k]), s=4, color='0.75',
                           label='subleading' if k == 1 else None)
        ax_mod.scatter(_np(fp["x"]), abs(lead[:, 0]), s=22,
                       c=['C0' if s else 'C3' for s in stable], label='leading |λ|', zorder=3)
        ax_mod.axhline(1.0, color='k', linewidth=0.8, linestyle='--', label='unit circle')
        ax_mod.legend()
    else:
        ax_mod.set_title('No eigenvalues: run the fixed-point stage')
    ax_mod.set_ylabel('|λ|')

    ax_spec.set_title('Activity spectrogram')
    ax_spec.grid(False)                     # the mesh is the data; a grid over it is noise
    sig   = m_tot - m_tot.mean(axis=1, keepdims=True)   # (B, T), DC removed per cell
    power = abs(np.fft.rfft(sig, axis=1)) ** 2          # (B, F)
    freqs = np.fft.rfftfreq(sig.shape[1], d=dt)         # (F,) cycles/ms
    db    = 10 * np.log10(power.T + 1e-12)              # (F, B)
    pcm = ax_spec.pcolormesh(axis, freqs, db, shading='auto', cmap='magma')
    # the colorbar gets its own slot carved out of ax_spec, and ax_mod gets an identical slot
    # left blank -- attaching it to ax_spec alone would narrow only that panel and slide the
    # two x axes out of register despite the sharex
    cax = make_axes_locatable(ax_spec).append_axes("right", size="2%", pad=0.15)
    figs["stability"].colorbar(pcm, cax=cax, label='Power (dB)')
    make_axes_locatable(ax_mod).append_axes("right", size="2%", pad=0.15).set_axis_off()
    if max_freq is not None:
        ax_spec.set_ylim(0, max_freq)
    if fp is not None:
        # arg(λ) of the leading mode is the oscillation the linearization predicts; it should
        # sit on the spectrogram's ridge wherever that mode is the one driving the dynamics
        osc = abs(np.angle(_np(fp["lead"])[:, 0])) / (2 * np.pi) / dt
        ax_spec.plot(_np(fp["x"]), osc, color='c', linewidth=1.5, linestyle='--',
                     label='arg(λ) of the leading mode')
        ax_spec.legend(loc='upper left')
    ax_spec.set_ylabel('Frequency (1/ms)')

    # ── Entropy production ────────────────────────────────────────────────────

    if means is not None:
        figs["entropy"], (ax_sigma, ax_H) = new_figure('Entropy production', 2, 8)

        ax_sigma.set_title('Entropy production rate  Σ')
        ax_sigma.plot(axis, _np(means["sigma_tot"])/dt, linewidth=2)
        ax_sigma.set_ylabel('Σ  (nats/ms)')

        ax_H.set_title('Conditional entropies')
        ax_H.plot(axis, _np(means["H_fwd_tot"])/dt, linewidth=2, label='Forward')
        ax_H.plot(axis, _np(means["H_rev_tot"])/dt, linewidth=2, label='Backward')
        ax_H.set_ylabel('H  (nats/ms)')
        ax_H.legend()

    for name, fig in figs.items():
        fig.set_label(name)              # the slug `save` will write the file under
        fig.tight_layout(rect=(0, 0, 1, 0.97))
    return figs


# Saving
# ~~~~~~
#
# Every script saves its figures, to `<the script's folder>/figures/`, named
# `<date>_<script>_<slug>.png`. The script's own folder rather than a path built from this
# module's location, so a script run from anywhere puts its figures next to itself; the date
# and the script stem rather than a counter, so a filename says which run drew it and stays
# unique across the repo, which is what Obsidian needs to resolve an embed by filename alone.
#
# A re-run on the same day overwrites: the figure belongs to the code that drew it, and the
# dump is where a superseded result is kept, not the figure directory.
#
# PNG is the default on purpose. These are screen figures for dumps and notes; the paper's
# figures are drawn in `paper/` and saved as PDF there.

FIG_EXT = "png"
FIG_DIR_ENV = "RDME_FIG_DIR"             # overrides the directory, for a one-off run


def _running_script() -> Path | None:
    """ The script being run, or None under a REPL, a notebook or `python -c`. """
    argv0 = sys.argv[0] if sys.argv else ""
    if not argv0:
        return None
    path = Path(argv0).resolve()
    return path if path.suffix == ".py" and path.is_file() else None


def figure_dir(*, dir: str | Path | None = None) -> Path:
    """ Where figures go: `<the running script's folder>/figures`.

    `dir` or $RDME_FIG_DIR override it. With no script to locate (a REPL), falls back to the
    `scripts/figures` of the checkout this module is imported from. """
    if dir is not None:
        return Path(dir)
    if os.environ.get(FIG_DIR_ENV):
        return Path(os.environ[FIG_DIR_ENV])
    script = _running_script()
    if script is not None:
        return script.parent / "figures"
    return Path(__file__).resolve().parents[2] / "scripts" / "figures"


def _slugify(text: str, *, max_len: int = 48) -> str:
    """ Free text to a filename-safe slug: `Entropy production  Σ` -> `entropy-production`. """
    text = text.split("\u2014")[0]                     # a suptitle's parameter banner, dropped
    text = re.sub(r"\$[^$]*\$", " ", text)             # drop inline math wholesale
    text = re.sub(r"[^0-9A-Za-z]+", "-", text).strip("-").lower()
    return text[:max_len].strip("-")


def _suptitle(fig: Figure) -> str:
    """ The figure's suptitle, or "" if it has none. """
    return fig.get_suptitle() or ""


def _auto_slug(fig: Figure) -> str:
    """ A figure's own name for itself: its label, else its suptitle, else a single axes'
    title, else its number. Labelling a figure (`fig.set_label("...")`) is how a script
    chooses the filename without passing names to `save`. """
    candidates = (str(fig.get_label() or ""), _suptitle(fig),
                  fig.axes[0].get_title() if len(fig.axes) == 1 else "")
    return next((slug for slug in map(_slugify, candidates) if slug), f"fig{fig.number}")


def save(figs: Mapping[str, Figure] | Sequence[Figure] | Figure | None = None,
         *,
         script: str | None = None,
         date: str | None = None,
         dir: str | Path | None = None,
         ext: str = FIG_EXT,
         dpi: float | None = None,
         stamp: bool = True,
         verbose: bool = True,
         **kw) -> list[Path]:
    """ Save figures to `<figure_dir()>/<date>_<script>_<slug>.<ext>` and return the paths;
    with stamp=False to `<figure_dir()>/<slug>.<ext>`, for a script that gives its figures a
    folder of their own.

    `figs` maps slug to figure, or is a figure or a list of them whose slugs are taken from
    `_auto_slug`; leaving it out saves every open figure, which is what a script that draws
    with bare `plt` calls wants. Slugs that collide within one run get `-2`, `-3` appended
    rather than overwriting each other. Extra keywords go to `savefig`. """
    if figs is None:
        figs = [plt.figure(n) for n in plt.get_fignums()]
    if isinstance(figs, Figure):
        figs = [figs]
    items = (list(figs.items()) if isinstance(figs, Mapping)
             else [(_auto_slug(f), f) for f in figs])

    running = _running_script()
    script = script or (running.stem if running else "session")
    date = date or _datetime.date.today().isoformat()
    out = figure_dir(dir=dir)
    out.mkdir(parents=True, exist_ok=True)

    paths, seen = [], {}
    for slug, fig in items:
        slug = _slugify(slug) or "fig"
        seen[slug] = seen.get(slug, 0) + 1
        if seen[slug] > 1:
            slug = f"{slug}-{seen[slug]}"
        path = out / (f"{date}_{script}_{slug}.{ext}" if stamp else f"{slug}.{ext}")
        fig.savefig(path, dpi=dpi, **kw)
        paths.append(path)

    if verbose and paths:
        print(f"Saved {len(paths)} figure(s) to {out}:")
        for path in paths:
            print(f"  {path.name}")
    return paths


def show(figs: Mapping[str, Figure] | Sequence[Figure] | Figure | None = None,
         *, block: bool = True, **kw) -> list[Path]:
    """ `save` and then `plt.show()` -- the last line of a script, in place of `plt.show()`,
    so that no run leaves its figures only on the screen. """
    paths = save(figs, **kw)
    plt.show(block=block)
    return paths


# Publication style
# ~~~~~~~~~~~~~~~~~

# Text width of the SciPost class (`article`, 11pt, a4paper, 30 mm side margins), in inches:
# 210mm - 2*30mm = 150mm. Figures drawn at this width go in with `\includegraphics` at scale
# 1, so nothing is resampled and the font sizes below survive into the PDF.
SCIPOST_TEXTWIDTH = 150 / 25.4

# Body size of the class; its `caption` setup inherits it. Figure text is set a bit smaller
# by default, which is conventional and still comfortably legible at this width.
SCIPOST_FONTSIZE = 11.0

_FONTS = {
    # SciPost sets its text in Bitstream Charter (the class pulls in `mathdesign`, which is
    # loaded with the charter option). matplotlib ships no Charter, and TeX's copy is Type 1,
    # which only the usetex path can use -- so without usetex we fall back through any system
    # Charter to STIX Two, a Times-like face that is far closer to Charter than CM is.
    "charter": (["XCharter", "Charter", "Bitstream Charter", "STIX Two Text"], "stix",
                r"\usepackage[charter]{mathdesign}"),
    "cm":      (["cmr10", "Computer Modern Roman", "DejaVu Serif"], "cm",
                r"\usepackage{lmodern}"),
    "stix":    (["STIX Two Text", "DejaVu Serif"], "stix",
                r"\usepackage{stix2}"),
}


def pub_style(font: str = "charter", base: float = SCIPOST_FONTSIZE - 2,
              usetex: bool = False) -> None:
    """ Publication rcParams, defaulting to the SciPost class's look. `font` picks a family
    from `_FONTS`; `base` is the figure's body size in points. `usetex=True` routes every
    label through a real LaTeX run, which is the only way to match the document exactly --
    it needs the font package installed, and dvipng for on-screen output, though saving to
    PDF needs neither. The mathtext path is the fast default and differs only in the math
    glyphs. """
    import warnings

    import matplotlib as mpl
    from matplotlib import font_manager

    if font not in _FONTS:
        raise ValueError(f"unknown font '{font}', expected one of {sorted(_FONTS)}")
    family, mathfont, preamble = _FONTS[font]

    # matplotlib falls back to DejaVu silently when a family is missing, which is easy not to
    # notice until the figure is next to the text it should match -- so say so.
    if not usetex:
        def installed(name: str) -> bool:
            try:  # findfont raises rather than returning None when the fallback is disabled
                font_manager.findfont(name, fallback_to_default=False)
                return True
            except ValueError:
                return False

        found = next((f for f in family if installed(f)), None)
        if found != family[0]:
            warnings.warn(f"'{family[0]}' not installed, falling back to "
                          f"'{found or 'matplotlib default'}'")

    mpl.rcParams.update({
        "text.usetex":          usetex,
        "text.latex.preamble":  preamble,
        "font.family":          "serif",
        "font.serif":           family,
        "mathtext.fontset":     mathfont,
        # cmr10 has no proper Unicode minus; let mathtext draw it instead of boxing it
        "axes.unicode_minus":   font != "cm",
        "axes.formatter.use_mathtext": True,

        "font.size":            base,
        "axes.titlesize":       base,
        "axes.labelsize":       base,
        "xtick.labelsize":      base - 1,
        "ytick.labelsize":      base - 1,
        "legend.fontsize":      base - 1,

        "axes.linewidth":       0.6,
        "xtick.direction":      "in",
        "ytick.direction":      "in",
        "xtick.top":            True,
        "ytick.right":          True,
        "xtick.major.width":    0.6,
        "ytick.major.width":    0.6,
        "xtick.major.size":     3.0,
        "ytick.major.size":     3.0,
        "lines.linewidth":      1.2,
        "legend.frameon":       False,

        "figure.dpi":           150,
        "savefig.dpi":          600,
        "savefig.bbox":         "tight",
        "savefig.pad_inches":   0.02,
    })
