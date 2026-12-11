""" Mean-field fixed points along a sweep or over a map of rdme.setups, without simulating:
every fixed point at each point of the cut and its leading growth rate mu (stability.scan_cut),
and along a sweep the bifurcations between them (stability.find_bifurcations), bisected once
every tile is in. sweep.py and phase_map.py draw them from this cache (load), so they are
computed once per cut, dt and hazard, not again with every change to a run's length or start.

    uv run scripts/fixed_points.py run --cut f3det.J
    uv run scripts/fixed_points.py plot --cut f3det.J      # prints them

(rdme.runs.cli: `list` for the names, `-h` per subcommand for the options.) """

import sys
from pathlib import Path
from types import SimpleNamespace

import torch

import rdme.stability as stab
from rdme.runs import chunks, cli
from rdme.setups import SYSTEMS as SETUPS

# ── Defaults ──────────────────────────────────────────────────────────────────

DEFAULTS = dict(
    system="E1", cut="f3det.J",     # a sweep or a map of the system
    # cells per axis of a map (phase_map.py's n_grid); a sweep has its own n
    n_grid=lambda s: 41 if s["cut"] in SETUPS[s["system"]].maps else None,
    hazard="poisson_cloglog",
    dt=0.1,                     # ms
    bif_tol=0.01,               # bisection of each bifurcation, in the sweep's units
    tile=256,                   # points per unit: bounds the GPU memory of the power iteration
    device="cuda" if torch.cuda.is_available() else "cpu",
)


def options(p):
    p.add_argument("--n-grid", type=int, help="cells per axis of a map")
    p.add_argument("--bif-tol", type=float, default=DEFAULTS["bif_tol"])


# ── The cut ───────────────────────────────────────────────────────────────────

def build(system: str, cut: str, n_grid: int | None, v: torch.Tensor, dt: float, hazard: str,
          device: str, **kw):
    """ The mean-field batch at the points v of a cut: values of the swept coordinate along a
    sweep, flat cell indices of a map (y-major: cell k is (x[k % n], y[k // n])). """
    setup = SETUPS[system]
    if cut in setup.sweeps:
        c = setup.sweeps[cut]
        free = {c.axis: v}
    else:
        c = setup.maps[cut]
        (xk, yk), i = c.axes, torch.as_tensor(v).long().cpu()
        xs, ys = (torch.linspace(setup.axes[k].lo, setup.axes[k].hi, n_grid) for k in c.axes)
        Y, X = torch.meshgrid(ys, xs, indexing="ij")
        free = {xk: X.flatten()[i], yk: Y.flatten()[i]}
    fixed = setup.coords(c.at, c.chart)
    return setup.batch(**setup.params(fixed | free, c.chart), dt=dt, hazard=hazard,
                       device=device, **kw)


def points(s) -> torch.Tensor:
    setup = SETUPS[s.system]
    if s.cut in setup.sweeps:
        return setup.sweeps[s.cut].values().double()
    return torch.arange(s.n_grid ** 2, dtype=torch.float64)


def units(s) -> list[range]:
    return chunks.tiles(len(points(s)), s.tile)


def compute(s, idx: range) -> dict:
    v = points(s)[idx.start:idx.stop]
    mk = lambda v, device: build(s.system, s.cut, s.n_grid, v, s.dt, s.hazard, device)
    return {"scan": stab.scan_cut(mk, v.tolist(), device=s.device)}


def post(s, data: dict) -> dict:
    """ Along a sweep, the bifurcations: the bisections need the whole cut, so they are not a
    tile's. Minutes on the CPU (ARPACK). """
    if s.cut not in SETUPS[s.system].sweeps:
        return data
    print(f"{s.system} {s.cut}: bifurcations.", flush=True)
    mk = lambda v, device: build(s.system, s.cut, s.n_grid, v, s.dt, s.hazard, device)
    return data | {"bifs": stab.find_bifurcations(data["scan"], mk, tol=s.bif_tol)}


def load(system: str, cut: str, dt: float, hazard: str, n_grid: int | None = None) -> dict:
    """ The merged fixed points of a cut: the newest cache file whose settings match these,
    whatever its tile and bif_tol. Exits with the command that computes them if there is none. """
    want = dict(system=system, cut=cut, dt=dt, hazard=hazard, n_grid=n_grid)
    out = cli.cache_file(__file__, SimpleNamespace(system=system, cut=cut))
    for f in sorted(out.parent.glob(f"{Path(__file__).stem}_{system}-{cut}_*.pt"),
                    key=lambda f: f.stat().st_mtime, reverse=True):
        d = torch.load(f, weights_only=False)
        if all(d["settings"].get(k) == v for k, v in want.items()):
            return d["data"]
    grid = f" --n-grid {n_grid}" if n_grid else ""
    sys.exit(f"No fixed points for {system} {cut} at dt = {dt:g}, {hazard}{grid} in "
             f"{out.parent}: first\n  uv run scripts/fixed_points.py run --system {system} "
             f"--cut {cut} --dt {dt:g} --hazard {hazard}{grid}")


# ── Summary ───────────────────────────────────────────────────────────────────

def plot(s, d: dict) -> None:
    """ Printed: the bifurcations of a sweep, the cells with a stable fixed point of a map. """
    if "bifs" in d:
        print(f"\n=== {s.system} {s.cut}: bifurcations")
        for b in d["bifs"]:
            extra = (f"unstable {b['side']}, {b['freq_hz']:.2f} Hz" if b["kind"] != "saddle-node"
                     else f"{b['counts'][0]} -> {b['counts'][1]} fixed points")
            print(f"  {SETUPS[s.system].sweeps[s.cut].axis} = {b['value']:.3f}: {b['kind']}, "
                  f"{extra}")
    else:
        n = sum(bool((x["mu"] < 0).any()) for x in d["scan"])
        print(f"{s.system} {s.cut}: {n} of {len(d['scan'])} cells have a stable fixed point")


if __name__ == "__main__":
    cli.main(__file__, DEFAULTS, units=units, compute=compute, plot=plot, options=options,
             post=post)
