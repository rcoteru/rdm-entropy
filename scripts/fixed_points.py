""" Mean-field fixed points along a sweep or over a map of rdme.setups, without simulating:
every fixed point at each point of the cut and its leading growth rate mu (stability.scan_cut),
and along a sweep the bifurcations between them (stability.find_bifurcations), bisected once
every tile is in. sweep.py and phase_map.py draw them from this cache (cli.find), so they are
computed once per cut, dt and hazard, not again with every change to a run's length or start.

    uv run scripts/fixed_points.py run --cut f3det.J
    uv run scripts/fixed_points.py plot --cut f3det.J      # prints them

(rdme.runs.cli: `list` for the names, `-h` per subcommand for the options.) """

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

def build(s):
    """ The cut's batch at points v, as stability.scan_cut builds it (rdme.setups cut_batch). """
    return lambda v, device: SETUPS[s.system].cut_batch(s.cut, v, s.n_grid, dt=s.dt,
                                                         hazard=s.hazard, device=device)


def units(s) -> list[range]:
    return chunks.tiles(len(SETUPS[s.system].cut_points(s.cut, s.n_grid)), s.tile)


def compute(s, idx: range) -> dict:
    v = SETUPS[s.system].cut_points(s.cut, s.n_grid)[idx.start:idx.stop]
    return {"scan": stab.scan_cut(build(s), v.tolist(), device=s.device)}


def post(s, data: dict) -> dict:
    """ Along a sweep, the bifurcations: the bisections need the whole cut, so they are not a
    tile's. Minutes on the CPU (ARPACK). """
    if s.cut not in SETUPS[s.system].sweeps:
        return data
    print(f"{s.system} {s.cut}: bifurcations.", flush=True)
    return data | {"bifs": stab.find_bifurcations(data["scan"], build(s), tol=s.bif_tol)}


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
