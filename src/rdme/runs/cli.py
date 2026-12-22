""" The command line the scripts share. A script declares its defaults, its own options, its
units, a function that computes one unit and its plot, and calls main():

  list    the names the script can select in rdme.setups
  run     this task's share of the units, one part file each; merges once every part exists
  merge   assembles the parts into the cache file, deletes them, and runs the script's post, if
          any; rerun it after changing post (it then reruns post on the cache file), since run
          and plot leave an existing cache file as it is
  plot    loads the cache file (merging first if every part exists) and plots

The settings are the script's defaults updated by the options; they pick the cache file (by
their hash) and are saved in it and in every part. --task, --ntasks and --device say where the
work runs, not what it computes, and are left out of both: a split run and a single one, or a
GPU run plotted on a CPU, find the same file. """

from __future__ import annotations

import argparse
import os
import sys
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace

import torch

from rdme.runs import chunks, io
from rdme.setups import SYSTEMS

# options every script may have: a script has the ones its defaults name
SHARED = {
    "dt":     dict(type=float, help="solver step, ms"),
    "hazard": dict(choices=("poisson_cloglog", "poisson_logit", "bernoulli")),
    "device": dict(help="cpu or cuda; not part of the settings"),
    "tile":   dict(type=int, help="points per unit; a batch shares one age grid, so this "
                                  "is part of the settings"),
    "t_equi": dict(type=float, help="ms of equilibration"),
    "t_meas": dict(type=float, help="ms measured"),
}
# what a script selects from rdme.setups, and where: the names of a system
SELECT = {"map": lambda s: list(s.maps), "sweep": lambda s: list(s.sweeps),
          "preset": lambda s: s.names()}
RUNTIME = ("task", "ntasks", "device")


def _env(key: str, default: int) -> int:
    return int(os.environ.get(key) or default)


def parser(defaults: dict, options: Callable[[argparse.ArgumentParser], None] | None = None
           ) -> argparse.ArgumentParser:
    """ The subcommands, each with the shared options the defaults name, the selection, and
    the script's own options (added by `options`). A default that is a function of the
    settings (see resolve) is given to argparse as None. """
    d = {k: None if callable(v) else v for k, v in defaults.items()}
    common = argparse.ArgumentParser(add_help=False)
    if "system" in d:
        common.add_argument("--system", choices=list(SYSTEMS), default=d["system"])
    for k in ("map", "sweep"):
        if k in d:
            common.add_argument(f"--{k}", default=d[k], help="a name from `list`")
    if "preset" in d:
        common.add_argument("--preset", nargs="+", default=d["preset"],
                            help="points of the system, names from `list`")
    for k, kw in SHARED.items():
        if k in d:
            common.add_argument(f"--{k.replace('_', '-')}", default=d[k], **kw)
    common.add_argument("--task", type=int, default=_env("SLURM_ARRAY_TASK_ID", 0),
                        help="this process's index, 0..ntasks-1 (default: the array task)")
    common.add_argument("--ntasks", type=int, default=_env("SLURM_ARRAY_TASK_COUNT", 1),
                        help="how many processes share the units (default: the array size)")
    if options:
        options(common)

    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list", help="the names available")
    helps = {"run": "compute this task's share; merge once every part exists",
             "merge": "assemble the parts into the cache file and run post; "
                      "rerun after changing post",
             "plot": "plot the cache file"}
    for cmd, h in helps.items():
        s = sub.add_parser(cmd, parents=[common], help=h,
                           formatter_class=argparse.ArgumentDefaultsHelpFormatter)
        if cmd == "run":
            s.add_argument("--overwrite", action="store_true",
                           help="recompute existing parts (after a change to the code)")
    return p


def resolve(p: argparse.ArgumentParser, a: argparse.Namespace, defaults: dict
            ) -> SimpleNamespace:
    """ The defaults updated by the options; a default that is a function is called on the
    settings when its option was not given. Selections are checked against rdme.setups. """
    s = dict(defaults) | {k: v for k, v in vars(a).items() if k not in ("cmd", "overwrite")}
    for k, v in defaults.items():
        if callable(v) and (s[k] is None or s[k] is v):     # no option given, or none exists
            s[k] = v(s)
    if not 0 <= s["task"] < s["ntasks"]:
        p.error(f"task {s['task']} is not in 0..{s['ntasks'] - 1} (array indices run 0..n-1)")
    system = SYSTEMS[s["system"]]
    for k, names in SELECT.items():
        if k in s:
            given = s[k] if isinstance(s[k], list) else [s[k]]
            bad = [x for x in given if x not in names(system)]
            if bad:
                p.error(f"no {k} {', '.join(bad)} in {s['system']}; "
                        f"one of: {', '.join(names(system))}")
    return SimpleNamespace(**s)


def settings(s: SimpleNamespace) -> dict:
    """ What the results depend on: every setting but RUNTIME, and but those at None -- an
    optional step a script adds left off, so adding one does not rename its caches. """
    return {k: v for k, v in vars(s).items() if k not in RUNTIME and v is not None}


def tag(s: SimpleNamespace) -> str:
    """ The readable part of a run's names: <system>[-<map or sweep>][-<points>]-<ic>, the
    points joined by + and the start's colon dropped (from:400 -> from400). """
    t = [getattr(s, k) for k in ("system", "map", "sweep") if hasattr(s, k)]
    if hasattr(s, "preset"):
        t.append("+".join(s.preset))
    if hasattr(s, "ic"):
        t.append(s.ic.replace(":", ""))
    return "-".join(t)


# settings that name a figure folder when they differ from the script's default
FIG_KEYS = ("hazard", "dt", "tol", "t_equi", "t_meas", "t_lyap")


def fig_sub(s: SimpleNamespace, defaults: dict) -> str:
    """ A run's figure folder: its tag, then each of FIG_KEYS that differs from the default,
    e.g. E1-f3fast.J-fp-dt0.05, so runs with other settings do not share a folder. """
    extra = ""
    for k in FIG_KEYS:
        if k in defaults and getattr(s, k) != defaults[k]:
            v = getattr(s, k)
            extra += f"-{v}" if isinstance(v, str) else f"-{k.replace('_', '')}{v:g}"
    return tag(s) + extra


def cache_file(file: str | Path, s: SimpleNamespace) -> Path:
    """ <cache root>/<script>_<tag>_<hash of the settings>.pt, the cache root being
    RDME_CACHE or the repository's cache/. """
    return io.cache_path(Path(file).stem, settings(s), tag=tag(s),
                          root=chunks.cache_root(Path(file).resolve().parents[1] / "cache"))


def _threads() -> None:
    if os.environ.get("SLURM_CPUS_PER_TASK"):
        torch.set_num_threads(int(os.environ["SLURM_CPUS_PER_TASK"]))


def main(file: str, defaults: dict, *, units: Callable, compute: Callable, plot: Callable,
         options: Callable | None = None, post: Callable | None = None,
         argv: list[str] | None = None) -> None:
    """ The script's command line. units(s) lists the units for settings s, compute(s, u)
    returns one unit's data (a dict of tensors and lists, concatenated across units),
    post(s, data), if given, finishes the merged data with what needs every unit, and
    plot(s, data) draws it. """
    p = parser(defaults, options)
    a = p.parse_args(argv)
    if a.cmd == "list":
        for name, system in SYSTEMS.items():
            for k, names in SELECT.items():
                if k in defaults:
                    print(f"{name} {k}: {' '.join(names(system))}")
        return
    s = resolve(p, a, defaults)
    out = cache_file(file, s)
    us = units(s)
    path = lambda u: chunks.part(out, u)
    merge = lambda: chunks.merge(us, path, out, post and (lambda d: post(s, d)))

    if a.cmd == "run":
        if out.exists() and not a.overwrite:
            print(f"{out} exists: nothing to run.")
            return
        _threads()
        print(f"{Path(file).name}: task {s.task} of {s.ntasks}, {len(us[s.task::s.ntasks])} of "
              f"{len(us)} units, on {s.device}, threads {torch.get_num_threads()}\n"
              f"  settings {settings(s)}\n  cache {out}", flush=True)
        chunks.run(us, lambda u: compute(s, u), path, s.task, s.ntasks, a.overwrite,
                   settings(s))
        if not chunks.missing(us, path):
            merge()
    elif a.cmd == "merge":
        try:
            merge()
        except chunks.MissingParts as e:
            sys.exit(str(e))
    elif a.cmd == "plot":
        if not out.exists():
            try:
                merge()
            except chunks.MissingParts as e:
                sys.exit(f"{e}\nNot plotting.")
        plot(s, torch.load(out, weights_only=False)["data"])
