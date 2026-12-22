""" Splitting a script's work into units, so the same script runs in one process or as the tasks
of a job array: a local run is an array run with every unit done in one process.

A script describes its work as an ordered list of units: fixed-size ranges of points (tiles)
for the grid scripts, one run each for the per-run scripts. Each unit is saved to its own part
file as it finishes, {"settings": ..., "data": ...}; process i of n does units i, i+n, ...,
skipping any whose part exists, so an interrupted or requeued run resumes where it stopped.
merge() concatenates the parts, in unit order, into the one cache file the plots read, and
deletes them.

A library only: the command line is rdme.runs.cli. """

from __future__ import annotations

import os
import tempfile
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import torch

from rdme.runs import io


class MissingParts(FileNotFoundError):
    """ merge() found parts missing; .paths lists them. """

    def __init__(self, out: Path, paths: list[Path], n: int):
        self.paths = paths
        super().__init__(f"{len(paths)} of {n} parts of {out.name} missing:\n"
                         + "\n".join(f"  {p}" for p in paths))


def cache_root(default: str | Path) -> Path:
    """ RDME_CACHE if set (on a cluster, scratch storage), else `default`. """
    return Path(os.environ.get("RDME_CACHE") or default)


def tiles(n: int, size: int) -> list[range]:
    """ Points 0..n-1 in ranges of `size`: the cut does not depend on how many tasks run. """
    return [range(k, min(k + size, n)) for k in range(0, n, size)]


def label(u) -> str:
    """ A unit's name in its part file: cells00000-00511 for a tile, the fields joined by '-'
    for a tuple. """
    if isinstance(u, range):
        return f"cells{u.start:05d}-{u.stop - 1:05d}"
    if isinstance(u, tuple):
        return "-".join(str(x) for x in u)
    return str(u)


def part(out: Path, u) -> Path:
    """ The part file of unit u of the cache file `out` (<name>_<hash>.pt): in the folder
    <name>, one per map or sweep, as <hash>-<label>.pt. """
    name, h = out.stem.rsplit("_", 1)
    return out.parent / name / f"{h}-{label(u)}{out.suffix}"


def run(units: Sequence, compute: Callable[[Any], dict], path: Callable[[Any], Path],
        i: int = 0, n: int = 1, overwrite: bool = False, settings: dict | None = None) -> None:
    """ Compute units i, i+n, i+2n, ... of `units`, saving {"settings": settings, "data":
    compute(u)} to path(u) as each finishes; a unit whose file exists is skipped, unless
    `overwrite`. """
    if not 0 <= i < n:
        raise ValueError(f"task {i} is not in 0..{n - 1}")
    mine = list(units)[i::n]
    for k, u in enumerate(mine):
        p = path(u)
        if p.exists() and not overwrite:
            print(f"  [{k + 1}/{len(mine)}] {label(u)}: done before, {p.name}", flush=True)
            continue
        t0 = time.perf_counter()
        io.save_atomic({"settings": settings, "data": compute(u)}, p)
        print(f"  [{k + 1}/{len(mine)}] {label(u)}: {time.perf_counter() - t0:.1f} s, {p.name}",
              flush=True)


def missing(units: Sequence, path: Callable[[Any], Path]) -> list[Path]:
    return [path(u) for u in units if not path(u).exists()]


def merge(units: Sequence, path: Callable[[Any], Path], out: Path,
          post: Callable[[dict], dict] | None = None) -> None:
    """ Concatenate the parts, in unit order, into `out`: per key of their data, tensors along
    the first axis and lists end to end, then post(data) if given, for what needs every unit.
    The parts are deleted once `out` is written. With no parts but `out` there (merged before),
    post is rerun on its data. Raises MissingParts if parts are missing and `out` is not there,
    and a ValueError if the parts' settings differ. Idempotent. """
    gone = missing(units, path)
    if gone and out.exists():                # merged before: rerun post on the merged data
        if post is not None:
            c = torch.load(out, weights_only=False)
            _write(out, c["settings"], post(c["data"]))
            print(f"Reran post on {out}.")
        return
    if gone:
        raise MissingParts(out, gone, len(units))
    try:
        parts = [torch.load(path(u), weights_only=False) for u in units]
    except FileNotFoundError:                # another task merged them and deleted them meanwhile
        if out.exists():
            return
        raise
    settings = parts[0]["settings"]
    if any(p["settings"] != settings for p in parts):
        raise ValueError(f"the parts of {out.name} were computed with different settings")
    data = {}
    for k in parts[0]["data"]:
        v = [p["data"][k] for p in parts]
        if torch.is_tensor(v[0]):
            data[k] = torch.cat(v)
        elif isinstance(v[0], list):
            data[k] = [x for p in v for x in p]
        else:
            raise TypeError(f"cannot concatenate {k!r} of type {type(v[0]).__name__}")
    if post is not None:
        data = post(data)
    _write(out, settings, data)
    for u in units:
        path(u).unlink(missing_ok=True)
    try:
        path(units[0]).parent.rmdir()        # the folder of parts, if no other run's are left
    except OSError:
        pass
    print(f"Merged {len(parts)} parts into {out}.")


def _write(out: Path, settings: dict, data: dict) -> None:
    """ Save to `out` through a temporary of its own, not save_atomic's: two tasks that finish
    together both merge. """
    out.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=out.parent, prefix=out.name, suffix=".tmp")
    os.close(fd)
    torch.save({"settings": settings, "data": data}, tmp)
    Path(tmp).replace(out)
