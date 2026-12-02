""" Small utilities for the scripts -- run durations, cache naming --
rather than for the model. The file exists so that an array utility or a path rule does not
have to live in a physics module to be shared between scripts. """

from __future__ import annotations

import functools
import hashlib
import warnings
from collections.abc import Mapping, Sequence
from pathlib import Path

import torch


# Renamed parameters
# ~~~~~~~~~~~~~~~~~~
#
# The membrane time constant was tau_int (tau_int_E, tau_int_I) before it took the paper's name
# tau_m. Old keywords still work, with a DeprecationWarning, and old caches are still found.

TAU_M_RENAMES = {"tau_int": "tau_m", "tau_int_E": "tau_m_E", "tau_int_I": "tau_m_I"}


def renamed_kwargs(fn):
    """ Accept the old keyword names of TAU_M_RENAMES in calls to fn, with a
    DeprecationWarning. """
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        for old, new in TAU_M_RENAMES.items():
            if old in kwargs:
                if new in kwargs:
                    raise TypeError(f"{fn.__qualname__}() got both {old!r} and {new!r}")
                warnings.warn(f"{old!r} is deprecated; use {new!r}", DeprecationWarning,
                              stacklevel=2)
                kwargs[new] = kwargs.pop(old)
        return fn(*args, **kwargs)
    return wrapper


def grab_closest_idxs(vector: torch.Tensor, values: Sequence[float]) -> list[int]:
    """ Indices of the entries of `vector` closest to each of `values`. """
    return [int(torch.argmin((vector - value).abs())) for value in values]


# Durations
# ~~~~~~~~~

def n_steps(ms: float, dt: float, *, name: str = "duration") -> int:
    """ Steps for a physical duration of `ms` milliseconds at solver step `dt`.

    Runs are specified in ms, not in steps. A step count is a statement about the solver and
    says nothing about the system: the same 20000 steps is 20000 ms at dt = 1 and 4000 ms at
    dt = 0.2, so a dt refinement done on a fixed step count silently shortens the window it
    measures, and two scripts at different dt cannot be compared by the numbers at the top of
    them. In ms, equilibration is "long enough for the slowest timescale in the model" and the
    recording is "this many periods", which are the statements actually meant.

    Rounds to the nearest step, so a duration that is not a multiple of dt costs at most half a
    step; the realized duration is `n_steps(ms, dt) * dt`, which is what a dump should report
    if the difference ever matters. Raises below one step, which is a duration that was meant
    in ms and given in steps, or a dt that is coarser than the window. """
    if not ms > 0 or not dt > 0:
        raise ValueError(f"{name} and dt must be positive, got {name}={ms}, dt={dt}")
    n = round(ms / dt)
    if n < 1:
        raise ValueError(f"{name}={ms} ms is shorter than one step of dt={dt} ms")
    return n


# Cache naming
# ~~~~~~~~~~~~

def _stable(v):
    """ A value's identity for hashing, normalized so that equal runs hash equal.

    Numbers collapse to float, because J=4 and J=4.0 are the same model and would otherwise
    get separate caches. Tensors hash by their contents rather than by their id, which is what
    makes this work for the swept axes of the grid scripts. Mappings sort by key, so a dict
    rebuilt in a different order is still the same run. """
    if torch.is_tensor(v):
        return ("tensor", tuple(v.flatten().tolist()), tuple(v.shape))
    if isinstance(v, Mapping):
        return tuple((k, _stable(v[k])) for k in sorted(v))
    if isinstance(v, (list, tuple)):
        return tuple(_stable(x) for x in v)
    if isinstance(v, bool):          # before int: True == 1, but it does not mean 1
        return ("bool", v)
    if isinstance(v, (int, float)):
        return float(v)
    return v


def cache_path(script: str, key: Mapping, *, tag: str = "",
               root: str | Path = "cache", suffix: str = ".pt") -> Path:
    """ Cache file for `script` run at parameters `key`, named so the parameters pick the file.

    Changing any parameter changes the hash, so a run never finds a cache another parameter
    set wrote and there is no `overwrite` flag to remember -- the old file simply stays where
    it is, which also means switching between parameter sets costs nothing after the first
    run of each. `tag` is a readable prefix (a regime name, say) so the directory can still be
    read by eye.

    What this does NOT catch is a change to the code: the same parameters through a fixed
    model still hash the same. That is the one case still worth an explicit re-run.

    A run saved before tau_int was renamed tau_m hashed the old name: if no file exists under
    the current key, the same key with the old names is tried, and that file is returned if it
    exists. """
    def path(k):
        h = hashlib.sha1(repr(_stable(k)).encode()).hexdigest()[:8]
        return Path(root) / ("_".join(p for p in (script, tag, h) if p) + suffix)
    new = path(key)
    if not new.exists():
        old = path(_legacy_names(key))
        if old.exists():
            return old
    return new


def _legacy_names(v):
    """ v with every mapping key renamed tau_m -> tau_int (TAU_M_RENAMES reversed). """
    if isinstance(v, Mapping):
        back = {new: old for old, new in TAU_M_RENAMES.items()}
        return {back.get(k, k): _legacy_names(x) for k, x in v.items()}
    return v


def save_atomic(obj, path: str | Path) -> None:
    """ torch.save through a temporary and a rename: a reader, or the resume after a crash,
    sees the previous version or the new one, never a half-written file. Call it after every
    unit of work so an interrupted run keeps what it measured. """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)
