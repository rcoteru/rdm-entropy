""" The scripts' files: their caches, named by a hash of their settings and written atomically,
and their figures, with the colours they share. """

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from pathlib import Path

import torch

POP_COLORS = {"E": "C3", "I": "C0", "tot": "k"}
# matplotlib settings of the paper figures: STIX to match the LaTeX text, sized for a 6 in
# text width
PAPER_RC = {"font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 8,
            "axes.labelsize": 8, "axes.titlesize": 8, "legend.fontsize": 7,
            "xtick.labelsize": 7, "ytick.labelsize": 7, "lines.linewidth": 1.0,
            "lines.markersize": 3.5}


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
    model still hash the same. That is the one case still worth an explicit re-run. """
    h = hashlib.sha1(repr(_stable(key)).encode()).hexdigest()[:8]
    return Path(root) / ("_".join(p for p in (script, tag, h) if p) + suffix)


def save_atomic(obj, path: str | Path) -> None:
    """ torch.save through a temporary and a rename: a reader, or the resume after a crash,
    sees the previous version or the new one, never a half-written file. Call it after every
    unit of work so an interrupted run keeps what it measured. """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


def fig_dir(script: str | Path, sub: str) -> Path:
    """ <script's folder>/figures/<script>/<sub>, created: where a script's figures and tables
    for one system, point, sweep or map go. """
    out = Path(script).parent / "figures" / Path(script).stem / sub
    out.mkdir(parents=True, exist_ok=True)
    return out


def save_figs(figs: Mapping, script: str | Path, sub: str, ext: str = "png",
              **savefig) -> list[Path]:
    """ Save each figure as fig_dir(script, sub)/<name>.<ext> (savefig's keywords passed on)
    and return the paths. """
    out = fig_dir(script, sub)
    paths = []
    for name, fig in figs.items():
        paths.append(out / f"{name}.{ext}")
        fig.savefig(paths[-1], **savefig)
    print(f"Saved {len(paths)} figure(s) to {out}: {', '.join(p.name for p in paths)}")
    return paths
