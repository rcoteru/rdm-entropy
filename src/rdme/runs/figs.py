""" Saving the scripts' figures, and the colours they share. """

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

from matplotlib.figure import Figure

POP_COLORS = {"E": "C3", "I": "C0", "tot": "k"}


def save(figs: Mapping[str, Figure], dir: str | Path, ext: str = "png") -> list[Path]:
    """ Save each figure as <dir>/<name>.<ext> and return the paths. """
    out = Path(dir)
    out.mkdir(parents=True, exist_ok=True)
    paths = []
    for name, fig in figs.items():
        paths.append(out / f"{name}.{ext}")
        fig.savefig(paths[-1])
    print(f"Saved {len(paths)} figure(s) to {out}: {', '.join(p.name for p in paths)}")
    return paths
