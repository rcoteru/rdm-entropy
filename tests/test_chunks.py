""" rdme.runs.chunks with a stand-in compute: the split into tasks, resuming, merge order, a missing
part, and the settings saved with the data. """

import pytest
import torch

from rdme.runs import chunks, io

N, TILE = 10, 3       # four tiles, the last short
SETTINGS = {"dt": 0.1, "tile": TILE}


def setup(tmp_path):
    out = tmp_path / "script_MAP_0123abcd.pt"
    return out, chunks.tiles(N, TILE), lambda u: chunks.part(out, u)


def compute(log):
    def f(u):
        log.append(u)
        x = torch.arange(u.start, u.stop, dtype=torch.float64)
        return {"x": x, "sq": x ** 2, "names": [f"c{k}" for k in u]}
    return f


def test_tiles_and_part_names(tmp_path):
    out, units, path = setup(tmp_path)
    assert units == [range(3), range(3, 6), range(6, 9), range(9, 10)]
    assert path(units[1]) == tmp_path / "script_MAP" / "0123abcd-cells00003-00005.pt"
    assert chunks.part(out, ("f3det.J.async", "poisson_logit", 0.125)).name == \
        "0123abcd-f3det.J.async-poisson_logit-0.125.pt"


@pytest.mark.parametrize("n", [1, 2, 3, 5])
def test_split_covers_every_unit_once(tmp_path, n):
    out, units, path = setup(tmp_path)
    done = []
    for i in range(n):
        log = []
        chunks.run(units, compute(log), path, i, n, settings=SETTINGS)
        assert log == units[i::n]
        done += log
    assert sorted(done, key=lambda u: u.start) == units
    assert not chunks.missing(units, path) and chunks.ready(units, path, out)


def test_bad_task(tmp_path):
    _, units, path = setup(tmp_path)
    with pytest.raises(ValueError):
        chunks.run(units, compute([]), path, 4, 4)


def test_skips_existing_parts(tmp_path):
    _, units, path = setup(tmp_path)
    log = []
    chunks.run(units, compute(log), path, 1, 2)
    assert log == [units[1], units[3]]
    log.clear()
    chunks.run(units, compute(log), path)
    assert log == [units[0], units[2]]       # the resume does only what is missing
    log.clear()
    chunks.run(units, compute(log), path, overwrite=True)
    assert log == units


def test_merge_order_and_settings(tmp_path):
    out, units, path = setup(tmp_path)
    for u in reversed(units):                # written out of order
        chunks.run([u], compute([]), path, settings=SETTINGS)
    chunks.merge(units, path, out)
    d = torch.load(out)
    assert d["settings"] == SETTINGS
    assert torch.equal(d["data"]["x"], torch.arange(N, dtype=torch.float64))
    assert torch.equal(d["data"]["sq"], torch.arange(N, dtype=torch.float64) ** 2)
    assert d["data"]["names"] == [f"c{k}" for k in range(N)]
    assert torch.load(path(units[2]))["settings"] == SETTINGS   # and in every part
    chunks.merge(units, path, out)           # idempotent
    assert torch.equal(torch.load(out)["data"]["x"], d["data"]["x"])
    assert not list(tmp_path.glob("*.tmp"))


def test_merge_post_sees_every_unit(tmp_path):
    out, units, path = setup(tmp_path)
    chunks.run(units, compute([]), path, settings=SETTINGS)
    chunks.merge(units, path, out, post=lambda d: d | {"total": [float(d["x"].sum())]})
    m = torch.load(out, weights_only=False)
    assert m["data"]["total"] == [float(sum(range(N)))]
    assert m["settings"] == SETTINGS


def test_missing_part(tmp_path):
    out, units, path = setup(tmp_path)
    chunks.run(units[:2] + units[3:], compute([]), path)
    assert not chunks.ready(units, path, out)
    with pytest.raises(chunks.MissingParts) as e:
        chunks.merge(units, path, out)
    assert e.value.paths == [path(units[2])] and str(path(units[2])) in str(e.value)
    assert not out.exists()


def test_parts_with_other_settings(tmp_path):
    out, units, path = setup(tmp_path)
    chunks.run(units[:2], compute([]), path, settings=SETTINGS)
    chunks.run(units[2:], compute([]), path, settings=SETTINGS | {"dt": 0.05})
    with pytest.raises(ValueError):
        chunks.merge(units, path, out)


def test_saves_through_save_atomic(tmp_path, monkeypatch):
    _, units, path = setup(tmp_path)
    saved = []
    monkeypatch.setattr(io, "save_atomic", lambda obj, p: saved.append(p))
    chunks.run(units, compute([]), path)
    assert saved == [path(u) for u in units]


def test_cache_root(monkeypatch, tmp_path):
    monkeypatch.delenv("RDME_CACHE", raising=False)
    assert chunks.cache_root(tmp_path / "cache") == tmp_path / "cache"
    monkeypatch.setenv("RDME_CACHE", str(tmp_path / "scratch"))
    assert chunks.cache_root(tmp_path / "cache") == tmp_path / "scratch"
