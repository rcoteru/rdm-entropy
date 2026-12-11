""" rdme.runs.cli with a stand-in script: the subcommands, the task split, selection by name, and
the settings that name and fill the cache file. """

import pytest
import torch

from rdme.runs import chunks, cli

N = 10
DEFAULTS = dict(system="E1", preset=["f3det.J.async"], dt=0.1, tile=3, device="cpu",
                tol=1e-2,                                  # a setting with no option
                t=lambda s: 2 * s["dt"])                   # a default of the settings


def options(p):
    p.add_argument("--t", type=float)


@pytest.fixture
def script(tmp_path, monkeypatch):
    """ main() for a stand-in script, the units it computed, and what its plot received. """
    for k in ("SLURM_ARRAY_TASK_ID", "SLURM_ARRAY_TASK_COUNT", "SLURM_CPUS_PER_TASK"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("RDME_CACHE", str(tmp_path / "cache"))
    threads = torch.get_num_threads()
    log, plotted = [], []

    def compute(s, u):
        log.append(u)
        x = torch.arange(u.start, u.stop, dtype=torch.float64) * s.dt
        return {"x": x, "names": [f"c{k}" for k in u]}

    def main(*argv):
        cli.main(str(tmp_path / "scripts" / "fake.py"), DEFAULTS,
                 units=lambda s: chunks.tiles(N, s.tile), compute=compute,
                 plot=lambda s, d: plotted.append((s, d)), options=options, argv=list(argv))

    yield main, log, plotted, tmp_path / "cache"
    torch.set_num_threads(threads)


def test_run_then_plot(script):
    main, log, plotted, cache = script
    main("run")
    assert log == chunks.tiles(N, 3)
    assert len(list(cache.glob("fake_E1_*.pt"))) == 1   # merged, since every part exists
    main("plot")
    s, d = plotted[0]
    assert torch.equal(d["x"], torch.arange(N, dtype=torch.float64) * 0.1)
    assert d["names"] == [f"c{k}" for k in range(N)]
    assert s.t == pytest.approx(0.2)                # resolved from the settings


def test_settings_in_the_files(script):
    main, _, _, cache = script
    main("run", "--dt", "0.05")
    (out,) = cache.glob("fake_E1_*.pt")
    want = dict(system="E1", preset=["f3det.J.async"], dt=0.05, tile=3, tol=1e-2, t=0.1)
    assert torch.load(out, weights_only=False)["settings"] == want
    for p in (cache / "fake_E1").glob("*.pt"):
        assert torch.load(p, weights_only=False)["settings"] == want


def test_the_settings_pick_the_file(script):
    main, _, _, cache = script
    main("run")
    main("run", "--device", "meta", "--ntasks", "2")   # where it runs: the same file
    assert len(list(cache.glob("*.pt"))) == 1
    main("run", "--dt", "0.2")
    main("run", "--tile", "4")
    assert len(list(cache.glob("*.pt"))) == 3


def test_split_matches_single(script, tmp_path, monkeypatch):
    main, log, _, cache = script
    main("run")
    (single,) = cache.glob("*.pt")
    one = torch.load(single, weights_only=False)
    monkeypatch.setenv("RDME_CACHE", str(tmp_path / "split"))
    log.clear()
    for k in range(3):
        main("run", "--ntasks", "3", "--task", str(k))
        assert log[-len(chunks.tiles(N, 3)[k::3]):] == chunks.tiles(N, 3)[k::3]
    (split,) = (tmp_path / "split").glob("*.pt")
    assert split.name == single.name
    two = torch.load(split, weights_only=False)
    assert two["settings"] == one["settings"]
    assert torch.equal(two["data"]["x"], one["data"]["x"])


def test_array_environment(script, monkeypatch):
    main, log, _, cache = script
    monkeypatch.setenv("SLURM_ARRAY_TASK_ID", "1")
    monkeypatch.setenv("SLURM_ARRAY_TASK_COUNT", "2")
    monkeypatch.setenv("SLURM_CPUS_PER_TASK", "2")
    main("run")
    assert log == chunks.tiles(N, 3)[1::2]
    assert torch.get_num_threads() == 2
    assert not list(cache.glob("*.pt"))             # parts missing: not merged
    log.clear()
    main("run", "--task", "0")                      # the option wins
    assert log == chunks.tiles(N, 3)[0::2]
    assert len(list(cache.glob("*.pt"))) == 1       # the last task merges


def test_resume_and_merge(script):
    main, log, plotted, cache = script
    main("run", "--ntasks", "2")
    with pytest.raises(SystemExit) as e:            # half the parts: says which are missing
        main("plot")
    assert "cells00003-00005" in str(e.value) and not plotted
    with pytest.raises(SystemExit):
        main("merge")
    log.clear()
    main("run")                                     # the resume does only the rest
    assert log == chunks.tiles(N, 3)[1::2]
    (out,) = cache.glob("*.pt")
    out.unlink()
    main("plot")                                    # merges the parts first
    assert out.exists() and plotted


def test_unknown_names(script):
    main, log, _, _ = script
    with pytest.raises(SystemExit) as e:
        main("run", "--preset", "f3det.J.async", "nope")
    assert e.value.code == 2 and not log
    with pytest.raises(SystemExit):
        main("run", "--system", "E2")
    with pytest.raises(SystemExit):
        main("run", "--task", "3", "--ntasks", "3")


def test_list(script, capsys):
    main, _, _, _ = script
    main("list")
    out = capsys.readouterr().out
    assert "E1 preset:" in out and "f3det.J.cycle" in out and "f5.w_EI.onset" in out


def test_find_matches_on_the_named_settings(script):
    main, _, _, cache = script
    main("run", "--tile", "4")
    main("run", "--dt", "0.05")
    fake = cache.parent / "scripts" / "fake.py"
    # any tile: the --tile 4 run
    assert torch.equal(cli.find(fake, system="E1", dt=0.1)["x"],
                       torch.arange(N, dtype=torch.float64) * 0.1)
    assert cli.find(fake, system="E1", dt=0.05)["x"][1] == pytest.approx(0.05)
    with pytest.raises(SystemExit, match="--dt 0.2"):
        cli.find(fake, system="E1", dt=0.2)
