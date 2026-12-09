""" rdme.setups: every name resolves, and a chart moves several parameters at once, both in
the named points and in a batch. """

import dataclasses

import pytest
import torch

from rdme.setups import EI, SYSTEMS, Axis, Chart, Mark, Sweep


def test_every_name_resolves_to_a_full_parameter_set():
    for s in SYSTEMS.values():
        for n in s.names():
            assert s.point(n).keys() >= s.base.keys(), n


def _to(c):
    c = dict(c)
    J, g = c.pop("J"), c.pop("g")
    return c | dict(w_EE=J, w_EI=J, w_IE=-g * J, w_II=-g * J)


def _from(p):
    p = dict(p)
    J, w_IE = p.pop("w_EE"), p.pop("w_IE")
    del p["w_EI"], p["w_II"]
    return p | dict(J=J, g=-w_IE / J)


# equal rows, inhibition g times excitation: Fig. 5 is J = 960, g = 1.25
GAIN = Chart(("J", "g"), _to, _from)
EIG = dataclasses.replace(EI, axes=EI.axes | {"g": Axis("g", 0.0, 2.0)}, sweeps=(
    *EI.sweeps.values(),
    Sweep("fig5", "g", 1.0, 1.5, 6, chart=GAIN, marks={"onset": Mark(1.1, "")}),
))


def test_a_point_in_a_chart():
    assert EIG.coords("fig5", GAIN)["J"] == 960.0
    assert EIG.coords("fig5", GAIN)["g"] == pytest.approx(1.25)
    p = EIG.point("fig5.g.onset")
    assert (p["w_EE"], p["w_EI"]) == (960.0, 960.0)
    assert p["w_IE"] == p["w_II"] == pytest.approx(-1056.0)


def test_the_slice_holds_only_the_points_in_the_chart():
    """ fig5.w_EI.onset has w(E→I) != w(E→E), so it is no (J, g) point. """
    assert set(EIG.on_slice("fig5", ("g",), GAIN)) == {"fig5", "fig5.w_EI.async", "fig5.g.onset"}
    with pytest.raises(ValueError):
        EIG.coords("fig5.w_EI.onset", GAIN)


def test_a_batch_along_a_chart_coordinate():
    s = EIG.sweeps["fig5.g"]
    fixed = {k: v for k, v in EIG.coords(s.at, s.chart).items() if k != s.axis}
    mf = EIG.batch(**EIG.params(dict(fixed, g=s.values()), s.chart), dt=0.1,
                   hazard="poisson_cloglog")
    g = s.values().to(mf.w.dtype)
    assert torch.equal(mf.w[:, 0, 1], -960.0 * g) and torch.equal(mf.w[:, 1, 1], -960.0 * g)
    assert torch.all(mf.w[:, :, 0] == 960.0)
