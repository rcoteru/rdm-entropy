""" tau_int was renamed tau_m: the old keyword still builds the same model, with a
DeprecationWarning, and a cache saved under the old name is still found. """

import pytest
import torch

import rdme.helpers as hlp
from rdme.mean_field import RDMIsingModel, RDMWilsonCowanPoints
from rdme.spin_model import SpinIsingModel

KW = dict(J=2.0, E=0.5, beta=2.0, theta=1.0, dt=0.25, hazard="poisson_cloglog")


def test_tau_int_keyword_is_a_deprecated_alias_of_tau_m():
    new = RDMIsingModel(**KW, tau_m=6.0)
    with pytest.warns(DeprecationWarning, match="tau_int"):
        old = RDMIsingModel(**KW, tau_int=6.0)
    assert torch.equal(old.alpha_m, new.alpha_m) and torch.equal(old.R, new.R)
    with pytest.warns(DeprecationWarning, match="tau_int"):
        assert torch.equal(SpinIsingModel(10, **KW, tau_int=6.0).alpha_m,
                           SpinIsingModel(10, **KW, tau_m=6.0).alpha_m)
    with pytest.warns(DeprecationWarning, match="tau_int_E"):
        RDMWilsonCowanPoints(0.8, 1.0, 1.0, -1.0, -1.0, 0.5, 0.5, 2.0, 2.0, 1.0, 1.0,
                             tau_int_E=6.0, tau_m_I=8.0, dt=0.25, hazard="poisson_cloglog")
    with pytest.raises(TypeError, match="both"):
        RDMIsingModel(**KW, tau_m=6.0, tau_int=6.0)


def test_cache_saved_under_tau_int_is_found(tmp_path):
    key = dict(J=1.0, tau_m_E=20.0, dt=0.1)
    fresh = hlp.cache_path("s", key, root=tmp_path)
    old = hlp.cache_path("s", dict(J=1.0, tau_int_E=20.0, dt=0.1), root=tmp_path)
    assert fresh != old
    old.touch()
    assert hlp.cache_path("s", key, root=tmp_path) == old
    fresh.touch()              # a file under the new name wins
    assert hlp.cache_path("s", key, root=tmp_path) == fresh
