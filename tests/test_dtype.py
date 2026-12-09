""" The library's precision is its own, whatever torch's global default is, so no script has
to set one: the mean field is float64, the spin model float32 state with float64 draws and
accumulators. """

import torch

from conftest import S1, WC
from rdme.mean_field import RDMIsingModelPoints, RDMWilsonCowan, RDMWilsonCowanPoints
from rdme.spin_model import SpinIsingModel


def _run(global_dtype):
    torch.set_default_dtype(global_dtype)    # the autouse fixture restores float64
    wc = RDMWilsonCowan(**WC, dt=0.2, hazard="poisson_cloglog")
    out = {"roots": wc.fixed_points()}
    out |= {f"wc.{k}": v for k, v in wc.entropy_trajectory(30, pb=False).items()}
    pts = RDMWilsonCowanPoints(**{**WC, "w_EE": [1.5, 2.5]}, dt=0.2, hazard="poisson_cloglog")
    out["points.m"] = pts.trajectory(30)["m"]
    ising = RDMIsingModelPoints([1.2375, 17.0], 0.0, 6.0, 0.5, 15.0, u_r=-15.0,
                                dt=0.5, hazard="poisson_cloglog")
    out["ising.sigma"] = ising.entropy_trajectory(30, pb=False)["sigma"]
    out["ising.w"] = ising.w
    return out


def test_the_mean_field_ignores_the_global_default_dtype():
    a, b = _run(torch.float32), _run(torch.float64)
    for k in b:
        assert a[k].dtype == torch.float64, k
        assert torch.equal(a[k], b[k]), k


def _spins(global_dtype):
    torch.set_default_dtype(global_dtype)
    torch.manual_seed(0)
    sm = SpinIsingModel(500, 17.0, **S1 | dict(hazard="poisson_cloglog", dt=0.5),
                        device="cpu", ic="random")
    sm.forward(100)
    return sm.trajectory(100) | sm.entropy_trajectory(100, chunk=64, lookahead=64)


def test_the_spin_model_ignores_the_global_default_dtype():
    """ Same draws and the same float64 accumulators either way: the scripts used to set a
    float64 default, and the spins must not have depended on it. """
    a, b = _spins(torch.float32), _spins(torch.float64)
    for k in b:
        assert torch.equal(a[k], b[k]), k


def test_ising_points_on_a_flattened_grid_come_back_on_its_axes():
    """ RDMIsingModelPoints over the columns of flatten_param_grid on a 2x2 (J, E) grid runs
    the systems the grid's cells name, one at a time on the batch's age grid, and returns them
    on the (J, E) axes. """
    import torch
    from rdme.mean_field import RDMIsingModel, flatten_param_grid
    kw = dict(beta=6.0, theta=0.5, tau_m=15.0, u_r=-15.0, dt=0.2,
              hazard="poisson_cloglog")
    J, E = torch.tensor([1.0, 17.0]), torch.tensor([0.0, 0.3])
    flat, shape, axes = flatten_param_grid({"J": J, "E": E})
    grid = RDMIsingModelPoints(**flat, **kw, grid_shape=shape, grid_axes=axes)
    m = grid.trajectory(50, pb=False)["m"]
    assert m.shape == (2, 2, 50, 1)
    for i in range(2):
        for j in range(2):
            one = RDMIsingModel(float(J[i]), float(E[j]), **kw, Q=grid.Q)
            one = one.trajectory(50, pb=False)["m"]
            assert torch.allclose(m[i, j], one, rtol=0, atol=1e-12)
