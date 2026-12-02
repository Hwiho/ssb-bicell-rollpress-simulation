"""Numerical edge regressions found during the second code review.

These artificial extremes exercise arithmetic domains, not real material ranges.
"""
from types import SimpleNamespace

import numpy as np
import pytest

from rollpress_sim.fem_bridge import material_table
from rollpress_sim.params import ParamSet, ParamSpec
from rollpress_sim.process import BeltStage, simulate
from rollpress_sim.stack import LayerSpec, StackSpec, StackState


def parameters():
    ps = ParamSet()
    for name, value in {"K": 0.001, "pc_in": 0, "M_dense": 100000, "n_el": 0}.items():
        ps.add(ParamSpec("mat.m." + name, value))
    return ps


@pytest.mark.parametrize("mass,rho,density", [
    (1e308, 1e-308, 0.5),  # mass / skeletal density overflows
    (1e-308, 1e308, 0.5),  # mass / skeletal density underflows
    (1, 1, 1e-320),       # finite dense thickness / inlet density overflows
])
def test_zero_pressure_cannot_bypass_invalid_thickness(mass, rho, density):
    spec = StackSpec("s", [LayerSpec("p", "porous", "m", mass, rho, density)])
    with pytest.raises(ValueError, match="numerical range"):
        simulate(spec, [BeltStage("isobaric", 1, 25, belt_pressure_MPa=0)], parameters())


def test_sum_of_finite_layer_thicknesses_must_remain_finite():
    spec = StackSpec("s", [LayerSpec("f1", "foil", "metal", thickness_um=1e308),
                           LayerSpec("f2", "foil", "metal", thickness_um=1e308)])
    with pytest.raises(ValueError, match="numerical range"):
        StackState(spec, parameters())


def test_zero_partition_survives_density_ratio_overflow():
    spec = StackSpec("s", [LayerSpec("p", "porous", "m", 1e-320, 1, 1e-320)])
    state = StackState(spec, parameters())
    assert state.HU() == pytest.approx(1)
    with np.errstate(all="raise", under="ignore"):
        response = state.compliance(np.array([0.0, 1.0]), 1, 0, 0)
    assert np.isfinite(response.HU).all()
    assert response.lmd.tolist() == [1.0, 1.0]
    assert response.ltd.tolist() == [1.0, 1.0]
    assert response.D[0, 0] == 1e-320


@pytest.mark.parametrize("density,mass", [(1e-18, 1e-16), (1e-320, 1e-320), (0.7, 100.0)])
def test_fem_material_table_matches_current_density_law(density, mass):
    spec = StackSpec("s", [LayerSpec("p", "porous", "m", mass, 1, density)])
    ps = parameters()
    hybrid = SimpleNamespace(map_params=ps, stacks={"s": spec})
    with np.errstate(all="raise", under="ignore"):
        table = material_table(None, hybrid, "s", n_points=3, p_max=1)["layers"][0]["hardening_table_K0"]
        current = StackState(spec, ps).compliance(np.array(table["axial_stress_MPa"]), 1, 0, 0)
    exported = np.array(table["relative_density"])
    strain = np.array(table["volumetric_plastic_strain_compaction_positive"])
    np.testing.assert_allclose(exported, current.D[0], rtol=1e-13, atol=0)
    assert exported[0] == density
    assert np.isfinite(strain).all()
    assert strain[0] == 0
    np.testing.assert_allclose(strain, np.log(current.D[0]) - np.log(density), rtol=1e-13, atol=0)
