"""Layer-specific prepress history must match the FEM inlet-anchored curves."""
from types import SimpleNamespace

import numpy as np
import pytest

from rollpress_sim.fem_bridge import material_table
from rollpress_sim.stack import StackSpec, StackState
from rollpress_sim.synthetic import true_params


def hybrid(layers):
    spec = StackSpec.from_dict({"stack_id": "prepressed", "layers": [
        {"name": name, "kind": "porous", "material": "cathode", "areal_mass_g_m2": 250,
         "skeletal_density_g_cm3": 3.6, "D_in": .85, **overrides}
        for name, overrides in layers
    ]})
    return SimpleNamespace(map_params=true_params(), stacks={spec.stack_id: spec})


def test_each_layer_uses_its_own_prepress_anchor_and_matches_stack_law():
    hyb = hybrid([("top", {"pc_in_MPa": 600.0}), ("bottom", {"pc_in_MPa": 100.0})])
    state = StackState(hyb.stacks["prepressed"], hyb.map_params)
    tables = material_table(None, hyb, "prepressed", n_points=5, p_max=1000)["layers"]
    for index, (table, anchor) in enumerate(zip(tables, (600.0, 100.0))):
        pressure = np.array(table["hardening_table_K0"]["axial_stress_MPa"])
        density = np.array(table["hardening_table_K0"]["relative_density"])
        assert table["pc_in_MPa"] == pressure[0] == anchor
        assert density[0] == pytest.approx(.85)
        expected = 1 - (1 - .85) * np.exp(-.0015 * (pressure - anchor))
        np.testing.assert_allclose(density, expected, rtol=1e-14)
        np.testing.assert_allclose(density, state.compliance(pressure, 1.0, 0, 0).D[index], rtol=1e-14)
        assert table["D_a"] == pytest.approx(1 - (1 - .85) * np.exp(.0015 * anchor))
        strain = table["hardening_table_K0"]["volumetric_plastic_strain_compaction_positive"]
        np.testing.assert_allclose(strain, np.log(density / .85), atol=1e-15)


def test_missing_anchor_preserves_material_fallback_and_zero_is_explicit():
    hyb = hybrid([("legacy", {}), ("explicit_none", {"pc_in_MPa": None}), ("zero", {"pc_in_MPa": 0.0})])
    tables = material_table(None, hyb, "prepressed", n_points=3, p_max=400)["layers"]
    assert [t["pc_in_MPa"] for t in tables] == [300.0, 300.0, 0.0]
    assert tables[0]["hardening_table_K0"] == tables[1]["hardening_table_K0"]
    assert tables[-1]["D_a"] == pytest.approx(.85)
    assert tables[-1]["hardening_table_K0"]["axial_stress_MPa"][0] == 0.0


def test_pressure_limit_uses_effective_layer_anchor_not_material_default():
    low = hybrid([("low", {"pc_in_MPa": 100.0})])
    # Allowed even though the material's legacy anchor is 300 MPa.
    table = material_table(None, low, "prepressed", n_points=2, p_max=200)["layers"][0]
    assert table["hardening_table_K0"]["axial_stress_MPa"] == [100.0, 200.0]
    high = hybrid([("high", {"pc_in_MPa": 800.0})])
    with pytest.raises(ValueError, match="high"):
        material_table(None, high, "prepressed", n_points=2, p_max=700)


def test_saturated_density_uses_preserved_log_porosity_without_log_zero():
    hyb = hybrid([("dense", {"D_in": 1.0, "pc_in_MPa": 800.0, "log_porosity_in": -100.0})])
    table = material_table(None, hyb, "prepressed", n_points=4, p_max=1200)["layers"][0]
    pressure = np.array(table["hardening_table_K0"]["axial_stress_MPa"])
    density = np.array(table["hardening_table_K0"]["relative_density"])
    expected = -np.expm1(-100.0 - .0015 * (pressure - 800.0))
    np.testing.assert_array_equal(density, expected)
    assert np.isfinite(density).all()
    assert table["D_a"] == pytest.approx(1 - np.exp(-100.0 + .0015 * 800.0))
    state = StackState(hyb.stacks["prepressed"], hyb.map_params)
    np.testing.assert_array_equal(density, state.compliance(pressure, 1.0, 0, 0).D[0])
