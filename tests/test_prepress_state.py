"""Prepress state transfer checks: numerical continuity, not material validation."""
from dataclasses import asdict, replace
import json

import numpy as np
import pytest

from rollpress_sim.process import BeltStage, Options, RollStage, solve_belt, solve_roll
from rollpress_sim.stack import LayerSpec, StackSpec, StackState
from rollpress_sim.synthetic import STACK, true_params


def fixture_state():
    params = true_params().with_values({'glob.psi_td': .03})
    return StackSpec.from_dict(STACK), params


def roll(load, *, speed=1., temperature=25.):
    return RollStage('M1', 200., 'force', speed, temperature, 100., line_load_set_N_mm=load)


def assert_same_unloaded(actual, expected):
    np.testing.assert_allclose(actual.D(), expected.D(), rtol=1e-9, atol=1e-12)
    np.testing.assert_allclose(actual.hU(), expected.hU(), rtol=1e-9, atol=1e-9)
    np.testing.assert_allclose(actual.pc, expected.pc, rtol=1e-8, atol=1e-7)


def test_prepress_rebase_reload_matches_continuous_roll_history():
    spec, params = fixture_state()
    continuous = StackState(spec, params)
    solve_roll(continuous, roll(1000.), params, Options())
    pre_md, pre_td = continuous.lam_md - 1, continuous.lam_td - 1
    transferred = continuous.rebase_unloaded(stack_id='bicell_after_prepress')
    # The public JSON representation must preserve each layer's compression history.
    restored = StackSpec.from_dict(json.loads(json.dumps(asdict(transferred))))
    resumed = StackState(restored, params)
    assert restored.stack_id == 'bicell_after_prepress'
    assert resumed.lam_md == resumed.lam_td == 1.
    assert pre_md > 0 and pre_td > 0
    assert_same_unloaded(resumed, continuous)
    for stage in (roll(1500., speed=2., temperature=60.), roll(500.)):
        solve_roll(continuous, stage, params, Options())
        solve_roll(resumed, stage, params, Options())
        assert_same_unloaded(resumed, continuous)
        assert (1 + pre_md) * resumed.lam_md - 1 == pytest.approx(continuous.lam_md - 1, abs=1e-10)
        assert (1 + pre_td) * resumed.lam_td - 1 == pytest.approx(continuous.lam_td - 1, abs=1e-10)


def test_lower_equivalent_belt_pressure_preserves_memory_but_reset_does_not():
    spec, params = fixture_state()
    prior = StackState(spec, params)
    prior.apply(900., 1., .08, .03)
    transferred = prior.rebase_unloaded()
    remembered = StackState(transferred, params)
    reset_layers = [replace(layer, pc_in_MPa=None) if layer.kind == 'porous' else layer
                    for layer in transferred.layers]
    forgotten = StackState(StackSpec('incorrect_memory_reset', reset_layers), params)
    before_D, before_h, before_pc = remembered.D().copy(), remembered.hU().copy(), remembered.pc.copy()
    belt = BeltStage('isobaric', 10., 25., belt_pressure_MPa=450.)
    out = solve_belt(remembered, belt, params, Options())
    assert out['peak_pressure_MPa'] * out['rate_factor'] < min(before_pc[remembered.porous])
    np.testing.assert_allclose(remembered.D(), before_D, rtol=0, atol=1e-14)
    np.testing.assert_allclose(remembered.hU(), before_h, rtol=0, atol=1e-11)
    np.testing.assert_allclose(remembered.pc, before_pc, rtol=0, atol=1e-12)
    solve_belt(forgotten, belt, params, Options())
    assert np.all(forgotten.D()[forgotten.porous] > remembered.D()[remembered.porous])
    assert forgotten.HU() < remembered.HU()


def test_rebase_conserves_current_areal_mass_and_foil_thickness_without_mutation():
    spec, params = fixture_state()
    state = StackState(spec, params)
    state.apply(900., 1., .08, .03)
    before = state.snapshot()
    area = state.lam_md * state.lam_td
    result = state.rebase_unloaded(stack_id='new_reference')
    assert area > 1.
    for i, (old, layer) in enumerate(zip(spec.layers, result.layers)):
        assert layer.name == old.name and layer.material == old.material
        if old.kind == 'porous':
            expected_mass = old.areal_mass_g_m2 / area
            assert layer.areal_mass_g_m2 == pytest.approx(expected_mass, rel=1e-13)
            assert layer.areal_mass_g_m2 == pytest.approx(old.skeletal_density_g_cm3 * state.b[i] / area)
            assert layer.D_in == pytest.approx(state.D()[i], abs=1e-14)
            assert layer.pc_in_MPa == pytest.approx(state.pc[i])
        else:
            assert layer.thickness_um == pytest.approx(state.hU()[i], rel=1e-13)
            assert layer.thickness_um == pytest.approx(old.thickness_um / area, rel=1e-13)
            assert layer.pc_in_MPa is None
    assert state.snapshot() == before
    assert spec.stack_id == STACK['stack_id']
    assert spec.layers[0].areal_mass_g_m2 == STACK['layers'][0]['areal_mass_g_m2']
    resumed = StackState(result, params)
    assert_same_unloaded(resumed, state)
    assert resumed.areal_mass_balance_error() < 1e-13


def test_same_material_layers_can_have_distinct_pressure_memory_and_fallback():
    params = true_params()
    spec = StackSpec('different_histories', [
        LayerSpec('se_high', 'porous', 'se', 40., 1.86, .8, pc_in_MPa=600.),
        LayerSpec('se_low', 'porous', 'se', 40., 1.86, .8, pc_in_MPa=200.),
        LayerSpec('se_default', 'porous', 'se', 40., 1.86, .8),
        LayerSpec('se_zero', 'porous', 'se', 40., 1.86, .8, pc_in_MPa=0.),
    ])
    state = StackState(spec, params)
    np.testing.assert_allclose(state.pc, [600., 200., params.material('se')['pc_in'], 0.])
    np.testing.assert_allclose(state.pc_in, state.pc)
    state.apply(400., 1., 0., 0.)
    assert state.D()[0] == pytest.approx(.8)
    assert state.D()[1] > .8
    assert state.D()[3] > state.D()[1]
    np.testing.assert_allclose(state.pc, [600., 400., 400., 400.])


@pytest.mark.parametrize('invalid', [np.nan, np.inf, -np.inf, -1.])
def test_layer_rejects_invalid_pressure_memory(invalid):
    with pytest.raises(ValueError):
        LayerSpec('se', 'porous', 'se', 40., 1.86, .8, pc_in_MPa=invalid)


@pytest.mark.parametrize('pressure', [0., 100.])
def test_foil_rejects_porous_pressure_memory(pressure):
    with pytest.raises(ValueError):
        LayerSpec('foil', 'foil', 'nicuni', thickness_um=10., pc_in_MPa=pressure)


def test_saturated_density_transfer_preserves_finite_log_porosity():
    params = true_params().with_values({'mat.se.K': .1})
    spec = StackSpec('saturated', [LayerSpec('se', 'porous', 'se', 40., 1.86, .8)])
    continuous = StackState(spec, params)
    continuous.apply(900., 1., .08, .03)
    assert continuous.D()[0] == 1.  # Physical porosity is positive, below float density resolution.
    expected_log = continuous.log_porosity_in[0] - continuous.K[0] * (continuous.pc[0] - continuous.pc_in[0])
    transferred = continuous.rebase_unloaded()
    layer = transferred.layers[0]
    assert layer.D_in == 1.
    assert np.isfinite(layer.log_porosity_in) and layer.log_porosity_in < 0
    assert layer.log_porosity_in == pytest.approx(expected_log)
    resumed = StackState(StackSpec.from_dict(json.loads(json.dumps(asdict(transferred)))), params)
    assert_same_unloaded(resumed, continuous)
    continuous.apply(1100., 1., .08, .03)
    resumed.apply(1100., 1., .08, .03)
    assert_same_unloaded(resumed, continuous)
    continuous_log = continuous.log_porosity_in - continuous.K * (continuous.pc - continuous.pc_in)
    resumed_log = resumed.log_porosity_in - resumed.K * (resumed.pc - resumed.pc_in)
    np.testing.assert_allclose(resumed_log, continuous_log, rtol=1e-13)
    with pytest.raises(ValueError):
        LayerSpec('missing_log', 'porous', 'se', 40., 1.86, 1.)
