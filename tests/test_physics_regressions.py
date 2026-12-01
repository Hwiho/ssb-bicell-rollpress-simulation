"""Regression checks for numerical consistency, limits and stage history.

Synthetic coefficients are test fixtures, not validated battery material data.
"""
import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rollpress_sim.params import ParamSet, ParamSpec
from rollpress_sim.process import (
    BeltStage, Options, RollStage, _loading_curve, _nip_force,
    hitchcock_C, rate_factor, simulate, solve_belt, solve_roll,
)
from rollpress_sim.stack import LayerSpec, StackSpec, StackState, default_pressure_grid
from rollpress_sim.synthetic import STACK, true_params


@pytest.fixture
def sample():
    spec = StackSpec.from_dict(STACK)
    ps = true_params()
    return spec, ps, StackState(spec, ps)


def roll(**kw):
    args = dict(machine_id="M1", roll_diameter_mm=200, control_mode="force",
                speed_m_min=1, temp_C=25, width_mm=100, line_load_set_N_mm=800)
    args.update(kw)
    return RollStage(**args)


@pytest.mark.parametrize("value", [0, -1, math.nan, math.inf])
def test_layer_mass_and_foil_thickness_must_be_positive(value):
    with pytest.raises(ValueError):
        LayerSpec("p", "porous", "m", value, 2, 0.7)
    with pytest.raises(ValueError):
        LayerSpec("f", "foil", "m", thickness_um=value)


def test_stack_cannot_be_empty_or_repeat_layer_names():
    with pytest.raises(ValueError):
        StackSpec("empty", [])
    foil = LayerSpec("f", "foil", "m", thickness_um=10)
    with pytest.raises(ValueError):
        StackSpec("duplicate", [foil, foil])


def test_high_preconsolidation_anchor_is_finite():
    spec = StackSpec("p", [LayerSpec("p", "porous", "m", 100, 2, 0.6)])
    ps = ParamSet()
    for name, value in {"K": 1, "pc_in": 1000, "M_dense": 1e5, "n_el": 2}.items():
        ps.add(ParamSpec(f"mat.m.{name}", value))
    state = StackState(spec, ps)
    assert state.D()[0] == pytest.approx(0.6)
    c = state.compliance(np.array([0, 500, 1001]), 1, 0, 0)
    assert np.all(np.isfinite(c.HU))
    assert c.D[0, :2] == pytest.approx([0.6, 0.6])
    assert c.D[0, 2] == pytest.approx(1 - 0.4 * math.exp(-1))


def test_pressure_grid_is_valid_even_at_small_pressure_cap():
    p = default_pressure_grid(1e-4, n=8)
    assert p[0] == 0 and p[-1] == pytest.approx(1e-4)
    assert np.all(np.diff(p) > 0)
    for p in ([1, 2], [0, 1, 1], [0, math.nan], [0, -1]):
        with pytest.raises(ValueError, match="pressure grid"):
            Options(p_grid=np.array(p))


def test_interpolated_unloading_pressure_is_continuous(sample):
    _, _, state = sample
    c = state.compliance(np.array([0, 400, 1000]), 1, 0.08, 0)
    p = 700.0
    a = c.at(p)
    loaded = float(np.interp(p, c.p, c.HL))
    assert (a["HU"] - loaded) / a["Ce"] == pytest.approx(p, rel=1e-13)


def test_gap_inversion_rejects_unattainable_gap(sample):
    _, _, state = sample
    c = state.compliance(np.array([0, 100, 200]), 1, 0, 0)
    with pytest.raises(ValueError, match="outside"):
        c.p_at_thickness(c.HL[-1] - 1)
    assert c.p_at_thickness(state.HU() + 20) == 0


def test_linear_elastic_limit_is_not_silently_clipped(sample):
    _, _, state = sample
    before = state.snapshot()
    with pytest.raises(ValueError, match="linear-elastic"):
        state.apply(100000, 1, 0.08, 0)
    assert state.snapshot() == before


def test_supported_loading_curve_retains_normal_pressure_range(sample):
    _, _, state = sample
    c = _loading_curve(state, Options(), 1, 0.08, 0)
    assert c.p[-1] >= 1000
    assert np.all(c.elastic_strain < 0.5)
    assert np.all(np.diff(c.HL) < 0)


def test_exact_nip_force_satisfies_hitchcock_and_integrals(sample):
    _, _, state = sample
    c = _loading_curve(state, Options(), 1, 0.08, 0)
    H = float(np.interp(700, c.p, c.HL))
    R = 100.0
    C = hitchcock_C(210000, 0.3)
    F, peak, lin, lout, Rp, converged = _nip_force(state, c, H, state.HU(), R, C, c.p[-1])
    assert converged
    assert Rp == pytest.approx(R * (1 + C * F / ((state.HU() - H) / 1000)), rel=1e-13)
    assert lin**2 / Rp * 1000 == pytest.approx(state.HU() - H)
    # Independently integrate the loading branch at high quadrature resolution.
    xx, ww = np.polynomial.legendre.leggauss(400)
    s, w = (xx + 1) / 2, ww / 2
    fin = lin * np.dot(w, c.p_at_thickness(H + (state.HU() - H) * s**2))
    a = c.at(peak)
    fout = 2 / 3 * lout * (a["HU"] - H) / a["Ce"]
    assert F == pytest.approx(fin + fout, rel=3e-3)


@pytest.mark.parametrize("mode", ["force", "gap"])
def test_out_of_grid_roll_targets_fail_without_advancing(sample, mode):
    _, ps, state = sample
    before = state.snapshot()
    st = roll(control_mode=mode, line_load_set_N_mm=10000, gap_set_um=10)
    with pytest.raises(ValueError, match="outside"):
        solve_roll(state, st, ps, Options(p_grid=np.array([0, 1, 2])))
    assert state.snapshot() == before


def test_out_of_grid_belt_gap_fails_without_advancing(sample):
    _, ps, state = sample
    before = state.snapshot()
    with pytest.raises(ValueError, match="outside"):
        solve_belt(state, BeltStage("isochoric", 10, 25, belt_gap_um=10), ps,
                   Options(p_grid=np.array([0, 1, 2])))
    assert state.snapshot() == before


def test_open_belt_and_zero_pressure_do_not_report_compression(sample):
    _, ps, state = sample
    before = state.snapshot()
    for st in (BeltStage("isochoric", 10, 25, belt_gap_um=state.HU() + 20),
               BeltStage("isobaric", 10, 25, belt_pressure_MPa=0)):
        o = solve_belt(state, st, ps, Options())
        assert not o["contact"]
        assert o["peak_pressure_MPa"] == o["total_force_N"] == 0
        assert o["H_min_um"] == pytest.approx(before["HU"])
        assert state.snapshot() == before


def test_unconverged_rate_iteration_does_not_advance_state(sample):
    _, ps, state = sample
    before = state.snapshot()
    with pytest.raises(RuntimeError, match="did not converge"):
        solve_roll(state, roll(), ps, Options(rate_passes=1))
    assert state.snapshot() == before
    o = solve_roll(state, roll(), ps, Options())
    g = ps.glob()
    expected = rate_factor(o["dwell_s"], 25, g["alpha"], g["Q"], g["t_ref"], g["T_ref"])
    assert o["rate_converged"]
    assert o["rate_factor"] == pytest.approx(expected, rel=1e-4)


def test_three_pass_history_and_mass_including_foil(sample):
    spec, ps, _ = sample
    state = StackState(spec, ps)
    prior_pc = state.pc.copy()
    for force in (300, 1200, 300):
        o = solve_roll(state, roll(line_load_set_N_mm=force), ps, Options())
        assert o["line_load_N_mm"] == pytest.approx(force, rel=1e-6)
        assert np.all(state.pc >= prior_pc)
        assert state.areal_mass_balance_error() < 1e-12
        assert state.D() * state.hU() * state.lam_md * state.lam_td == pytest.approx(state.b)
        prior_pc = state.pc.copy()
    assert state.pc[~state.porous] == pytest.approx(0)


def test_isochoric_belt_solves_actual_constitutive_curve(sample):
    spec, ps, _ = sample
    a = simulate(spec, [BeltStage("isobaric", 60, 80, belt_pressure_MPa=500)], ps)[0]
    b = simulate(spec, [BeltStage("isochoric", 60, 80, belt_gap_um=a["H_min_um"])], ps)[0]
    assert b["peak_pressure_MPa"] == pytest.approx(500, rel=1e-10)
    assert b["HU"] == pytest.approx(a["HU"], rel=1e-10)


def test_foil_only_stack_has_finite_history_output():
    spec = StackSpec("foil", [LayerSpec("f", "foil", "metal", thickness_um=10)])
    o = simulate(spec, [BeltStage("isobaric", 10, 25, belt_pressure_MPa=100)], ParamSet())[0]
    assert o["max_pc_MPa"] == 0
    assert o["HU"] == pytest.approx(10)


def test_rate_thermal_shift_uses_log_space():
    # The intermediate shift exp(>700) overflows, but the final r is modest.
    assert math.isfinite(rate_factor(1, 1000, 1e-4, 1e4))
    assert rate_factor(1, 1000, 0, 1e4) == 1
    for args in ((0, 25, 0.04, 30), (1, -273.15, 0.04, 30)):
        with pytest.raises(ValueError):
            rate_factor(*args)


@pytest.mark.parametrize("kwargs", [dict(speed_m_min=0), dict(width_mm=-1),
                                      dict(line_load_set_N_mm=-1), dict(temp_C=-273.15)])
def test_invalid_stage_conditions_are_rejected(kwargs):
    with pytest.raises(ValueError):
        roll(**kwargs)


def test_unknown_incoming_density_override_is_rejected(sample):
    spec, ps, _ = sample
    with pytest.raises(ValueError, match="overrides"):
        StackState(spec, ps, {"cathode_typo": 0.8})
