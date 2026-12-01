"""Regression tests for rejected malformed inputs and preserved record/parameter state."""
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rollpress_sim.config import Config, load_config, params_from_dict
from rollpress_sim.data import dataset_from_frame, infer_D_in, load_dataset, load_stacks
from rollpress_sim.params import ParamSet, ParamSpec
from rollpress_sim.stack import StackSpec


STACK_DATA = {
    "stack_id": "S", "layers": [
        {"name": "a", "kind": "porous", "material": "a", "areal_mass_g_m2": 100., "skeletal_density_g_cm3": 2., "D_in": .5},
        {"name": "foil", "kind": "foil", "material": "Cu", "thickness_um": 10.},
        {"name": "b", "kind": "porous", "material": "b", "areal_mass_g_m2": 60., "skeletal_density_g_cm3": 2., "D_in": .6},
    ],
}


def stacks():
    return {"S": StackSpec.from_dict(STACK_DATA)}


def frame(**changes):
    row = dict(record_id="R1", stage_index=1, stage_type="roll", stack_id="S", width_mm=100.,
               machine_id="M1", roll_diameter_mm=200., control_mode="force", line_load_set_N_mm=200.,
               speed_m_min=1., temp_C=25., lot_id="L1")
    row.update(changes)
    return pd.DataFrame([row])


@pytest.mark.parametrize("changes", [
    {"record_id": np.nan}, {"record_id": "  "}, {"stack_id": None}, {"stage_type": ""},
    {"stage_index": -1}, {"stage_index": 0}, {"stage_index": 1.5}, {"stage_index": np.nan},
    {"stage_index": np.inf}, {"stage_index": True}, {"stage_type": "unknown"},
    {"width_mm": np.nan}, {"width_mm": -1}, {"width_mm": 0},
    {"machine_id": " "}, {"roll_diameter_mm": 0}, {"speed_m_min": -1},
    {"speed_m_min": np.inf}, {"speed_m_min": "bad"}, {"temp_C": -273.15},
    {"temp_C": np.inf}, {"line_load_set_N_mm": None}, {"line_load_set_N_mm": -1},
    {"control_mode": "gpa"}, {"control_mode": "gap", "gap_set_um": None},
    {"D_in_a": 0}, {"D_in_a": 1}, {"D_in_a": -0.1}, {"D_in_a": np.inf},
    {"D_in_missing": .6}, {"D_in_foil": .6}, {"D_out_a": 1.1},
    {"D_out_foil": 1.}, {"D_out_missing": .7}, {"h_out_missing_um": 20.},
    {"thickness_in_um": -1}, {"thickness_out_um": 0}, {"elong_md_cum": -1},
    {"line_load_meas_N_mm": -2}, {"loaded_gap_um": np.inf},
])
def test_invalid_record_values_are_rejected(changes):
    with pytest.raises(ValueError):
        dataset_from_frame(frame(**changes), stacks())


@pytest.mark.parametrize("indices", [[1, 1], [1, 3], [2, 3]])
def test_stage_order_checked_before_history_indexing(indices):
    df = pd.concat([frame(stage_index=i) for i in indices], ignore_index=True)
    with pytest.raises(ValueError, match="stage_index must run"):
        dataset_from_frame(df, stacks())


def test_string_stage_indices_are_sorted_numerically():
    df = pd.concat([frame(stage_index=str(i)) for i in range(10, 0, -1)], ignore_index=True)
    ds = dataset_from_frame(df, stacks())
    assert ds.frame.stage_index.tolist() == list(range(1, 11))


def test_optional_observations_missing_and_blank_lot_are_allowed():
    ds = dataset_from_frame(frame(thickness_out_um=np.nan, D_out_a=None, lot_id=" "), stacks())
    assert ds.records[0].lot_id == "lot_unknown"
    assert ds.frame.thickness_out_um.isna().all()


def test_record_level_values_cannot_change_or_appear_only_later():
    for first, second in [(None, .7), (.6, .7)]:
        df = pd.concat([frame(D_in_a=first), frame(stage_index=2, D_in_a=second)], ignore_index=True)
        with pytest.raises(ValueError, match="record-level D_in_a"):
            dataset_from_frame(df, stacks())
    df = pd.concat([frame(), frame(stage_index=2, lot_id="L2")], ignore_index=True)
    with pytest.raises(ValueError, match="lot_id changes"):
        dataset_from_frame(df, stacks())


def test_history_survives_missing_settings_without_future_leakage():
    df = pd.concat([
        frame(control_mode="gap", gap_set_um=140., line_load_set_N_mm=999.),
        frame(stage_index=2, line_load_set_N_mm=200., gap_set_um=1.),
        frame(stage_index=3, stage_type="belt", belt_mode="isobaric", belt_time_s=10.,
              belt_pressure_MPa=50., line_load_set_N_mm=None),
        frame(stage_index=4, line_load_set_N_mm=100.),
    ], ignore_index=True)
    result = dataset_from_frame(df, stacks()).frame
    assert np.isnan(result.hist_max_load.iloc[0])
    assert result.hist_max_load.iloc[1:].tolist() == [200., 200., 200.]
    assert result.hist_min_gap.tolist() == [140., 140., 140., 140.]


def test_inlet_inference_preserves_known_layer_density():
    spec = stacks()["S"]
    # Known a contributes 50/.8 = 62.5 um; missing b must contribute 50 um.
    target = 10. + 50. / .8 + 30. / .6
    result = infer_D_in(spec, target, {"a": .8})
    assert result == pytest.approx({"a": .8, "b": .6})
    reconstructed = 10. + 50. / result["a"] + 30. / result["b"]
    assert reconstructed == pytest.approx(target)
    ds = dataset_from_frame(frame(D_in_a=.8, thickness_in_um=target), {"S": spec}, True)
    assert ds.records[0].D_in_override == pytest.approx(result)


@pytest.mark.parametrize("thickness,known", [(np.inf, {}), (0, {}), (10, {}), (80, {"a": .5}),
                                            (160, {"a": 1.}), (160, {"unknown": .5})])
def test_invalid_inlet_inference_rejected(thickness, known):
    with pytest.raises(ValueError):
        infer_D_in(stacks()["S"], thickness, known)


def test_duplicate_stack_id_is_not_silently_overwritten(tmp_path):
    path = tmp_path / "stacks.json"
    path.write_text(json.dumps({"stacks": [STACK_DATA, STACK_DATA]}), encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate stack_id"):
        load_stacks(path)


def test_csv_preserves_leading_zero_and_literal_na_ids(tmp_path):
    path = tmp_path / "stacks.json"
    path.write_text(json.dumps({"stacks": [STACK_DATA]}), encoding="utf-8")
    records = tmp_path / "records.csv"
    frame(record_id="001", lot_id="NA", thickness_out_um=None).to_csv(records, index=False)
    ds = load_dataset(records, path)
    assert ds.records[0].record_id == "001"
    assert ds.records[0].lot_id == "NA"


@pytest.mark.parametrize("kw", [
    {"value": np.nan}, {"value": np.inf}, {"value": True}, {"free": "false"},
    {"free": True, "lo": 1., "hi": 1.}, {"lo": np.nan}, {"lo": 2., "hi": 1.},
    {"prior": "normal", "sd": -1.}, {"prior": "normal", "sd": np.nan},
    {"prior": "normal", "sd": np.inf}, {"prior": "normal"}, {"transform": "typo"},
    {"transform": "log", "value": 0.}, {"transform": "log", "lo": -2.},
    {"prior": "lognormal", "sd": .2, "mean": 0.}, {"prior": "uniform"},
])
def test_invalid_parameter_specs_are_rejected(kw):
    args = dict(name="x", value=1.)
    args.update(kw)
    with pytest.raises(ValueError):
        ParamSpec(**args)


def parameter_set():
    return ParamSet({"x": ParamSpec("x", 1., free=True, lo=.1, hi=10.),
                     "y": ParamSpec("y", 2., free=True, lo=0., hi=5.)})


def test_empty_parameter_subset_remains_empty():
    ps = parameter_set()
    assert ps.z_vector([]).shape == (0,)
    assert ps.z_bounds([])[0].shape == (0,)
    assert ps.prior_residuals([]).shape == (0,)
    assert ps.set_z(np.array([]), []).values() == ps.values()


@pytest.mark.parametrize("vector", [[0.], [0., 0., 0.], [[0., 0.]], [np.nan, 1.], [100., 1.]])
def test_transformed_vector_shape_and_bounds_checked(vector):
    with pytest.raises(ValueError):
        parameter_set().set_z(vector)


def test_parameter_updates_do_not_bypass_bounds_or_mutate_source():
    ps = parameter_set()
    for value in [0., 11., np.nan, np.inf]:
        with pytest.raises(ValueError):
            ps.with_values({"x": value})
    assert ps.values() == {"x": 1., "y": 2.}
    lo, hi = ps.z_bounds()
    at_lo = ps.set_z(lo)
    at_hi = ps.set_z(hi)
    assert at_lo.get("x") == pytest.approx(.1)
    assert at_hi.get("x") == pytest.approx(10.)
    assert ps.get("x") == 1.


def test_unbounded_log_parameter_has_no_invented_cutoff():
    spec = ParamSpec("x", 1., free=True, transform="log")
    assert spec.z_bounds() == (-math.inf, math.inf)


def test_config_rejects_unknown_parameter_fields():
    with pytest.raises(ValueError, match="unknown fields"):
        params_from_dict({"x": {"value": 1., "fere": True}})


@pytest.mark.parametrize("noise", [{"abs": -1.}, {"abs": np.nan}, {"rel": np.inf},
                                   {"abs": 0., "rel": 0.}, {"abss": 1.}])
def test_config_rejects_invalid_noise(tmp_path, noise):
    path = tmp_path / "config.json"
    path.write_text(json.dumps({"noise": {"thickness_out_um": noise}}), encoding="utf-8")
    with pytest.raises(ValueError):
        load_config(path)


def test_relative_config_paths_and_noise_sigma_are_checked(tmp_path):
    path = tmp_path / "config.json"
    path.write_text(json.dumps({"data": {"records": "data/input.csv"}, "output": {"dir": "results"}}), encoding="utf-8")
    cfg = load_config(path)
    assert cfg.resolve("data/input.csv") == (tmp_path / "data" / "input.csv").resolve()
    assert cfg.out_dir == (tmp_path / "results").resolve()
    with pytest.raises(ValueError):
        cfg.resolve("")
    with pytest.raises(ValueError):
        cfg.noise_sigma("thickness_out_um", np.nan)
    assert cfg.noise_sigma("thickness_out_um", 10.) == 1.


def test_duplicate_csv_header_rejected_before_pandas_renaming(tmp_path):
    stack_path = tmp_path / "stacks.json"
    stack_path.write_text(json.dumps({"stacks": [STACK_DATA]}), encoding="utf-8")
    records = tmp_path / "records.csv"
    records.write_text("record_id,stage_index,stage_index\nR1,1,2\n", encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate column"):
        load_dataset(records, stack_path)
