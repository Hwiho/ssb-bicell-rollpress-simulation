"""Incoming record data must preserve transferred compaction history."""
from dataclasses import asdict
import json
import math

import pandas as pd
import pytest

from rollpress_sim.data import dataset_from_frame, infer_D_in, load_dataset
from rollpress_sim.params import ParamSet, ParamSpec
from rollpress_sim.stack import LayerSpec, StackSpec, StackState


def transferred(density=0.8, log_porosity=None):
    return LayerSpec("fixed", "porous", "m", areal_mass_g_m2=80,
                     skeletal_density_g_cm3=2, D_in=density, pc_in_MPa=500,
                     log_porosity_in=math.log1p(-density) if log_porosity is None else log_porosity)


def ordinary():
    return LayerSpec("ordinary", "porous", "m", areal_mass_g_m2=50,
                     skeletal_density_g_cm3=2, D_in=0.5)


def foil():
    return LayerSpec("foil", "foil", "metal", thickness_um=10)


def frame(**extra):
    return pd.DataFrame([{"record_id": "R1", "stage_index": 1, "stack_id": "s",
                          "stage_type": "belt", "width_mm": 100, "belt_mode": "isobaric",
                          "belt_time_s": 10, "temp_C": 25, "belt_pressure_MPa": 0, **extra}])


def params():
    ps = ParamSet()
    for key, value in {"K": 0.001, "pc_in": 100, "M_dense": 30000, "n_el": 3}.items():
        ps.add(ParamSpec("mat.m." + key, value))
    return ps


def test_thickness_inference_only_changes_untransferred_missing_layers():
    spec = StackSpec("s", [transferred(), ordinary(), foil()])
    inferred = infer_D_in(spec, 50 + 62.5 + 10, {})
    assert inferred == pytest.approx({"fixed": 0.8, "ordinary": 0.4})
    state = StackState(spec, params(), inferred)
    assert state.pc[0] == 500
    assert state.HU() == pytest.approx(122.5)


@pytest.mark.parametrize("base", [{}, {"fixed": 0.8}])
def test_fully_transferred_thickness_is_checked_without_rescaling(base):
    spec = StackSpec("s", [transferred(), foil()])
    assert infer_D_in(spec, 60, base) == {"fixed": 0.8}
    with pytest.raises(ValueError, match="reconcile thickness"):
        infer_D_in(spec, 61, base)


@pytest.mark.parametrize("infer", [False, True])
def test_explicit_density_cannot_overwrite_transferred_history(infer):
    spec = StackSpec("s", [transferred(), ordinary()])
    with pytest.raises(ValueError, match="transferred compaction history"):
        dataset_from_frame(frame(D_in_fixed=0.81), {"s": spec}, infer)
    with pytest.raises(ValueError, match="transferred compaction history"):
        infer_D_in(spec, 100, {"fixed": 0.81})


@pytest.mark.parametrize("infer", [False, True])
@pytest.mark.parametrize("explicit", [False, True])
def test_csv_import_accepts_rounded_one_with_saved_log_porosity(tmp_path, infer, explicit):
    spec = StackSpec("s", [transferred(1.0, -100.0), foil()])
    record = frame(thickness_in_um=50, **({"D_in_fixed": 1.0} if explicit else {}))
    csv_path, stack_path = tmp_path / "records.csv", tmp_path / "stacks.json"
    record.to_csv(csv_path, index=False)
    stack_path.write_text(json.dumps({"stacks": [asdict(spec)]}), encoding="utf-8")
    loaded = load_dataset(csv_path, stack_path, infer)
    case = loaded.records[0]
    assert case.D_in_override == {"fixed": 1.0}
    state = StackState(loaded.stacks["s"], params(), case.D_in_override)
    assert state.log_porosity_in[0] == -100
    assert state.pc[0] == 500
    assert state.HU() == pytest.approx(50)


def test_explicit_all_known_transferred_record_still_checks_requested_thickness():
    spec = StackSpec("s", [transferred(), foil()])
    with pytest.raises(ValueError, match="reconcile thickness"):
        dataset_from_frame(frame(thickness_in_um=61, D_in_fixed=0.8), {"s": spec}, True)


def test_disabled_inference_retains_thickness_observation_for_audit():
    spec = StackSpec("s", [transferred(), foil()])
    record = dataset_from_frame(frame(thickness_in_um=61), {"s": spec}, False).records[0]
    assert record.thickness_in_um == 61
    assert record.D_in_override == {"fixed": 0.8}
    assert StackState(spec, params(), record.D_in_override).HU() == pytest.approx(60)


def test_ordinary_density_inference_retains_previous_behavior():
    spec = StackSpec("s", [ordinary(), foil()])
    assert infer_D_in(spec, 72.5, {}) == pytest.approx({"ordinary": 0.4})
    assert infer_D_in(spec, 60, {"ordinary": 0.5}) == {"ordinary": 0.5}
    record = dataset_from_frame(frame(thickness_in_um=72.5), {"s": spec}, False).records[0]
    assert record.D_in_override == {}
    with pytest.raises(ValueError, match="relative-density range"):
        dataset_from_frame(frame(D_in_ordinary=1.0), {"s": spec}, True)


def test_measured_ordinary_and_transferred_layers_are_both_fixed():
    spec = StackSpec("s", [transferred(), ordinary(), foil()])
    assert infer_D_in(spec, 110, {"ordinary": 0.5}) == {"fixed": 0.8, "ordinary": 0.5}
    with pytest.raises(ValueError, match="reconcile thickness"):
        infer_D_in(spec, 111, {"ordinary": 0.5})
