import math
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from rollpress_sim.fem_bridge import FEM_FEATURES, FemSurrogate
from rollpress_sim.optimize import belt_map, constraint_report


class Config:
    def __init__(self, **sections):
        self.sections = sections

    def section(self, name):
        return self.sections[name]


class FakeGP:
    def predict(self, X, return_std=False):
        m = np.zeros(len(X))
        return (m, np.ones(len(X)) * 0.1) if return_std else m


class HistoryModel:
    def __init__(self):
        self.histories = []

    def predict_stages(self, stack_id, width_mm, stages, **kwargs):
        self.histories.append(stages)
        pressure = np.cumsum([s["line_load_set_N_mm"] for s in stages])
        return pd.DataFrame({"stage_index": range(1, len(stages)+1), "stage_type": "roll", "sim_ok": True,
                             "peak_pressure_MPa__L0": pressure, "dwell_s__L0": 1., "HU_in__L0": 300.,
                             "thickness_out_um__L0": 300. - pressure})


def fem_data():
    stages = [{"stage_type": "roll", "line_load_set_N_mm": "var:L"}] * 3
    cfg = Config(optimize={"stack_id": "A", "width_mm": 100., "stages": stages})
    doe = pd.DataFrame([{"run_id": f"F{i}", "stage_index": j, "stage_type": "roll", "line_load_set_N_mm": i+j}
                        for i in range(6) for j in range(1,4)])
    results = pd.DataFrame([{"run_id": f"F{i}", "stage_index": 3, "fem_thickness_out_um": 300.-(3*i+6)} for i in range(6)])
    return cfg, doe, results


def test_fem_final_stage_results_preserve_full_history(monkeypatch):
    monkeypatch.setattr("rollpress_sim.fem_bridge._fit_gp", lambda X, y: FakeGP())
    cfg, doe, results = fem_data()
    model = HistoryModel()
    surrogate = FemSurrogate().fit(cfg, model, doe.sample(frac=1, random_state=7), results.iloc[::-1])
    assert all(len(s) == 3 for s in model.histories)
    assert surrogate.models["fem_thickness_out_um"]["rho"] == pytest.approx(1.)


@pytest.mark.parametrize("kind", ["duplicate", "unknown", "placeholder", "infinite"])
def test_fem_rejects_invalid_results(kind):
    cfg, doe, results = fem_data()
    if kind == "duplicate":
        results = pd.concat([results, results.iloc[[0]]])
    elif kind == "unknown":
        results.loc[0, "run_id"] = "not_in_design"
    elif kind == "placeholder":
        results = results.rename(columns={"fem_thickness_out_um": "fem_<output_name>"})
    else:
        results.loc[0, "fem_thickness_out_um"] = np.inf
    with pytest.raises(ValueError):
        FemSurrogate().fit(cfg, HistoryModel(), doe, results)


def test_fem_marks_outside_constant_training_features(monkeypatch):
    monkeypatch.setattr("rollpress_sim.fem_bridge._fit_gp", lambda X, y: FakeGP())
    cfg, doe, results = fem_data()
    s = FemSurrogate().fit(cfg, HistoryModel(), doe, results)
    base = pd.DataFrame({"stage_index": [3, 1], "stage_type": "roll", "sim_peak_pressure_MPa": 12.,
                         "sim_dwell_s": 1., "sim_HU_in": 300., "sim_thickness_out_um": 288.})
    out = s.augment(pd.DataFrame(index=base.index), base)
    assert out["fem_thickness_out_um__ood"].tolist() == [False, True]


def prediction(means, sd=0.):
    return pd.DataFrame({"stage_type": "roll", "stage_index": range(1,len(means)+1), "x__mean": means,
                         "x__sd": sd, "x__ood": False, "sim_ok": True})


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
def test_nonfinite_predictions_cannot_pass_constraints(value):
    report = constraint_report(prediction([value]), [{"output": "x", "ge": 0.5}], [{}])
    assert not report[0]["ok"]
    assert math.isinf(report[0]["violation"])


def test_constraint_reports_the_worst_lower_bound():
    r = constraint_report(prediction([0.8,0.6]), [{"output":"x", "ge":0.7,"stage":"all"}], [{},{}])[0]
    assert r["value"] == 0.6
    assert not r["ok"]


@pytest.mark.parametrize("constraint", [
    {"output":"x","ge":0.,"confidence":1.}, {"output":"x","ge":0.,"confidence":0.},
    {"output":"x","ge":0.,"le":1.}, {"output":"x","ge":0.,"stage":"belt"},
    {"output":"x","ge":0.,"stage":0}, {"rule":"preroll_below_belt"},
])
def test_bad_constraints_fail_explicitly(constraint):
    with pytest.raises(ValueError):
        constraint_report(prediction([1.]), [constraint], [{}])


class BeltModel:
    def predict_stages(self, stack_id, width_mm, stages, **kwargs):
        pressure = stages[-1].get("belt_pressure_MPa", 0.)
        return pd.DataFrame({"D_se__mean": [0.5+0.1*pressure], "D_se__sd": [0.], "D_se__ood":[False],
                             "max_pc_MPa__mean":[0.1],"rate_factor__mean":[1.],"sim_ok":[True]})


def test_belt_map_does_not_round_sub_one_mpa_requirement_to_zero():
    cfg = Config(belt_map={"stack_id":"A","width_mm":100.,"targets":{"D_se":0.55},"preroll":[{}],
                           "times_s":[1.],"temps_C":[25.],"p_max":2.})
    result = belt_map(cfg, BeltModel(), verbose=False)
    assert result.iloc[0]["p_required_MPa"] == pytest.approx(0.5, abs=.01)


def test_unreachable_belt_target_is_not_classified_as_scenario_b():
    cfg = Config(belt_map={"stack_id":"A","width_mm":100.,"targets":{"D_se":0.95},"preroll":[{}],
                           "times_s":[1.],"temps_C":[25.],"p_max":2.})
    row = belt_map(cfg, BeltModel(), verbose=False).iloc[0]
    assert math.isnan(row["p_required_MPa"])
    assert row["scenario"].startswith("unresolved")
