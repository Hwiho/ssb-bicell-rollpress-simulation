"""Rechecks for failures that must not be reported as successful validation."""
from types import SimpleNamespace
import numpy as np
import pandas as pd
import pytest
from rollpress_sim.calibrate import CalibrationResult, Problem, calibrate
from rollpress_sim.data import Dataset
from rollpress_sim.hybrid import HybridModel
from rollpress_sim.params import ParamSet, ParamSpec
from rollpress_sim.validate import _metrics, cross_validate


def case(free=False):
    params = ParamSet({"p": ParamSpec("p", 0., free=free, prior="normal", mean=0., sd=1., lo=-10., hi=10.)})
    cfg = SimpleNamespace(params=params, noise_sigma=lambda c, y: 1.,
                          section=lambda n: {"calibration": {"n_samples": 3},
                                             "validation": {"n_splits": 2},
                                             "discrepancy": {"outputs": ["thickness_out_um"]}}.get(n, {}))
    fr = pd.DataFrame({"record_id": ["a", "b"], "stage_index": [1, 1], "stage_type": ["roll", "roll"],
                       "lot_id": ["L1", "L2"], "stack_id": ["s", "s"], "thickness_out_um": [1., 1.]})
    records = [SimpleNamespace(record_id=r.record_id, stack_id="s", stages=[None], D_in_override={},
                               rows=fr.loc[[i]], lot_id=r.lot_id) for i, r in fr.iterrows()]
    ds = Dataset({"s": SimpleNamespace(layers=[])}, records, fr, ["thickness_out_um"])
    return cfg, ds


@pytest.mark.parametrize("output", [[{"thickness_out_um": np.nan}], [{"thickness_out_um": np.inf}], [{}], []])
def test_invalid_observed_simulation_counts_as_map_failure(monkeypatch, output):
    cfg, ds = case()
    monkeypatch.setattr("rollpress_sim.calibrate.simulate_record", lambda *args: output)
    result = calibrate(cfg, ds, verbose=False)
    assert not result.diagnostics["success"]
    assert result.diagnostics["failed_records_at_map"] == 2


@pytest.mark.parametrize("diagnostics", [{"success": False}, {"success": True, "failed_records_at_map": 1}, {}])
def test_cv_stops_before_scoring_unsuccessful_or_unknown_calibration(monkeypatch, diagnostics):
    cfg, ds = case()
    result = CalibrationResult([], np.zeros(0), np.zeros((0, 0)), np.zeros((1, 0)), {"p": 0.},
                               diagnostics=diagnostics)
    monkeypatch.setattr("rollpress_sim.validate.calibrate", lambda *a, **kw: result)
    def forbidden(*a, **kw):
        raise AssertionError("an unsuccessful fold must not reach prediction")
    monkeypatch.setattr("rollpress_sim.validate.simulate_frame", forbidden)
    with pytest.raises(ValueError, match="fold 1.*calibration"):
        cross_validate(cfg, ds)


@pytest.mark.parametrize("bad", [np.nan, np.inf])
def test_partial_posterior_failures_do_not_produce_biased_finite_estimate(monkeypatch, bad):
    cfg, ds = case(free=True)
    result = CalibrationResult(["p"], np.array([0.]), np.eye(1), np.array([[0.], [0.2], [1.]]),
                               {"p": 0.}, diagnostics={"success": True})
    def simulate(ds_, rec, p):
        return [{"thickness_out_um": bad if p.get("p") > 0.5 else 1.}]
    monkeypatch.setattr("rollpress_sim.hybrid.simulate_record", simulate)
    monkeypatch.setattr(HybridModel, "_keys", lambda *a: ["thickness_out_um"])
    pred = HybridModel(cfg, result, None, ds.stacks).predict(ds, n_samples=3)
    assert pred["thickness_out_um__n_valid"].eq(2).all()
    assert pred["thickness_out_um__mean"].isna().all()
    assert pred["thickness_out_um__sd"].isna().all()
    assert pred["thickness_out_um__ood"].all()


def test_failed_map_output_not_replaced_by_finite_posterior_draws(monkeypatch):
    cfg, ds = case(free=True)
    result = CalibrationResult(["p"], np.array([0.]), np.eye(1), np.array([[0.2], [1.]]),
                               {"p": 0.}, diagnostics={"success": True})
    monkeypatch.setattr("rollpress_sim.hybrid.simulate_record",
                        lambda ds_, rec, p: [{"thickness_out_um": np.nan if p.get("p") == 0 else 1.}])
    monkeypatch.setattr(HybridModel, "_keys", lambda *a: ["thickness_out_um"])
    pred = HybridModel(cfg, result, None, ds.stacks).predict(ds, n_samples=2)
    assert pred["thickness_out_um__n_valid"].eq(2).all()
    assert pred["thickness_out_um__mean"].isna().all()
    assert pred["thickness_out_um__ood"].all()


def test_metrics_count_failed_predictions_and_intervals():
    out = _metrics([1., 100., np.nan], [1., np.nan, 5.], [0.1, np.nan, 0.2])
    assert out["n"] == 1
    assert out["n_observed"] == 2
    assert out["n_failed_predictions"] == 1
    assert not out["complete"]
    assert out["n_intervals"] == 1
    assert out["n_missing_intervals"] == 1


def test_metrics_all_failures_are_visible():
    out = _metrics([1., 100.], [np.nan, np.inf])
    assert out == {"n": 0, "n_observed": 2, "n_failed_predictions": 2, "complete": False}
