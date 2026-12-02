"""Regression checks for statistical bookkeeping, not material-model validation."""
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from rollpress_sim.calibrate import (
    CalibrationResult, Problem, _bounded_gaussian_draws, calibrate,
)
from rollpress_sim.data import Dataset
from rollpress_sim.discrepancy import Discrepancy, _grouped_gain
from rollpress_sim.hybrid import HybridModel
from rollpress_sim.params import ParamSet, ParamSpec
from rollpress_sim.validate import cross_validate


def cfg(params=None, **sections):
    params = params if params is not None else ParamSet({
        "p": ParamSpec("p", 0.0, free=True, prior="normal", mean=0.0, sd=1.0, lo=-10, hi=10),
    })
    defaults = {"calibration": {"n_samples": 8, "mcmc_steps": 20},
                "validation": {"n_splits": 3, "n_samples": 2},
                "discrepancy": {"outputs": ["thickness_out_um"], "features": ["x"], "min_points": 3}}
    defaults.update(sections)
    return SimpleNamespace(params=params, section=lambda k: defaults.get(k, {}),
                           noise_sigma=lambda c, v: 1.0)


def dataset(values=(1.0, 2.0, 3.0), label="one"):
    frame = pd.DataFrame({
        "record_id": [f"r{i}" for i in range(len(values))],
        "stage_index": 1, "stage_type": "roll", "lot_id": [f"L{i}" for i in range(len(values))],
        "stack_id": "s", "thickness_out_um": values, "x": np.arange(len(values), dtype=float),
    }, index=np.arange(len(values)) * 7 + 5)
    records = [SimpleNamespace(record_id=row.record_id, stack_id="s", stages=[None],
                               D_in_override={}, rows=frame.loc[[idx]], lot_id=row.lot_id)
               for idx, row in frame.iterrows()]
    ds = Dataset({"s": SimpleNamespace(layers=[])}, records, frame, ["thickness_out_um"])
    ds.label = label
    return ds


class FakeGP:
    def fit(self, X, y):
        self.mean = float(np.mean(y))
        self._y_train_std = np.array([1.0])
        self.kernel_ = SimpleNamespace(
            k1=SimpleNamespace(k1=SimpleNamespace(constant_value=1.0)),
            k2=SimpleNamespace(noise_level=0.01))
        return self

    def predict(self, X, return_std=False):
        mean = np.full(len(X), self.mean)
        return (mean, np.full(len(X), 0.2)) if return_std else mean


@pytest.fixture
def fake_gp(monkeypatch):
    monkeypatch.setattr("rollpress_sim.discrepancy._fit_gp",
                        lambda X, y, seed=0: FakeGP().fit(X, y))


def test_problem_instances_do_not_share_serial_dataset(monkeypatch):
    ds1, ds2 = dataset((1.0,), "one"), dataset((9.0,), "two")
    monkeypatch.setattr("rollpress_sim.calibrate.simulate_record",
                        lambda ds, rec, params: [{"thickness_out_um": 2.0 if ds.label == "one" else 8.0}])
    p1, p2 = Problem(cfg(), ds1), Problem(cfg(), ds2)
    np.testing.assert_allclose(p1.data_residuals([0]), [1.0])
    np.testing.assert_allclose(p2.data_residuals([0]), [-1.0])


def test_observations_reject_infinite_values():
    with pytest.raises(ValueError, match="finite"):
        Problem(cfg(), dataset((np.inf,)))


def test_fixed_parameters_roundtrip_and_prediction(monkeypatch):
    c = cfg(ParamSet({"p": ParamSpec("p", 2.0)}))
    ds = dataset((2.0,))
    monkeypatch.setattr("rollpress_sim.calibrate.simulate_record",
                        lambda ds, rec, params: [{"thickness_out_um": params.get("p")}])
    result = calibrate(c, ds, verbose=False)
    restored = CalibrationResult.from_json(result.to_json(c.params))
    assert restored.identifiability["parameters"] == []
    assert restored.names == []
    assert restored.cov_z.shape == (0, 0)
    assert restored.samples_z.shape == (1, 0)
    assert restored.sample_params(c.params, 4)[0].get("p") == 2.0


def test_single_parameter_mcmc_covariance_is_matrix(monkeypatch):
    c, ds = cfg(), dataset((1.0, 1.5, 2.0))
    monkeypatch.setattr("rollpress_sim.calibrate.simulate_record",
                        lambda ds, rec, params: [{"thickness_out_um": params.get("p")}])
    result = calibrate(c, ds, posterior="mcmc", verbose=False, max_nfev=20)
    assert result.cov_z.shape == (1, 1)
    assert result.samples_z.shape == (8, 1)
    assert result.diagnostics["failed_records_at_map"] == 0
    assert result.to_json(c.params)["table"][0]["ci95"][0] <= result.to_json(c.params)["table"][0]["ci95"][1]


def test_bounded_laplace_does_not_clip_probability_mass():
    draws = _bounded_gaussian_draws(np.array([0.0]), np.array([[1.0]]),
                                   np.array([0.0]), np.array([0.1]), 100,
                                   np.random.default_rng(13))
    assert draws.shape == (100, 1)
    assert np.all((draws > 0.0) & (draws < 0.1))


def test_grouped_gain_fits_preprocessing_on_training_fold(monkeypatch):
    seen = []
    def fit(X, y, seed):
        seen.append((X.copy(), y.copy()))
        return FakeGP().fit(X, y)
    monkeypatch.setattr("rollpress_sim.discrepancy._fit_gp", fit)
    X = np.array([[0.0], [1.0], [2.0], [3.0], [100.0], [1000.0]])
    y = np.arange(1, 7, dtype=float)
    _grouped_gain(X, y, np.repeat(["a", "b", "c"], 2), ys=np.ones(6), fit_scale=True)
    assert len(seen) == 3
    for train_X, train_y in seen:
        np.testing.assert_allclose(train_X.mean(axis=0), 0.0, atol=1e-12)
        np.testing.assert_allclose(train_X.std(axis=0), 1.0, atol=1e-12)
        assert abs(train_y.mean()) < 1e-12


def test_gp_excludes_nonfinite_targets_and_detects_constant_feature_change(fake_gp):
    f = pd.DataFrame({"x": np.arange(6.0), "constant": 10.0,
                      "thickness_out_um": [1, 2, 3, 4, np.inf, 6],
                      "sim_thickness_out_um": [0, 1, 2, 3, 4, 5], "sim_ok": True},
                     index=[9, 4, 7, 20, 11, 3])
    d = Discrepancy(["x", "constant"], ["thickness_out_um"], min_points=3).fit(f, groups=None)
    assert d.models["thickness_out_um"].n == 5
    points = pd.DataFrame({"x": [2.0, 2.0, np.nan], "constant": [10.0, 30.0, 10.0]})
    _, _, ood = d.predict(points, "thickness_out_um")
    assert not ood[0]
    assert ood[1] and ood[2]
    assert all(len(a) == 0 for a in d.predict(points.iloc[:0], "thickness_out_um"))


def test_discrepancy_refit_clears_old_residuals(fake_gp):
    f = pd.DataFrame({"thickness_out_um": [1, 2, 3], "sim_thickness_out_um": [0, 1, 2],
                      "sim_ok": [True, True, True]})
    d = Discrepancy([], [], min_points=3).fit(f)
    assert "thickness_out_um" in d.residual_only
    d.fit(f.assign(sim_ok=False))
    assert not d.residual_only


def test_cv_uses_config_start_and_aligns_predictions_by_keys(monkeypatch):
    c, ds = cfg(), dataset()
    start_values = []
    result = CalibrationResult(["p"], np.array([0.0]), np.eye(1), np.array([[0.0], [0.1]]), {"p": 0.0}, diagnostics={"success": True})
    full = CalibrationResult(["p"], np.array([9.0]), np.eye(1), np.array([[9.0]]), {"p": 9.0})
    def fake_cal(cfg_, ds_, params=None, **kwargs):
        start_values.append(params.get("p"))
        return result
    monkeypatch.setattr("rollpress_sim.validate.calibrate", fake_cal)
    monkeypatch.setattr("rollpress_sim.validate.simulate_frame", lambda ds_, p: ds_.frame)
    class EmptyDisc:
        models = {}
        def fit(self, *args, **kwargs): return self
    monkeypatch.setattr("rollpress_sim.validate.make_discrepancy", lambda *args: EmptyDisc())
    class Predict:
        def __init__(self, *args): pass
        def predict(self, ds_, **kwargs):
            f = ds_.frame.iloc[::-1]
            return pd.DataFrame({"record_id": f.record_id.to_numpy(), "stage_index": f.stage_index.to_numpy(),
                                 "thickness_out_um__L0": f.thickness_out_um.to_numpy(),
                                 "thickness_out_um__mean": f.thickness_out_um.to_numpy(),
                                 "thickness_out_um__sd": 1.0, "thickness_out_um__ood": False})
    monkeypatch.setattr("rollpress_sim.validate.HybridModel", Predict)
    # Two held-out rows per fold make reversed predictions meaningful.
    ds = dataset((1., 2., 3., 4., 5., 6.))
    ds.frame["lot_id"] = np.repeat(["a", "b", "c"], 2)
    report = cross_validate(c, ds, calib_full=full)
    assert start_values == [0.0, 0.0, 0.0]
    assert report["metrics"]["thickness_out_um"]["L0_only"]["rmse"] == 0.0
    assert report["independent_validation"]


def test_empty_cv_output_list_returns_empty_metrics(monkeypatch):
    c = cfg(discrepancy={"outputs": [], "features": [], "min_points": 3})
    ds = dataset()
    result = CalibrationResult([], np.empty(0), np.empty((0, 0)), np.empty((1, 0)), {"p": 0.0}, diagnostics={"success": True})
    monkeypatch.setattr("rollpress_sim.validate.calibrate", lambda *a, **k: result)
    monkeypatch.setattr("rollpress_sim.validate.simulate_frame", lambda ds_, p: ds_.frame)
    class EmptyDisc:
        models = {}
        residual_only = {}
        def fit(self, *args, **kwargs): return self
    monkeypatch.setattr("rollpress_sim.validate.make_discrepancy", lambda *args: EmptyDisc())
    class Predict:
        def __init__(self, *args): pass
        def predict(self, ds_, **kwargs): return ds_.frame[["record_id", "stage_index"]]
    monkeypatch.setattr("rollpress_sim.validate.HybridModel", Predict)
    assert cross_validate(c, ds)["metrics"] == {}


def test_failed_parameter_draw_is_not_silently_certain(monkeypatch):
    c, ds = cfg(), dataset((1.0,))
    result = CalibrationResult(["p"], np.array([0.0]), np.eye(1), np.array([[0.0], [1.0]]), {"p": 0.0})
    def sim(ds_, rec, params):
        return None if params.get("p") > 0.5 else [{"thickness_out_um": 1.0}]
    monkeypatch.setattr("rollpress_sim.hybrid.simulate_record", sim)
    monkeypatch.setattr(HybridModel, "_keys", lambda self, ds_: ["thickness_out_um"])
    prediction = HybridModel(c, result, None, ds.stacks).predict(ds, n_samples=2)
    assert prediction.loc[0, "thickness_out_um__n_valid"] == 1
    assert prediction.loc[0, "thickness_out_um__ood"]
    assert np.isnan(prediction.loc[0, "thickness_out_um__sd"])
    with pytest.raises(ValueError, match="positive"):
        HybridModel(c, result, None, ds.stacks).predict(ds, n_samples=0)



def test_unsupported_prior_transform_cannot_silently_change_density():
    params = ParamSet({"p": ParamSpec("p", 1.0, free=True, prior="normal", mean=1.0,
                                     sd=0.1, lo=0.1, hi=2.0, transform="log")})
    with pytest.raises(ValueError, match="Jacobian"):
        Problem(cfg(params), dataset())


def test_invalid_posterior_covariance_is_rejected():
    with pytest.raises(ValueError, match="positive semidefinite"):
        CalibrationResult(["p"], np.zeros(1), np.array([[-1.0]]), np.zeros((2, 1)), {"p": 0.0})


def test_nonfinite_simulated_target_and_missing_sim_ok_are_filtered(fake_gp):
    f = pd.DataFrame({"x": np.arange(6.0), "thickness_out_um": np.arange(6.0),
                      "sim_thickness_out_um": [0.0, 1.0, np.inf, 3.0, 4.0, 5.0],
                      "sim_ok": [True, True, True, np.nan, True, True]})
    d = Discrepancy(["x"], ["thickness_out_um"], min_points=3).fit(f, groups=None)
    assert d.models["thickness_out_um"].n == 4
