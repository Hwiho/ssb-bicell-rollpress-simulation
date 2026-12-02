"""CLI failure/provenance regression checks; no physical model accuracy claims."""
from __future__ import annotations

import copy
import json
from types import SimpleNamespace

import numpy as np
import pytest

from rollpress_sim import cli
from rollpress_sim.artifacts import input_signature, verify_model, write_manifest
from rollpress_sim.calibrate import CalibrationResult
from rollpress_sim.config import load_config
from rollpress_sim.data import read_records_csv


@pytest.fixture
def config_case(tmp_path):
    (tmp_path / "records.csv").write_text("record_id,stage_index\n001,1\n", encoding="utf-8")
    (tmp_path / "stacks.json").write_text('{"stacks": []}', encoding="utf-8")
    raw = {
        "data": {"records": "records.csv", "stacks": "stacks.json"},
        "params": {}, "calibration": {"n_samples": 2},
        "discrepancy": {"features": ["speed_m_min"]},
        "validation": {"group_by": "lot_id"},
        "output": {"dir": "out"},
    }
    path = tmp_path / "config.json"
    path.write_text(json.dumps(raw), encoding="utf-8")
    return load_config(path)


def ready(cfg):
    for name in ("calibration.json", "discrepancy.pkl"):
        (cfg.out_dir / name).write_text("initial artifact", encoding="utf-8")
    write_manifest(cfg, "ready", artifacts=("calibration.json", "discrepancy.pkl"))


def result(diagnostics):
    return CalibrationResult([], np.empty(0), np.empty((0, 0)), np.empty((1, 0)),
                             {}, diagnostics, {"parameters": []})


def test_manifest_is_required_and_failed_status_is_not_loadable(config_case):
    with pytest.raises(ValueError):
        verify_model(config_case)
    ready(config_case)
    verify_model(config_case)
    write_manifest(config_case, "failed", error="solver did not converge")
    with pytest.raises(ValueError):
        verify_model(config_case)


@pytest.mark.parametrize("filename", ["records.csv", "stacks.json"])
def test_input_content_change_invalidates_saved_model(config_case, filename):
    ready(config_case)
    p = config_case.path.parent / filename
    p.write_text(p.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    with pytest.raises(ValueError):
        verify_model(config_case)


def test_training_settings_are_signed_but_output_and_search_settings_are_not(config_case):
    initial = input_signature(config_case)
    config_case.raw["output"] = {"dir": "another-output"}
    config_case.raw["optimize"] = {"maxiter": 999}
    config_case.raw["belt_map"] = {"times_s": [1, 2, 3]}
    assert input_signature(config_case) == initial
    config_case.raw["calibration"]["n_samples"] = 3
    assert input_signature(config_case) != initial


def test_validation_grouping_and_discrepancy_settings_are_signed(config_case):
    initial = input_signature(config_case)
    original = copy.deepcopy(config_case.raw)
    config_case.raw["validation"]["group_by"] = "machine_id"
    assert input_signature(config_case) != initial
    config_case.raw = copy.deepcopy(original)
    config_case.raw["discrepancy"]["features"] = ["temp_C"]
    assert input_signature(config_case) != initial


@pytest.mark.parametrize("filename", ["calibration.json", "discrepancy.pkl"])
def test_modified_model_artifacts_are_rejected(config_case, filename):
    ready(config_case)
    (config_case.out_dir / filename).write_text("different artifact", encoding="utf-8")
    with pytest.raises(ValueError):
        verify_model(config_case)


def test_unregistered_fem_file_is_not_loaded(config_case, monkeypatch):
    ready(config_case)
    (config_case.out_dir / "fem_surrogate.pkl").write_text("stale FEM", encoding="utf-8")
    monkeypatch.setattr(cli.CalibrationResult, "load", lambda p: result({"success": True, "failed_records_at_map": 0}))
    monkeypatch.setattr(cli.Discrepancy, "load", lambda p: None)
    def forbidden(*args, **kwargs):
        pytest.fail("unregistered FEM artifact must not be loaded")
    monkeypatch.setattr("rollpress_sim.fem_bridge.FemSurrogate.load", forbidden)
    monkeypatch.setattr(cli, "HybridModel", lambda cfg, cal, disc, stacks, fem: SimpleNamespace(fem=fem))
    model = cli._model(config_case, SimpleNamespace(stacks={}))
    assert model.fem is None


@pytest.mark.parametrize("diagnostics", [
    {"success": False, "failed_records_at_map": 0},
    {"success": True, "failed_records_at_map": 1},
])
def test_failed_calibration_stops_all_before_validation_and_records_failure(config_case, monkeypatch, diagnostics):
    calls = []
    monkeypatch.setattr(cli, "load_config", lambda p: config_case)
    monkeypatch.setattr(cli, "_dataset", lambda cfg: SimpleNamespace())
    monkeypatch.setattr(cli, "calibrate", lambda *args, **kwargs: result(diagnostics))
    monkeypatch.setattr(cli, "cmd_audit", lambda a: calls.append("audit"))
    def forbidden(*args, **kwargs):
        pytest.fail("failed calibration must stop later pipeline stages")
    for name in ("simulate_frame", "make_discrepancy", "cmd_validate", "cmd_optimize", "cmd_report"):
        monkeypatch.setattr(cli, name, forbidden)
    args = SimpleNamespace(config=str(config_case.path), n_jobs=1, posterior=None,
                           max_nfev=1, quiet=True)
    with pytest.raises(ValueError):
        cli.cmd_all(args)
    assert calls == ["audit"]
    assert (config_case.out_dir / "calibration_failed.json").exists()
    manifest = json.loads((config_case.out_dir / "model_manifest.json").read_text(encoding="utf-8"))
    assert manifest["status"] == "failed"
    with pytest.raises(ValueError):
        verify_model(config_case)


def test_dump_uses_json_null_for_nonfinite_values(tmp_path):
    p = tmp_path / "strict.json"
    cli._dump(p, {"native": float("nan"), "numpy": np.float32(np.inf),
                  "array": np.array([np.nan, np.inf, -np.inf, 2.0]),
                  "nested": [{"x": np.float64(-np.inf)}]})
    def reject_constant(value):
        raise AssertionError(f"nonstandard JSON constant: {value}")
    value = json.loads(p.read_text(encoding="utf-8"), parse_constant=reject_constant)
    assert value == {"native": None, "numpy": None, "array": [None, None, None, 2.0],
                     "nested": [{"x": None}]}


def test_csv_reader_preserves_identifier_strings(tmp_path):
    p = tmp_path / "identifiers.csv"
    p.write_text("record_id,stage_index,lot_id,stack_id,machine_id\n001,1,0007,002,003\n1,1,07,2,3\n", encoding="utf-8")
    frame = read_records_csv(p)
    assert frame["record_id"].tolist() == ["001", "1"]
    assert frame["lot_id"].tolist() == ["0007", "07"]
    assert frame["stack_id"].tolist() == ["002", "2"]
    assert frame["machine_id"].tolist() == ["003", "3"]
    assert frame["stage_index"].tolist() == [1, 1]


def test_csv_reader_rejects_duplicate_column_headers(tmp_path):
    p = tmp_path / "duplicate.csv"
    p.write_text("record_id,stage_index,record_id\n001,1,002\n", encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate"):
        read_records_csv(p)



def test_fem_design_rejects_changed_material_or_design(config_case):
    from rollpress_sim.artifacts import write_fem_design, verify_fem_design
    ready(config_case)
    folder = config_case.out_dir / "fem"
    folder.mkdir()
    for name in ("fem_doe.csv", "fem_materials.json"):
        (folder / name).write_text("design content", encoding="utf-8")
    write_fem_design(config_case)
    verify_fem_design(config_case)
    config_case.raw["optimize"] = {"width_mm": 25}
    with pytest.raises(ValueError, match="current model/settings"):
        verify_fem_design(config_case)
    config_case.raw.pop("optimize")
    (folder / "fem_materials.json").write_text("changed", encoding="utf-8")
    with pytest.raises(ValueError, match="artifact"):
        verify_fem_design(config_case)


def test_fem_reimport_registers_replacement_after_verifying_old_model(config_case):
    from rollpress_sim.artifacts import register_fem
    ready(config_case)
    fem = config_case.out_dir / "fem_surrogate.pkl"
    fem.write_text("first", encoding="utf-8")
    register_fem(config_case)
    manifest = verify_model(config_case)
    fem.write_text("replacement", encoding="utf-8")
    register_fem(config_case, manifest)
    verify_model(config_case)
    # A new calibration deliberately drops the old FEM registration.
    ready(config_case)
    assert "fem_surrogate.pkl" not in verify_model(config_case)["artifacts"]


def test_report_rejects_changed_inputs(config_case):
    ready(config_case)
    config_case.raw["calibration"]["n_samples"] = 10
    from unittest.mock import patch
    with patch.object(cli, "load_config", return_value=config_case):
        with pytest.raises(ValueError, match="changed"):
            cli.cmd_report(SimpleNamespace(config=str(config_case.path)))


def test_derived_result_rejects_changed_search_settings(config_case):
    from rollpress_sim.artifacts import RESULT_FILES, write_result, verify_results
    ready(config_case)
    for name in RESULT_FILES["optimize"]:
        (config_case.out_dir / name).write_text("completed result", encoding="utf-8")
    write_result(config_case, "optimize")
    verify_results(config_case)
    config_case.raw["optimize"] = {"constraints": [{"output": "D_se_t", "ge": 0.99}]}
    verify_model(config_case)  # Recalibration is unnecessary for a new search.
    with pytest.raises(ValueError, match="optimize settings/model changed"):
        verify_results(config_case)


@pytest.mark.parametrize("command,section", [("cmd_optimize", "optimize"), ("cmd_belt_map", "belt_map")])
def test_failed_rerun_removes_old_candidate_files(config_case, monkeypatch, command, section):
    from rollpress_sim.artifacts import RESULT_FILES
    for name in (*RESULT_FILES[section], "report.md"):
        (config_case.out_dir / name).write_text("old successful result", encoding="utf-8")
    monkeypatch.setattr(cli, "load_config", lambda p: config_case)
    def failed_model(*args):
        raise ValueError("failed model")
    monkeypatch.setattr(cli, "_model", failed_model)
    with pytest.raises(ValueError, match="failed model"):
        getattr(cli, command)(SimpleNamespace(config=str(config_case.path)))
    assert not any((config_case.out_dir / name).exists() for name in (*RESULT_FILES[section], "report.md"))
