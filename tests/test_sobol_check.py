"""Independent sampling/bookkeeping checks, not validation of physical accuracy."""
from __future__ import annotations

import copy
import json

import numpy as np
import pandas as pd
import pytest

from rollpress_sim import sobol_check as sobol
from rollpress_sim.process import BeltStage, RollStage


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_design_is_reproducible_seeded_power_of_two_and_balanced():
    unit, mapped = sobol.design(4, 20261202)
    again, mapped_again = sobol.design(4, 20261202)
    different, _ = sobol.design(4, 20261203)
    assert unit.shape == (16, 47)
    assert mapped.shape == unit.shape
    np.testing.assert_array_equal(unit, again)
    pd.testing.assert_frame_equal(mapped, mapped_again)
    assert not np.array_equal(unit, different)
    assert np.all((unit >= 0) & (unit < 1))
    for j in range(unit.shape[1]):
        np.testing.assert_array_equal(np.histogram(unit[:, j], bins=[0, .25, .5, .75, 1])[0], [4] * 4)


def test_linear_and_log_dimensions_roundtrip_to_original_unit_coordinates():
    unit, mapped = sobol.design(3, 94)
    limits = sobol.bounds()
    assert list(mapped) == list(limits)
    assert {b["scale"] for b in limits.values()} == {"linear", "log"}
    for j, (name, limit) in enumerate(limits.items()):
        value = mapped[name].to_numpy()
        lo, hi = limit["low"], limit["high"]
        assert np.all(np.isfinite(value))
        assert np.all((value >= lo) & (value < hi))
        recovered = (np.log(value / lo) / np.log(hi / lo)
                     if limit["scale"] == "log" else (value - lo) / (hi - lo))
        np.testing.assert_allclose(recovered, unit[:, j], rtol=0, atol=2e-14)


@pytest.mark.parametrize("power", [-1, 17, True, 1.5])
def test_invalid_design_power_is_rejected(power):
    with pytest.raises(ValueError, match="power"):
        sobol.design(power, 0)


@pytest.mark.parametrize("profile", sobol.PROFILES)
def test_case_definition_constructs_valid_objects_without_mutating_sources(profile):
    _, frame = sobol.design(0, 76)
    row = frame.iloc[0].to_dict()
    before_row, before_stack = copy.deepcopy(row), copy.deepcopy(sobol.STACK)
    definition = sobol.case_definition(row, profile)
    state, params, stages = sobol._objects(definition)
    assert row == before_row
    assert sobol.STACK == before_stack
    assert state.HU() > 0 and np.isfinite(state.HU())
    assert len(stages) == (4 if profile.startswith("rolls_belt") else 3)
    assert all(isinstance(stage, RollStage) for stage in stages[:3])
    assert all(stage.speed_m_min > 0 and stage.width_mm > 0 for stage in stages[:3])
    assert stages[0].control_mode == ("gap" if profile == "three_roll_gap" else "force")
    assert np.all(state.D() > 0) and np.all(state.D() <= 1)
    for layer in definition["stack"]["layers"]:
        if layer["kind"] == "porous":
            assert layer["D_in"] == row["D_" + layer["name"]]
    assert params.get("mach.M1.M_mill") == row["mill"]
    if len(stages) == 4:
        assert isinstance(stages[-1], BeltStage)
        assert stages[-1].belt_mode == ("isobaric" if profile.endswith("pressure") else "isochoric")


def test_deliberate_invariant_violation_is_classified_and_input_unchanged(monkeypatch):
    _, frame = sobol.design(0, 5)
    definition = sobol.case_definition(frame.iloc[0].to_dict(), "three_roll_force")
    before = copy.deepcopy(definition)
    # An unchanged valid state followed by a falsely unconverged solver output.
    monkeypatch.setattr(sobol, "solve_roll", lambda *args: {"rate_converged": False})
    result = sobol.evaluate(("deliberate", definition, False))
    assert result["status"] == "invariant_failure"
    assert result["failure_stage"] == 1
    assert "rate iteration not converged" in result["error"]
    assert result["outputs"] == []
    assert definition == before


def test_domain_rejection_remains_in_results_inputs_and_replay(tmp_path, monkeypatch):
    def domain_rejection(*args):
        raise ValueError("outside the supported pressure/elastic range")
    monkeypatch.setattr(sobol, "solve_roll", domain_rejection)
    summary = sobol.run(tmp_path, power=0, seeds=(315,), jobs=1)
    inputs = read_jsonl(tmp_path / "inputs.jsonl")
    results = read_jsonl(tmp_path / "results.jsonl")
    replay = read_jsonl(tmp_path / "replay_cases.jsonl")
    assert summary["n_cases"] == 4
    assert summary["counts"] == {"domain_rejected": 4}
    assert len(inputs) == len(results) == len(replay) == 4
    expected = {r["case_id"]: {k: v for k, v in r.items() if k not in ("case_id", "paired")} for r in inputs}
    for record in replay:
        assert record["input"] == expected[record["result"]["case_id"]]
        assert record["result"]["failure_stage"] == 1
        assert record["result"]["outputs"] == []


def test_small_real_run_accounts_for_every_case_and_records_true_quartile_error(tmp_path):
    seed = 20261202
    summary = sobol.run(tmp_path, power=1, seeds=(seed,), jobs=1)
    inputs = read_jsonl(tmp_path / "inputs.jsonl")
    results = read_jsonl(tmp_path / "results.jsonl")
    concise = pd.read_csv(tmp_path / "case_summary.csv")
    mapped = pd.read_csv(tmp_path / "design.csv")
    replay = read_jsonl(tmp_path / "replay_cases.jsonl")
    expected_ids = {f"{seed}_{profile}_{index:05d}" for profile in sobol.PROFILES for index in range(2)}
    assert summary["n_cases"] == sum(summary["counts"].values()) == len(inputs) == len(results) == len(concise) == 8
    assert {r["case_id"] for r in inputs} == {r["case_id"] for r in results} == set(concise.case_id) == expected_ids
    assert len(mapped) == 2
    assert mapped.point_index.tolist() == [0, 1]
    assert len(replay) == sum(r["status"] != "passed" for r in results)
    assert summary["n_completed_stages"] == sum(len(r["outputs"]) for r in results)
    assert all(sum(counts.values()) == 2 for counts in summary["groups"].values())
    unit, _ = sobol.design(1, seed)
    actual_error = max(abs(np.histogram(unit[:, j], bins=[0, .25, .5, .75, 1])[0] - .5).max()
                       for j in range(unit.shape[1]))
    assert actual_error == .5
    assert summary["designs"][0]["max_1d_quartile_count_error"] == actual_error
    saved = json.loads((tmp_path / "summary.json").read_text(encoding="utf-8"))
    assert saved["counts"] == summary["counts"]
