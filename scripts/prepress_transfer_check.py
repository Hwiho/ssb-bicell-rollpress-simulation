"""Synthetic continuity checks across unloaded prepress export and JSON reload.

Run from the repository: python scripts/prepress_transfer_check.py --out DIR
This checks numerical state transfer, not material or process accuracy.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path
import platform
import sys

import numpy as np
import scipy
from scipy.stats import qmc

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from rollpress_sim.params import ParamSet, ParamSpec
from rollpress_sim.prepress import prepress_component, validate_component
from rollpress_sim.process import Options, RollStage, solve_roll
from rollpress_sim.stack import StackSpec, StackState
from rollpress_sim.synthetic import STACK, TRUE_VALUES, true_params


def roundtrip(value):
    return json.loads(json.dumps(value, allow_nan=False))


def design(power, seed, ranges):
    u = qmc.Sobol(len(ranges), scramble=True, seed=seed).random_base2(power)
    rows = []
    for point in u:
        rows.append({name: float(math.exp(math.log(lo) + x * math.log(hi / lo)) if scale == "log"
                                 else lo + x * (hi - lo))
                     for x, (name, lo, hi, scale) in zip(point, ranges)})
    return u, rows


def compare(reference, resumed, prior_md, prior_td):
    # The resumed reference starts at zero strain, so stretch factors multiply.
    errors = {
        "thickness_um": float(np.max(np.abs(reference.hU() - resumed.hU()))),
        "density": float(np.max(np.abs(reference.D() - resumed.D()))),
        "pc_MPa": float(np.max(np.abs(reference.pc - resumed.pc))),
        "md_strain": abs(reference.lam_md - prior_md * resumed.lam_md),
        "td_strain": abs(reference.lam_td - prior_td * resumed.lam_td),
    }
    left = reference.log_porosity_in - reference.K * (reference.pc - reference.pc_in)
    right = resumed.log_porosity_in - resumed.K * (resumed.pc - resumed.pc_in)
    errors["log_porosity"] = float(np.max(np.abs(left[reference.porous] - right[reference.porous])))
    return errors


def material_balance(spec, state, total_md, total_td):
    # Reconstruct porous mass from density * skeletal density * thickness * area.
    # For foil, density is not an input: check conserved dense material volume.
    errors = []
    for index, layer in enumerate(spec.layers):
        if layer.kind == "porous":
            expected = layer.areal_mass_g_m2
            actual = layer.skeletal_density_g_cm3 * state.D()[index] * state.hU()[index] * total_md * total_td
        else:
            expected = layer.thickness_um
            actual = state.hU()[index] * total_md * total_td
        errors.append(abs(actual / expected - 1))
    return float(max(errors))


def combine(*errors):
    return {name: max(error.get(name, 0.0) for error in errors) for name in set().union(*errors)}


def assert_errors(errors, roll=False):
    limits = {"thickness_um": 2e-6 if roll else 1e-10,
              "density": 2e-9 if roll else 2e-13,
              "pc_MPa": 2e-5 if roll else 1e-9,
              "md_strain": 2e-9 if roll else 2e-13,
              "td_strain": 2e-9 if roll else 2e-13,
              "log_porosity": 1e-7 if roll else 1e-10,
              "material_balance_relative": 2e-12, "width_mm": 2e-7}
    for name, value in errors.items():
        if not math.isfinite(value) or value > limits[name]:
            raise AssertionError(f"{name}={value:g} exceeds {limits[name]:g}")


def apply_case(row):
    spec, params = StackSpec.from_dict(STACK), true_params()
    continuous = StackState(spec, params)
    continuous.apply(row["p_pre"], row["r_pre"], row["md_pre"], row["td_pre"])
    prior_md, prior_td = continuous.lam_md, continuous.lam_td
    encoded = roundtrip(asdict(continuous.rebase_unloaded("resumed")))
    resumed = StackState(StackSpec.from_dict(encoded), params)
    errors = compare(continuous, resumed, prior_md, prior_td)
    errors["material_balance_relative"] = material_balance(spec, resumed, prior_md, prior_td)
    continuous.apply(row["p_post"], row["r_post"], row["md_post"], row["td_post"])
    resumed.apply(row["p_post"], row["r_post"], row["md_post"], row["td_post"])
    errors = combine(errors, compare(continuous, resumed, prior_md, prior_td), {
        "material_balance_relative": max(material_balance(spec, continuous, continuous.lam_md, continuous.lam_td),
            material_balance(spec, resumed, prior_md * resumed.lam_md, prior_td * resumed.lam_td))})
    assert_errors(errors)
    return {"errors": errors, "exported_stack": encoded}


def roll_case(row, index):
    spec = StackSpec.from_dict(STACK)
    values = {**TRUE_VALUES, **{"glob." + name: row[name] for name in ("alpha", "Q", "psi_md", "psi_td")}}
    params = ParamSet({name: ParamSpec(name, value) for name, value in values.items()})
    first = {"stage_type": "roll", "machine_id": "M1", "roll_diameter_mm": row["diameter"],
             "control_mode": "force", "line_load_set_N_mm": row["load_pre"],
             "speed_m_min": row["speed_pre"], "temp_C": row["temp_pre"]}
    continuous = StackState(spec, params)
    first_stage = RollStage(**{k:v for k,v in first.items() if k != "stage_type"}, width_mm=row["width"])
    first_output = solve_roll(continuous, first_stage, params, Options())
    if not first_output["rate_converged"]:
        raise AssertionError("prepress roll rate failed to converge")
    transferred = roundtrip(prepress_component("sheet", spec, [first], params, row["width"]))
    loaded_spec = validate_component(transferred, params)
    reloaded = StackState(loaded_spec, params)
    history = transferred["layer_history"][spec.names[0]]
    errors = compare(continuous, reloaded, history["lambda_md_from_origin"], history["lambda_td_from_origin"])
    errors["width_mm"] = abs(transferred["width_current_mm"] - row["width"] * continuous.lam_td)
    second = {"stage_type": "roll", "machine_id": "M1", "roll_diameter_mm": row["diameter"],
              "control_mode": "force" if index % 2 == 0 else "gap",
              "line_load_set_N_mm": row["load_post"],
              "gap_set_um": continuous.HU() * row["gap_fraction"] - params.machine("M1")["gap_offset"],
              "speed_m_min": row["speed_post"], "temp_C": row["temp_post"]}
    second_stage = RollStage(**{k:v for k,v in second.items() if k != "stage_type"},
                             width_mm=row["width"] * continuous.lam_td)
    second_output = solve_roll(continuous, second_stage, params, Options())
    if not second_output["rate_converged"]:
        raise AssertionError("continued roll rate failed to converge")
    final = roundtrip(prepress_component("continued", loaded_spec, [second], params,
                                        transferred["width_current_mm"], prior=transferred))
    final_state = StackState(validate_component(final, params), params)
    for layer in spec.layers:
        history = final["layer_history"][layer.name]
        md, td = history["lambda_md_from_origin"], history["lambda_td_from_origin"]
        errors = combine(errors, compare(continuous, final_state, md, td), {
            "material_balance_relative": material_balance(spec, final_state, md, td),
            "width_mm": abs(final["width_current_mm"] - row["width"] * continuous.lam_td)})
    assert_errors(errors, roll=True)
    return {"errors": errors, "first_stage": first, "second_stage": second,
            "prepress_state": transferred, "continued_state": final}


APPLY_RANGES = [("p_pre", 20, 1500, "linear"), ("r_pre", .25, 2, "log"),
                ("md_pre", 0, .25, "linear"), ("td_pre", 0, .08, "linear"),
                ("p_post", 20, 1500, "linear"), ("r_post", .25, 2, "log"),
                ("md_post", 0, .25, "linear"), ("td_post", 0, .08, "linear")]
ROLL_RANGES = [("width", 50, 150, "linear"), ("load_pre", 100, 650, "linear"),
               ("load_post", 100, 1000, "linear"), ("speed_pre", .5, 4, "log"),
               ("speed_post", .5, 4, "log"), ("temp_pre", 25, 100, "linear"),
               ("temp_post", 25, 100, "linear"), ("alpha", 0, .05, "linear"),
               ("Q", 10, 40, "linear"), ("psi_md", 0, .15, "linear"),
               ("psi_td", 0, .04, "linear"), ("diameter", 160, 300, "linear"),
               ("gap_fraction", .88, 1.01, "linear")]


def run(out_dir, power=7, roll_power=6, seed=20261202):
    if any(isinstance(p, bool) or not isinstance(p, int) or not 0 <= p <= 16 for p in (power, roll_power)):
        raise ValueError("powers must be integers between zero and 16")
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    apply_u, apply_rows = design(power, seed, APPLY_RANGES)
    roll_u, roll_rows = design(roll_power, seed + 1, ROLL_RANGES)
    edges = [
        dict(p_pre=0, r_pre=1, md_pre=.2, td_pre=.05, p_post=0, r_post=1, md_post=.2, td_post=.05),
        dict(p_pre=900, r_pre=1, md_pre=.2, td_pre=.05, p_post=50, r_post=.5, md_post=.15, td_post=.04),
        dict(p_pre=1200, r_pre=40, md_pre=.2, td_pre=.05, p_post=1400, r_post=42, md_post=.15, td_post=.04),
    ]
    cases = [("apply", index, row) for index, row in enumerate(apply_rows)]
    cases += [("edge", index, row) for index, row in enumerate(edges)]
    cases += [("roll", index, row) for index, row in enumerate(roll_rows)]
    results = []
    with (out / "transfer_cases.jsonl").open("w", encoding="utf-8") as stream:
        for kind, index, row in cases:
            result = {"case_id": f"{kind}_{index:05d}", "kind": kind, "inputs": row}
            try:
                result.update(roll_case(row, index) if kind == "roll" else apply_case(row))
                result["status"] = "passed"
            except Exception as exc:
                # Preserve every design point and its failure; never refill or drop it.
                result.update(status="failed", error=f"{type(exc).__name__}: {exc}")
            results.append(result)
            stream.write(json.dumps(result, allow_nan=False) + "\n")
    errors = [result["errors"] for result in results if "errors" in result]
    summary = {
        "synthetic_only": True, "seed": seed, "roll_seed": seed + 1,
        "n_cases": len(results), "n_passed": sum(r["status"] == "passed" for r in results),
        "n_failed": sum(r["status"] == "failed" for r in results),
        "groups": {kind: {"total": sum(r["kind"] == kind for r in results),
                          "passed": sum(r["kind"] == kind and r["status"] == "passed" for r in results)}
                   for kind in ("apply", "edge", "roll")},
        "maximum_errors": combine(*errors) if errors else {},
        "sampling": {"apply_power": power, "roll_power": roll_power,
                     "apply_ranges": APPLY_RANGES, "roll_ranges": ROLL_RANGES,
                     "apply_unit_sha256": hashlib.sha256(apply_u.tobytes()).hexdigest(),
                     "roll_unit_sha256": hashlib.sha256(roll_u.tobytes()).hexdigest()},
        "failed_cases": [{k:r[k] for k in ("case_id", "error", "inputs")} for r in results if r["status"] == "failed"],
        "environment": {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__},
        "source_sha256": {str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
                          for path in [Path(__file__).resolve(), *(ROOT / "rollpress_sim" / name for name in
                              ("prepress.py", "stack.py", "process.py", "params.py", "synthetic.py"))]},
        "limitations": ["Synthetic same-model continuity checks do not validate real material or process accuracy.",
                        "Uniform, fully unloaded state only; no residual stress, interface damage or delayed recovery.",
                        "Foil balance checks dense material volume because foil skeletal density is not an input.",
                        "Failed points are retained; sampled cases do not establish universal correctness.",
                        "Maximum numerical errors cover completed comparisons; any failed case prevents an overall pass."]}
    (out / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, help="output directory containing summary.json and transfer_cases.jsonl")
    parser.add_argument("--power", type=int, default=7)
    parser.add_argument("--roll-power", type=int, default=6)
    parser.add_argument("--seed", type=int, default=20261202)
    args = parser.parse_args()
    summary = run(args.out, args.power, args.roll_power, args.seed)
    print(json.dumps({key: summary[key] for key in ("n_cases", "n_passed", "n_failed", "groups", "maximum_errors")}, indent=2))
    raise SystemExit(bool(summary["n_failed"]))


if __name__ == "__main__":
    main()
