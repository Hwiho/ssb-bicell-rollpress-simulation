"""Reproducible scrambled-Sobol numerical checks; synthetic ranges are not process ratings.

Run: python -m rollpress_sim.sobol_check --out PATH --power 8 --seeds 20261202 20261203
Each profile/seed keeps every one of its 2**power design points, including rejected inputs.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import copy
from dataclasses import replace
import hashlib
import json
import math
from pathlib import Path
import platform
import time

import numpy as np
import pandas as pd
import scipy
from scipy.stats import qmc

from .params import ParamSet, ParamSpec
from .process import (BeltStage, Options, RollStage, hitchcock_C, rate_factor,
                      solve_belt, solve_roll)
from .stack import StackSpec, StackState
from .synthetic import STACK, TRUE_VALUES

PROFILES = ("three_roll_force", "three_roll_gap", "rolls_belt_pressure", "rolls_belt_gap")


def bounds():
    result = {}
    def add(name, low, high, scale="linear"):
        unit = ("mm" if name == "width" or name.startswith("diameter_") else
                "m/min" if name.startswith("speed_") else
                "degC" if "temperature" in name else
                "N/mm" if name.startswith("load_") else
                "N/um" if name == "mill" else "um" if name == "offset" else
                "kJ/mol" if name == "Q" else "MPa" if name == "belt_pressure" else
                "s" if name == "belt_time" else "dimensionless")
        result[name] = {"low": low, "high": high, "scale": scale, "unit": unit}
    for layer in STACK["layers"]:
        if layer["kind"] == "porous":
            add("D_" + layer["name"], .65, .90)
            add("mass_scale_" + layer["name"], .8, 1.2)
    for material in ("cathode", "se", "anode"):
        add(material + "_K_scale", .6, 1.6, "log")
        add(material + "_pc_scale", .5, 1.5)
        add(material + "_M_scale", .8, 1.5, "log")
    for name, lo, hi in (("alpha", 0, .08), ("Q", 10, 50), ("psi_md", 0, .15),
                         ("psi_td", 0, .04), ("mill", 1500, 10000), ("offset", -10, 10),
                         ("width", 20, 200)):
        add(name, lo, hi)
    for i in range(3):
        for name, lo, hi, scale in (("diameter", 120, 400, "linear"), ("speed", .2, 10, "log"),
                                    ("temperature", 20, 140, "linear"), ("load", 50, 1800, "linear"),
                                    ("gap_fraction", .72, 1.04, "linear")):
            add(f"{name}_{i+1}", lo, hi, scale)
    add("belt_pressure", 20, 700)
    add("belt_time", 1, 300, "log")
    add("belt_temperature", 20, 140)
    add("belt_gap_fraction", .76, 1.02)
    return result


def design(power: int, seed: int):
    if isinstance(power, bool) or not isinstance(power, int) or not 0 <= power <= 16:
        raise ValueError("power must be an integer in [0,16]")
    limits = bounds()
    unit = qmc.Sobol(d=len(limits), scramble=True, seed=seed).random_base2(power)
    mapped = np.empty_like(unit)
    for j, b in enumerate(limits.values()):
        lo, hi = b["low"], b["high"]
        mapped[:, j] = (np.exp(np.log(lo) + unit[:, j] * np.log(hi / lo))
                        if b["scale"] == "log" else lo + unit[:, j] * (hi - lo))
    return unit, pd.DataFrame(mapped, columns=limits)


def case_definition(row: dict, profile: str) -> dict:
    if profile not in PROFILES:
        raise ValueError("unknown Sobol profile")
    stack = copy.deepcopy(STACK)
    params = dict(TRUE_VALUES)
    for layer in stack["layers"]:
        if layer["kind"] == "porous":
            layer["D_in"] = row["D_" + layer["name"]]
            layer["areal_mass_g_m2"] *= row["mass_scale_" + layer["name"]]
    for material in ("cathode", "se", "anode"):
        for key, dimension in (("K", "K"), ("pc_in", "pc"), ("M_dense", "M")):
            params[f"mat.{material}.{key}"] *= row[f"{material}_{dimension}_scale"]
    for key in ("alpha", "Q", "psi_md", "psi_td"):
        params["glob." + key] = row[key]
    params["mach.M1.M_mill"] = row["mill"]
    params["mach.M1.gap_offset"] = row["offset"]
    spec = StackSpec.from_dict(stack)
    ps = ParamSet()
    for name, value in params.items():
        ps.add(ParamSpec(name, value))
    inlet = StackState(spec, ps).HU()
    stages = []
    for i in range(1, 4):
        stages.append({"kind": "roll", "machine_id": "M1", "roll_diameter_mm": row[f"diameter_{i}"],
                       "control_mode": "gap" if profile == "three_roll_gap" else "force",
                       "speed_m_min": row[f"speed_{i}"], "temp_C": row[f"temperature_{i}"],
                       "width_mm": row["width"],
                       "line_load_set_N_mm": row[f"load_{i}"],
                       "gap_set_um": inlet * row[f"gap_fraction_{i}"] - row["offset"]})
    if profile.startswith("rolls_belt"):
        stages.append({"kind": "belt", "belt_mode": "isobaric" if profile.endswith("pressure") else "isochoric",
                       "belt_time_s": row["belt_time"], "temp_C": row["belt_temperature"],
                       "belt_pressure_MPa": row["belt_pressure"],
                       "belt_gap_um": inlet * row["belt_gap_fraction"]})
    return {"stack": stack, "params": params, "stages": stages}


def _objects(definition):
    ps = ParamSet()
    for name, value in definition["params"].items():
        ps.add(ParamSpec(name, value))
    stages = []
    for data in definition["stages"]:
        data = dict(data)
        kind = data.pop("kind")
        stages.append((RollStage if kind == "roll" else BeltStage)(**data))
    return StackState(StackSpec.from_dict(definition["stack"]), ps), ps, stages


def _assert(condition, message):
    if not condition:
        raise AssertionError(message)


def _close(actual, expected, name, rtol=1e-6, atol=1e-7):
    _assert(np.allclose(actual, expected, rtol=rtol, atol=atol),
            f"{name}: actual={actual}, expected={expected}")


def check_stage(state, before, stage, output, params):
    after = state.snapshot()
    _assert(all(math.isfinite(v) for v in after.values()), "nonfinite committed state")
    _assert(np.all(state.hU() > 0), "nonpositive layer thickness")
    _assert(np.all((state.D() > 0) & (state.D() <= 1)), "unloaded density outside (0,1]")
    _assert(after["HU"] <= before["HU"] + 1e-7, "unloaded thickness increased with nonnegative strain partition")
    area = state.lam_md * state.lam_td
    mass_error = float(np.max(np.abs(state.D() * state.hU() * area / state.b - 1)))
    _assert(mass_error < 1e-12, "layer mass conservation including foil")
    for name in state.spec.porous_names:
        _assert(after[f"D_{name}"] + 1e-12 >= before[f"D_{name}"], "density history decreased")
        _assert(after[f"pc_{name}_MPa"] + 1e-8 >= before[f"pc_{name}_MPa"], "hardening history decreased")
    _assert(after["elong_md_cum"] + 1e-12 >= before["elong_md_cum"], "MD elongation history decreased")
    _assert(after["elong_td_cum"] + 1e-12 >= before["elong_td_cum"], "TD elongation history decreased")
    _assert(output["rate_converged"], "rate iteration not converged")
    if not output["contact"]:
        _close(np.array(list(after.values())), np.array(list(before.values())), "no-contact state")
        _close(output["peak_pressure_MPa"], 0, "no-contact pressure")
        return {"mass_error": mass_error, "control_relative_error": 0.0, "rate_relative_error": 0.0}
    for key in ("H_min_um", "peak_pressure_MPa", "rate_factor", "dwell_s"):
        _assert(math.isfinite(output[key]) and output[key] > 0, f"invalid contact output {key}")
    _assert(output["H_min_um"] <= after["HU"] + .01, "loaded thickness above unloaded thickness")
    g = params.glob()
    expected_rate = rate_factor(output["dwell_s"], stage.temp_C, g["alpha"], g["Q"], g["t_ref"], g["T_ref"])
    rate_error = abs(output["rate_factor"] / expected_rate - 1)
    _assert(rate_error <= 1.01e-4, "rate/time fixed point residual")
    control_error = 0.0
    if isinstance(stage, RollStage):
        F = output["line_load_N_mm"]
        machine = params.machine(stage.machine_id)
        _close(output["total_force_N"], F * stage.width_mm, "total force")
        if stage.control_mode == "force":
            control_error = abs(F / stage.line_load_set_N_mm - 1)
            _assert(control_error < 2e-6, "force-control residual")
        else:
            expected = stage.gap_set_um + machine["gap_offset"] + F * stage.width_mm / machine["M_mill"]
            control_error = abs(output["H_min_um"] - expected) / before["HU"]
            _close(output["H_min_um"], expected, "gauge-meter equation")
        R = stage.roll_diameter_mm / 2
        C = hitchcock_C(machine["E_roll"], machine["nu_roll"])
        expected_R = R * (1 + C * F / ((before["HU"] - output["H_min_um"]) / 1000))
        _close(output["R_eff_mm"], expected_R, "Hitchcock radius", rtol=1e-11)
    elif stage.belt_mode == "isobaric":
        _close(output["peak_pressure_MPa"], stage.belt_pressure_MPa, "belt pressure")
    else:
        _close(output["H_min_um"], stage.belt_gap_um, "belt gap")
    return {"mass_error": mass_error, "control_relative_error": control_error, "rate_relative_error": rate_error}


def evaluate(task):
    case_id, definition, paired = task
    state, ps, stages = _objects(definition)
    outputs, metrics, alternatives = [], [], []
    status, error, failure_stage = "passed", None, None
    paired_errors = []
    for index, stage in enumerate(stages):
        before = state.snapshot()
        try:
            output = (solve_roll if isinstance(stage, RollStage) else solve_belt)(state, stage, ps, Options())
            metrics.append(check_stage(state, before, stage, output, ps))
            output.update(stage_index=index + 1, stage_type="roll" if isinstance(stage, RollStage) else "belt",
                          HU_in=before["HU"], mass_balance_error=state.areal_mass_balance_error())
            outputs.append(output)
            if isinstance(stage, RollStage):
                if stage.control_mode == "force":
                    mach = ps.machine(stage.machine_id)
                    alternative = replace(stage, control_mode="gap", gap_set_um=output["H_min_um"] - mach["gap_offset"] - output["line_load_N_mm"] * stage.width_mm / mach["M_mill"])
                else:
                    alternative = replace(stage, control_mode="force", line_load_set_N_mm=output["line_load_N_mm"])
            else:
                alternative = (replace(stage, belt_mode="isochoric", belt_gap_um=output["H_min_um"])
                               if stage.belt_mode == "isobaric" else replace(stage, belt_mode="isobaric", belt_pressure_MPa=output["peak_pressure_MPa"]))
            alternatives.append(alternative)
        except Exception as exc:
            failure_stage, error = index + 1, f"{type(exc).__name__}: {exc}"
            if isinstance(exc, AssertionError):
                status = "invariant_failure"
            elif isinstance(exc, ValueError) and any(s in str(exc) for s in (
                    "outside the supported pressure/elastic range", "linear-elastic strain validity", "no supported monotone loading branch")):
                status = "domain_rejected"
                if state.snapshot() != before:
                    status, error = "invariant_failure", "state mutated on rejected stage: " + error
            else:
                status = "numerical_failure"
            break
    if status == "passed" and paired:
        other, _, _ = _objects(definition)
        try:
            for stage, expected in zip(alternatives, outputs):
                actual = (solve_roll if isinstance(stage, RollStage) else solve_belt)(other, stage, ps, Options())
                for key in ("HU", "elong_md_cum", "elong_td_cum") + tuple("D_" + n for n in state.spec.porous_names):
                    difference = abs(actual[key] - expected[key])
                    paired_errors.append(difference)
                    _close(actual[key], expected[key], "paired control " + key, rtol=2e-4, atol=2e-5)
        except Exception as exc:
            status, error = "paired_failure", f"{type(exc).__name__}: {exc}"
    return {"case_id": case_id, "status": status, "failure_stage": failure_stage, "error": error,
            "outputs": outputs, "max_mass_error": max((v["mass_error"] for v in metrics), default=0),
            "max_control_relative_error": max((v["control_relative_error"] for v in metrics), default=0),
            "max_rate_relative_error": max((v["rate_relative_error"] for v in metrics), default=0),
            "paired_checked": paired and status in ("passed", "paired_failure"),
            "max_paired_absolute_error_mixed_units": max(paired_errors, default=0)}


def _safe(value):
    if isinstance(value, dict):
        return {k: _safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_safe(v) for v in value]
    if isinstance(value, (float, np.floating)) and not math.isfinite(value):
        return None
    return value


def run(out_dir, power=8, seeds=(20261202, 20261203), jobs=1):
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("seeds must be nonempty and distinct")
    if jobs < 1:
        raise ValueError("jobs must be positive")
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    started = time.time()
    tasks, designs, unit_designs, provenance = [], [], [], []
    for seed in seeds:
        unit, frame = design(power, seed)
        provenance.append({"seed": seed, "unit_sha256": hashlib.sha256(unit.tobytes()).hexdigest(),
                           "n": len(frame), "dimension": unit.shape[1],
                           "max_1d_quartile_count_error": float(max(abs(np.histogram(unit[:, j], bins=[0,.25,.5,.75,1])[0] - len(unit)/4).max() for j in range(unit.shape[1])))})
        raw = pd.DataFrame(unit, columns=bounds())
        raw.insert(0, "point_index", np.arange(len(raw)))
        raw.insert(0, "seed", seed)
        unit_designs.append(raw)
        frame.insert(0, "point_index", np.arange(len(frame)))
        frame.insert(0, "seed", seed)
        designs.append(frame)
        for profile in PROFILES:
            for index, row in frame.iterrows():
                definition = case_definition(row.to_dict(), profile)
                case_id = f"{seed}_{profile}_{index:05d}"
                tasks.append((case_id, definition, index < min(16, len(frame))))
    pd.concat(designs, ignore_index=True).to_csv(out / "design.csv", index=False)
    pd.concat(unit_designs, ignore_index=True).to_csv(out / "unit_design.csv", index=False)
    with (out / "inputs.jsonl").open("w", encoding="utf-8") as stream:
        for case_id, definition, paired in tasks:
            stream.write(json.dumps({"case_id": case_id, "paired": paired, **definition}, allow_nan=False) + "\n")
    results = []
    executor = ProcessPoolExecutor(max_workers=jobs) if jobs > 1 else None
    try:
        iterator = executor.map(evaluate, tasks, chunksize=8) if executor else map(evaluate, tasks)
        with (out / "results.jsonl").open("w", encoding="utf-8") as stream:
            for result in iterator:
                results.append(result)
                stream.write(json.dumps(_safe(result), allow_nan=False) + "\n")
                if len(results) % 128 == 0:
                    print(f"Sobol: {len(results)}/{len(tasks)} cases checked", flush=True)
    finally:
        if executor:
            executor.shutdown()
    concise = pd.DataFrame([{k:v for k,v in r.items() if k != "outputs"} for r in results])
    concise.to_csv(out / "case_summary.csv", index=False)
    rows = [{"case_id": r["case_id"], "case_status": r["status"], **o} for r in results for o in r["outputs"]]
    pd.DataFrame(rows).to_csv(out / "stage_outputs.csv", index=False)
    failed = {r["case_id"]: r for r in results if r["status"] != "passed"}
    with (out / "replay_cases.jsonl").open("w", encoding="utf-8") as stream:
        for case_id, definition, paired in tasks:
            if case_id in failed:
                stream.write(json.dumps(_safe({"input": definition, "result": failed[case_id], "paired": paired}), allow_nan=False) + "\n")
    groups = {}
    for seed in seeds:
        for profile in PROFILES:
            subset = concise[concise.case_id.str.startswith(f"{seed}_{profile}_")]
            groups[f"{seed}/{profile}"] = subset.status.value_counts().to_dict()
    summary = {"synthetic_only": True, "sampling": "scrambled Sobol random_base2; no points dropped, thinned or resampled",
               "power": power, "seeds": list(seeds), "profiles": list(PROFILES), "bounds": bounds(),
               "designs": provenance,
               "profile_coupling": "The four profiles reuse each seed's complete Sobol block for paired comparisons.",
               "tolerances": {"mass_relative": 1e-12, "force_relative": 2e-6,
                              "rate_relative": 1.01e-4, "paired_state_relative": 2e-4,
                              "paired_state_absolute": 2e-5, "loaded_vs_unloaded_um": .01},
               "n_cases": len(results), "n_completed_stages": len(rows),
               "counts": concise.status.value_counts().to_dict(), "groups": groups,
               "paired_cases": int(concise.paired_checked.sum()),
               "max_mass_error": float(concise.max_mass_error.max()),
               "max_control_relative_error": float(concise.max_control_relative_error.max()),
               "max_rate_relative_error": float(concise.max_rate_relative_error.max()),
               "seconds": time.time() - started,
               "environment": {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__},
               "limitations": ["Same-model numerical checks do not validate real material accuracy.",
                               "No Sobol sensitivity indices or IID failure-rate confidence intervals are estimated.",
                               "Gap bounds are fractions of inlet thickness; out-of-domain points remain in the denominator.",
                               "Roll/belt nonapplicable outputs (e.g. belt line load) are null in JSON, not solver failures."]}
    (out / "summary.json").write_text(json.dumps(_safe(summary), indent=2, allow_nan=False), encoding="utf-8")
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True)
    parser.add_argument("--power", type=int, default=8)
    parser.add_argument("--seeds", type=int, nargs="+", default=[20261202, 20261203])
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args(argv)
    summary = run(args.out, args.power, tuple(args.seeds), args.jobs)
    print(json.dumps({k: summary[k] for k in ("n_cases", "counts", "paired_cases", "max_mass_error", "seconds")}, indent=2))
    raise SystemExit(1 if any(summary["counts"].get(k, 0) for k in ("invariant_failure", "numerical_failure", "paired_failure")) else 0)


if __name__ == "__main__":
    main()
