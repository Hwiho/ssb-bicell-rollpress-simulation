"""Unloaded component prepress -> cut/stack -> bicell rolling with layer history.

This is the existing L0 model, not a residual-stress or interface-bonding solver.
Components are reusable state templates for separate uniform pieces, not inventories.
"""
from __future__ import annotations

from dataclasses import asdict, replace
import hashlib
import json
import math
from pathlib import Path
import re

import numpy as np
import pandas as pd

from .params import ParamSet
from .process import BeltStage, Options, RollStage, solve_belt, solve_roll
from .stack import StackSpec, StackState
from .prepress_report import write_prepress_report

SCHEMA = "rollpress.unloaded-component.v1"


def _safe(value):
    if isinstance(value, dict):
        return {str(k): _safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [_safe(v) for v in value]
    if isinstance(value, np.generic):
        return _safe(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _write(path, value):
    Path(path).write_text(json.dumps(_safe(value), ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def _checksum(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def _positive(value, name):
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a finite positive number")
    try:
        value = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be a finite positive number") from exc
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be a finite positive number")
    return value


def _identifier(value, name):
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", value):
        raise ValueError(f"{name} must use letters, digits, underscores or hyphens")
    return value


def _contract(spec, params):
    materials = {}
    for layer in spec.layers:
        key = layer.kind + ":" + layer.material
        if layer.kind == "porous":
            m = params.material(layer.material)
            materials[key] = {k: m[k] for k in ("K", "M_dense", "n_el")}
        else:
            materials[key] = {"M": params.foil_modulus(layer.material)}
    g = params.glob()
    return {"law": "anchored-Heckel-unloaded-v1", "materials": materials,
            "equivalent_pressure_reference": {"t_ref": g["t_ref"], "T_ref": g["T_ref"]}}


def validate_component(artifact, params):
    if not isinstance(artifact, dict) or artifact.get("schema") != SCHEMA:
        raise ValueError("unsupported component-state schema")
    expected = artifact.get("sha256")
    payload = {k:v for k,v in artifact.items() if k != "sha256"}
    if expected != _checksum(payload):
        raise ValueError("component-state checksum mismatch; regenerate the state")
    spec = StackSpec.from_dict(artifact["stack"])
    if artifact["material_contract"] != _contract(spec, params):
        raise ValueError("component material law/reference changed; rerun its prepress instead of reusing this state")
    state = StackState(spec, params)
    _positive(artifact["width_current_mm"], "component width")
    if set(artifact["layer_history"]) != set(spec.names):
        raise ValueError("component history must describe every layer exactly once")
    for name, history in artifact["layer_history"].items():
        for axis in ("md", "td"):
            _positive(history[f"lambda_{axis}_from_origin"], f"{name} prior {axis} stretch")
    for key, value in state.snapshot().items():
        if not math.isclose(value, artifact["unloaded_snapshot"][key], rel_tol=1e-11, abs_tol=1e-10):
            raise ValueError("component stack and unloaded snapshot disagree")
    return spec


def load_component(path, params):
    artifact = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    validate_component(artifact, params)
    return artifact


def _run_stages(state, stages, params, width_mm):
    width_mm = _positive(width_mm, "incoming width_mm")
    outputs = []
    actual_stages = []
    if not isinstance(stages, list):
        raise ValueError("stages must be a list")
    for i, definition in enumerate(stages):
        definition = dict(definition)
        kind = definition.pop("stage_type", None)
        before = state.snapshot()
        incoming_width = width_mm * state.lam_td
        if kind == "roll":
            if "width_mm" in definition and not math.isclose(float(definition["width_mm"]), incoming_width, rel_tol=1e-9):
                raise ValueError("stage width_mm conflicts with incoming TD stretch; omit width_mm for automatic propagation")
            definition["width_mm"] = incoming_width
            stage = RollStage(**definition)
            output = solve_roll(state, stage, params, Options())
        elif kind == "belt":
            stage = BeltStage(**definition)
            output = solve_belt(state, stage, params, Options())
        else:
            raise ValueError("stage_type must be roll or belt")
        output.update(stage_index=i + 1, stage_type=kind, HU_in=before["HU"],
                      thickness_out_um=state.HU(), width_in_mm=incoming_width,
                      width_out_mm=width_mm * state.lam_td,
                      mass_balance_error=state.areal_mass_balance_error())
        actual_stages.append({"stage_type": kind, **asdict(stage)})
        outputs.append(output)
    return outputs, actual_stages


def prepress_component(component_id, spec, stages, params, width_mm, prior=None):
    """Press a supplied sheet/block, then export a fresh unloaded area reference."""
    _identifier(component_id, "component_id")
    width_mm = _positive(width_mm, "component width_mm")
    if prior is not None:
        validated = validate_component(prior, params)
        if asdict(validated) != asdict(spec):
            raise ValueError("prior state and supplied component stack disagree")
        if width_mm > prior["width_current_mm"] * (1 + 1e-10):
            raise ValueError("component cannot be widened without a modeled stretching operation")
    state = StackState(spec, params)
    initial = state.snapshot()
    outputs, actual = _run_stages(state, stages, params, width_mm)
    transferred = state.rebase_unloaded(component_id)
    history = {}
    for layer in spec.layers:
        old = prior["layer_history"][layer.name] if prior else {
            "origin": component_id + ":" + layer.name,
            "lambda_md_from_origin": 1.0, "lambda_td_from_origin": 1.0}
        history[layer.name] = {"origin": old["origin"],
                              "lambda_md_from_origin": old["lambda_md_from_origin"] * state.lam_md,
                              "lambda_td_from_origin": old["lambda_td_from_origin"] * state.lam_td}
    payload = {"schema": SCHEMA, "component_id": component_id,
               "reference": "fully_unloaded_uniform_sheet_after_prepress",
               "parameter_values": params.values(), "input_stack": asdict(spec),
               "input_width_mm": width_mm,
               "stack": asdict(transferred), "material_contract": _contract(spec, params),
               "width_current_mm": float(width_mm * state.lam_td),
               "layer_history": history, "unloaded_snapshot": StackState(transferred, params).snapshot(),
               "prepress_summary": {"inlet_thickness_um": initial["HU"], "outlet_thickness_um": state.HU(),
                                    "thickness_reduction_fraction": 1 - state.HU() / initial["HU"],
                                    "elong_md_increment": state.lam_md - 1,
                                    "elong_td_increment": state.lam_td - 1},
               "stage_settings": actual, "stage_outputs": _safe(outputs),
               "parent_state_sha256": prior["sha256"] if prior else None,
               "assumptions": ["Uniform unloaded state; no residual stress, tension, curvature or delayed recovery.",
                               "A reused template represents a separate piece of the same processed material."]}
    payload["sha256"] = _checksum(payload)
    validate_component(payload, params)
    return payload


def assemble_components(components, assembly, params):
    """Stack entire components; reusing a sheet creates a separately named piece."""
    width = _positive(assembly["width_mm"], "assembly width_mm")
    blocks = assembly.get("blocks")
    if not isinstance(blocks, list) or not blocks:
        raise ValueError("assembly.blocks must be a nonempty list")
    layers, rows, instances = [], [], set()
    for block in blocks:
        component_id = block["component"]
        instance = _identifier(block["instance_id"], "instance_id")
        if instance in instances:
            raise ValueError("assembly instance_id values must be unique")
        instances.add(instance)
        artifact = components[component_id]
        spec = validate_component(artifact, params)
        if width > artifact["width_current_mm"] * (1 + 1e-10):
            raise ValueError(f"assembly width exceeds component {component_id}; stretching to fit is not modeled")
        names = block.get("rename", {name: instance + "__" + name for name in spec.names})
        if set(names) != set(spec.names):
            raise ValueError("rename must cover every layer of the complete component")
        if not isinstance(block.get("flip", False), bool):
            raise ValueError("block flip must be a boolean")
        source_layers = list(reversed(spec.layers)) if block.get("flip", False) else spec.layers
        for layer in source_layers:
            history = artifact["layer_history"][layer.name]
            renamed = replace(layer, name=names[layer.name])
            layers.append(renamed)
            rows.append({"layer": renamed.name, "kind": layer.kind, "material": layer.material,
                         "component": component_id, "instance_id": instance, "source_layer": layer.name,
                         "source_state_sha256": artifact["sha256"], "origin": history["origin"],
                         "prior_elong_md": history["lambda_md_from_origin"] - 1,
                         "prior_elong_td": history["lambda_td_from_origin"] - 1,
                         "D_in": layer.D_in, "pc_in_MPa": layer.pc_in_MPa,
                         "areal_mass_g_m2": layer.areal_mass_g_m2,
                         "thickness_in_um": artifact["unloaded_snapshot"][f"h_{layer.name}_um"]})
    spec = StackSpec(assembly.get("stack_id", "assembled_bicell"), layers,
                     "Cut and stack fully unloaded components; common assembly strain starts at zero")
    state = StackState(spec, params)
    return spec, state, rows


def _params_with_overrides(base, overrides):
    if not isinstance(overrides, dict):
        raise ValueError("parameter_overrides must be an object")
    unknown = set(overrides) - set(base.values())
    if unknown:
        raise ValueError(f"declare parameters before overriding them: {sorted(unknown)}")
    return base.with_values(overrides)


def run_prepress(cfg):
    definitions = cfg.section("components")
    if not definitions:
        raise ValueError("components are required")
    out = cfg.out_dir
    manifest = {"status": "running", "workflow": "prepress_then_assemble",
                "config_sha256": _checksum(cfg.raw), "files": []}
    _write(out / "prepress_manifest.json", manifest)
    write_prepress_report(out, status="running")
    try:
        components = {}
        for name, definition in definitions.items():
            _identifier(name, "component name")
            params = _params_with_overrides(cfg.params, definition.get("parameter_overrides", {}))
            if ("stack" in definition) == ("state_file" in definition):
                raise ValueError("component needs exactly one of stack or state_file")
            prior = load_component(cfg.resolve(definition["state_file"]), params) if "state_file" in definition else None
            spec = StackSpec.from_dict(prior["stack"] if prior else definition["stack"])
            width = _positive(definition.get("width_mm", prior["width_current_mm"] if prior else None), "component width_mm")
            components[name] = prepress_component(name, spec, definition.get("stages", []), params, width, prior)
        result = {"components": components, "parameter_values": cfg.params.values(),
                  "metadata": cfg.section("metadata"), "calibration_performed": False, "assumptions": [
            "All transferred states are fully unloaded; assembly itself adds no deformation.",
            "Common bicell strain is measured from assembly; material-origin strains remain layer-specific.",
            "No interface slip, bonding, damage, foil plasticity, residual stress or delayed recovery is modeled."]}
        assembly = cfg.section("assembly")
        if assembly:
            spec, state, mapping = assemble_components(components, assembly, cfg.params)
            inlet = state.snapshot()
            outputs, settings = _run_stages(state, assembly.get("stages", []), cfg.params, assembly["width_mm"])
            for row in mapping:
                name = row["layer"]
                row["thickness_out_um"] = state.snapshot()[f"h_{name}_um"]
                row["D_out"] = state.snapshot().get(f"D_{name}")
                row["pc_out_MPa"] = state.snapshot().get(f"pc_{name}_MPa")
                row["bicell_elong_md_increment"] = state.lam_md - 1
                row["bicell_elong_td_increment"] = state.lam_td - 1
                row["material_origin_elong_md"] = (1 + row["prior_elong_md"]) * state.lam_md - 1
                row["material_origin_elong_td"] = (1 + row["prior_elong_td"]) * state.lam_td - 1
            result["assembly"] = {"stack": asdict(spec), "inlet": inlet, "outlet": state.snapshot(),
                                  "stage_settings": settings, "stage_outputs": outputs, "layers": mapping,
                                  "thickness_reduction_fraction": 1 - state.HU() / inlet["HU"],
                                  "final_unloaded_stack": asdict(state.rebase_unloaded(spec.stack_id + "_after"))}
        # Write only after all calculations succeeded; the manifest gates complete results.
        files = []
        for name, artifact in components.items():
            path = out / (name + "_state.json")
            _write(path, artifact)
            files.append(path.name)
        if assembly:
            _write(out / "assembled_stacks.json", {"stacks": [result["assembly"]["stack"]]})
            _write(out / "after_bicell_stacks.json", {"stacks": [result["assembly"]["final_unloaded_stack"]]})
            pd.DataFrame(result["assembly"]["stage_outputs"]).to_csv(out / "bicell_stages.csv", index=False)
            pd.DataFrame(result["assembly"]["layers"]).to_csv(out / "layer_history.csv", index=False)
            files.extend(["assembled_stacks.json", "after_bicell_stacks.json", "bicell_stages.csv", "layer_history.csv"])
        _write(out / "prepress_result.json", result)
        write_prepress_report(out, result=result, status="ready")
        files.extend(["prepress_result.json", "prepress_report.html"])
        manifest.update(status="ready", files={name: hashlib.sha256((out / name).read_bytes()).hexdigest() for name in files})
        _write(out / "prepress_manifest.json", manifest)
        return result
    except Exception as exc:
        write_prepress_report(out, status="failed", error=str(exc))
        manifest.update(status="failed", error=str(exc))
        _write(out / "prepress_manifest.json", manifest)
        raise
