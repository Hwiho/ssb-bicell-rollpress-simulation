"""Bind locally generated models and FEM designs to the inputs that produced them."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import tempfile


def file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _digest(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def input_signature(cfg) -> str:
    data = cfg.section("data")
    inputs = {key: file_hash(cfg.resolve(data[key])) for key in ("records", "stacks")}
    settings = {key: cfg.section(key) for key in ("params", "calibration", "discrepancy")}
    settings["noise"] = cfg.noise
    settings["infer_D_in_from_thickness"] = bool(data.get("infer_D_in_from_thickness", False))
    settings["group_by"] = cfg.section("validation").get("group_by", "lot_id")
    # Source hashes also invalidate outputs after a local numerical-model edit.
    source = Path(__file__).parent
    code = {name: file_hash(source / name) for name in (
        "__init__.py", "params.py", "stack.py", "process.py", "data.py", "calibrate.py",
        "discrepancy.py", "hybrid.py", "fem_bridge.py", "validate.py", "config.py")}
    return _digest({"inputs": inputs, "settings": settings, "code": code})


def _write(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temp = tempfile.mkstemp(prefix=path.name + ".", dir=path.parent)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            json.dump(value, stream, indent=2, allow_nan=False)
        os.replace(temp, path)
    finally:
        if os.path.exists(temp):
            os.unlink(temp)


def write_manifest(cfg, status: str, artifacts=(), error=None) -> dict:
    manifest = {"schema": 1, "status": status, "input_signature": input_signature(cfg),
                "artifacts": {name: file_hash(cfg.out_dir / name) for name in artifacts}}
    if error is not None:
        manifest["error"] = str(error)
    _write(cfg.out_dir / "model_manifest.json", manifest)
    return manifest


def verify_model(cfg) -> dict:
    path = cfg.out_dir / "model_manifest.json"
    if not path.exists():
        raise ValueError("Model provenance is missing; run calibrate with the current code and config first")
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if manifest.get("schema") != 1 or manifest.get("status") != "ready":
        raise ValueError("Model is not ready (calibration failed or incomplete); run calibrate successfully first")
    if manifest.get("input_signature") != input_signature(cfg):
        raise ValueError("Model inputs or calculation code changed; run calibrate again")
    artifacts = manifest.get("artifacts", {})
    if not {"calibration.json", "discrepancy.pkl"}.issubset(artifacts):
        raise ValueError("Model manifest is incomplete; run calibrate again")
    allowed = {"calibration.json", "discrepancy.pkl", "fem_surrogate.pkl"}
    if set(artifacts) - allowed:
        raise ValueError("Model manifest contains unexpected artifacts")
    for name, expected in artifacts.items():
        artifact = cfg.out_dir / name
        if not artifact.is_file() or file_hash(artifact) != expected:
            raise ValueError(f"Model artifact {name} is missing or changed; regenerate it")
    return manifest


def register_fem(cfg, manifest=None) -> None:
    # The caller verifies the old artifacts before replacing an existing FEM file.
    manifest = verify_model(cfg) if manifest is None else manifest
    if manifest["input_signature"] != input_signature(cfg):
        raise ValueError("Model inputs changed during FEM import")
    manifest["artifacts"]["fem_surrogate.pkl"] = file_hash(cfg.out_dir / "fem_surrogate.pkl")
    _write(cfg.out_dir / "model_manifest.json", manifest)


def _design_signature(cfg, manifest) -> str:
    opt = cfg.section("optimize")
    return _digest({"model": manifest["input_signature"],
                    "calibration": manifest["artifacts"]["calibration.json"],
                    "design": {key: opt.get(key) for key in ("stack_id", "width_mm", "stages", "vars")}})


def write_fem_design(cfg) -> None:
    manifest = verify_model(cfg)
    folder = cfg.out_dir / "fem"
    _write(folder / "design_manifest.json", {
        "signature": _design_signature(cfg, manifest),
        "artifacts": {name: file_hash(folder / name) for name in ("fem_doe.csv", "fem_materials.json")}})


def verify_fem_design(cfg) -> None:
    manifest = verify_model(cfg)
    folder = cfg.out_dir / "fem"
    path = folder / "design_manifest.json"
    if not path.exists():
        raise ValueError("FEM design provenance is missing; run fem-export first")
    design = json.loads(path.read_text(encoding="utf-8"))
    if design.get("signature") != _design_signature(cfg, manifest):
        raise ValueError("FEM design does not match the current model/settings; export and solve a new design")
    artifacts = design.get("artifacts", {})
    if set(artifacts) != {"fem_doe.csv", "fem_materials.json"}:
        raise ValueError("FEM design manifest is incomplete")
    for name, expected in artifacts.items():
        path = folder / name
        if not path.is_file() or file_hash(path) != expected:
            raise ValueError(f"FEM design artifact {name} changed; export and solve a new design")


RESULT_FILES = {
    "validation": ("validation.json", "validation_predictions.csv"),
    "optimize": ("optimize.json", "optimize_prediction.csv", "optimize_history.csv"),
    "belt_map": ("belt_map.csv",),
}


def invalidate_result(cfg, section: str) -> None:
    """An unsuccessful rerun must not leave an older result looking current."""
    for name in (*RESULT_FILES[section], "report.md"):
        (cfg.out_dir / name).unlink(missing_ok=True)
    path = cfg.out_dir / (section + "_manifest.json")
    path.unlink(missing_ok=True)


def _result_signature(cfg, section: str) -> str:
    # Independent fold refits do not consume a full-data fit or an FEM surrogate.
    model = ({"input_signature": input_signature(cfg)}
             if section == "validation" and cfg.section(section).get("refit", True)
             else verify_model(cfg))
    return _digest({"model": model, "settings": cfg.section(section)})


def write_result(cfg, section: str) -> None:
    _write(cfg.out_dir / (section + "_manifest.json"), {
        "signature": _result_signature(cfg, section),
        "artifacts": {name: file_hash(cfg.out_dir / name) for name in RESULT_FILES[section]}})


def verify_results(cfg) -> None:
    for section, files in RESULT_FILES.items():
        if not any((cfg.out_dir / name).exists() for name in files):
            continue
        path = cfg.out_dir / (section + "_manifest.json")
        if not path.exists():
            raise ValueError(f"{section} result provenance is missing; rerun that command")
        result = json.loads(path.read_text(encoding="utf-8"))
        if result.get("signature") != _result_signature(cfg, section):
            raise ValueError(f"{section} settings/model changed; rerun that command before report")
        if set(result.get("artifacts", {})) != set(files):
            raise ValueError(f"{section} result manifest is incomplete")
        for name, expected in result["artifacts"].items():
            path = cfg.out_dir / name
            if not path.is_file() or file_hash(path) != expected:
                raise ValueError(f"{section} result {name} changed; rerun that command")
