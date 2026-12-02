"""Command line entry point:  python -m rollpress_sim <command> --config <file>

Commands
  prepress    prepress components, export their unloaded history and assemble a bicell
  synth       write synthetic test records (examples/data by default)
  audit       data checks that decide what the records can calibrate
  calibrate   MAP + posterior, identifiability, discrepancy model
  validate    grouped cross-validation vs data-only baseline
  predict     predictions for a CSV of new conditions (same columns as the records, no observations)
  belt-map    minimum belt pressure vs time and temperature after a fixed pre-roll
  optimize    chance-constrained choice of stage settings
  fem-export  FEM design of experiments + material tables
  fem-import  fit a surrogate to FEM results and attach it to the model
  report      write out/report.md
  all         audit -> calibrate -> validate -> belt-map -> optimize -> report
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from .calibrate import CalibrationResult, calibrate, simulate_frame
from .config import load_config
from .data import audit, load_dataset, read_records_csv
from .artifacts import (write_manifest, verify_model, register_fem, write_fem_design, verify_fem_design,
                        invalidate_result, write_result, verify_results)
from .discrepancy import Discrepancy
from .hybrid import HybridModel
from .report import write_report
from .validate import cross_validate, make_discrepancy


def _json_default(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.bool_,)):
        return bool(o)
    return str(o)


def _json_safe(value):
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [_json_safe(v) for v in value]
    if isinstance(value, np.generic):
        return _json_safe(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def _dump(path: Path, obj) -> None:
    path.write_text(json.dumps(_json_safe(obj), indent=2, ensure_ascii=False,
                               default=_json_default, allow_nan=False), encoding="utf-8")


def _dataset(cfg):
    d = cfg.section("data")
    return load_dataset(cfg.resolve(d["records"]), cfg.resolve(d["stacks"]), bool(d.get("infer_D_in_from_thickness", False)))


def _model(cfg, ds=None):
    out = cfg.out_dir
    manifest = verify_model(cfg)
    cal = CalibrationResult.load(out / "calibration.json")
    if cal.diagnostics.get("success") is not True or cal.diagnostics.get("failed_records_at_map", 0):
        raise ValueError("Calibration did not converge successfully; run calibrate again")
    disc = Discrepancy.load(out / "discrepancy.pkl") if (out / "discrepancy.pkl").exists() else None
    fem = None
    if "fem_surrogate.pkl" in manifest["artifacts"]:
        from .fem_bridge import FemSurrogate
        fem = FemSurrogate.load(out / "fem_surrogate.pkl")
    stacks = ds.stacks if ds is not None else _dataset(cfg).stacks
    return HybridModel(cfg, cal, disc, stacks, fem)


def cmd_prepress(a):
    from .prepress import run_prepress
    cfg = load_config(a.config)
    result = run_prepress(cfg)
    summary = {name: item["prepress_summary"] for name, item in result["components"].items()}
    if "assembly" in result:
        summary["bicell"] = {"inlet_thickness_um": result["assembly"]["inlet"]["HU"],
                             "outlet_thickness_um": result["assembly"]["outlet"]["HU"],
                             "elong_md_from_assembly": result["assembly"]["outlet"]["elong_md_cum"],
                             "elong_td_from_assembly": result["assembly"]["outlet"]["elong_td_cum"]}
    print(json.dumps(summary, indent=2, ensure_ascii=False, default=_json_default))
    print(f"wrote {cfg.out_dir / 'prepress_result.json'}")


def cmd_synth(a):
    from .synthetic import make_synthetic
    info = make_synthetic(a.out, n_records=a.n, seed=a.seed)
    print(json.dumps(info, indent=2))


def cmd_audit(a):
    cfg = load_config(a.config)
    ds = _dataset(cfg)
    sim = simulate_frame(ds.subset([r.record_id for r in ds.records]), cfg.params)
    inlet = sim[sim["stage_index"] == 1].set_index("record_id")["sim_HU_in"].to_dict()
    rep = audit(ds, inlet)
    _dump(cfg.out_dir / "audit.json", rep)
    print(json.dumps(rep, indent=2, ensure_ascii=False, default=_json_default))


def cmd_calibrate(a):
    cfg = load_config(a.config)
    ds = _dataset(cfg)
    out = cfg.out_dir
    write_manifest(cfg, "calibrating")
    # Derived summaries belong to the previous fit; do not mix them into a new report.
    for name in ("calibration_failed.json", "validation.json", "validation_predictions.csv", "optimize.json",
                 "optimize_prediction.csv", "optimize_history.csv", "belt_map.csv", "report.md"):
        (out / name).unlink(missing_ok=True)
    try:
        res = calibrate(cfg, ds, n_jobs=a.n_jobs, posterior=a.posterior,
                        max_nfev=a.max_nfev, verbose=not a.quiet)
        if res.diagnostics.get("success") is not True or res.diagnostics.get("failed_records_at_map", 0):
            res.save(out / "calibration_failed.json", cfg.params)
            raise ValueError("Calibration failed: " + str(res.diagnostics.get("message", "invalid MAP simulation")))
        res.save(out / "calibration.json", cfg.params)
        sim = simulate_frame(ds, res.params(cfg.params))
        sim.to_csv(out / "sim_at_map.csv", index=False)
        group_by = cfg.section("validation").get("group_by", "lot_id")
        disc = make_discrepancy(cfg).fit(sim, groups=group_by)
        disc.save(out / "discrepancy.pkl")
        _dump(out / "discrepancy_summary.json", disc.summary())
        write_manifest(cfg, "ready", ("calibration.json", "discrepancy.pkl"))
        (out / "calibration_failed.json").unlink(missing_ok=True)
    except Exception as exc:
        write_manifest(cfg, "failed", error=exc)
        raise
    print(json.dumps(res.diagnostics, indent=2, default=_json_default))
    for p in res.identifiability["parameters"]:
        print(f"  {p['name']:28s} shrink={p['shrink_ratio'] if p['shrink_ratio'] is None else round(p['shrink_ratio'], 3)}  {p['verdict']}")


def cmd_validate(a):
    cfg = load_config(a.config)
    invalidate_result(cfg, "validation")
    ds = _dataset(cfg)
    out = cfg.out_dir
    cal = None if cfg.section("validation").get("refit", True) else _model(cfg, ds).calib
    cv = cross_validate(cfg, ds, cal, n_jobs=a.n_jobs, verbose=True)
    cv["predictions"].to_csv(out / "validation_predictions.csv", index=False)
    _dump(out / "validation.json", {k: v for k, v in cv.items() if k != "predictions"})
    write_result(cfg, "validation")
    print(json.dumps(cv["metrics"], indent=2, default=_json_default))


def cmd_predict(a):
    cfg = load_config(a.config)
    hyb = _model(cfg)
    frame = read_records_csv(a.conditions)
    pred = hyb.predict(frame, n_samples=a.n_samples)
    path = cfg.out_dir / (a.output or "predictions.csv")
    pred.to_csv(path, index=False)
    print(f"wrote {path}")


def cmd_belt_map(a):
    from .optimize import belt_map
    cfg = load_config(a.config)
    invalidate_result(cfg, "belt_map")
    hyb = _model(cfg)
    bm = belt_map(cfg, hyb)
    bm.to_csv(cfg.out_dir / "belt_map.csv", index=False)
    write_result(cfg, "belt_map")
    print(bm.to_string(index=False))


def cmd_optimize(a):
    from .optimize import optimize
    cfg = load_config(a.config)
    invalidate_result(cfg, "optimize")
    hyb = _model(cfg)
    res = optimize(cfg, hyb, verbose=not a.quiet)
    out = cfg.out_dir
    res["prediction"].to_csv(out / "optimize_prediction.csv", index=False)
    res["history"].to_csv(out / "optimize_history.csv", index=False)
    _dump(out / "optimize.json", {k: v for k, v in res.items() if k not in ("prediction", "history")})
    write_result(cfg, "optimize")
    print(json.dumps({k: res[k] for k in ("best", "objective", "feasible", "constraints")}, indent=2, default=_json_default))


def cmd_fem_export(a):
    from .fem_bridge import export_doe
    cfg = load_config(a.config)
    hyb = _model(cfg)
    result = export_doe(cfg, hyb, cfg.out_dir / "fem", n_runs=a.n)
    write_fem_design(cfg)
    print(json.dumps(result, indent=2))


def cmd_fem_import(a):
    from .fem_bridge import FemSurrogate
    cfg = load_config(a.config)
    hyb = _model(cfg)
    verify_fem_design(cfg)
    doe = pd.read_csv(cfg.out_dir / "fem" / "fem_doe.csv")
    res = pd.read_csv(a.results)
    s = FemSurrogate().fit(cfg, hyb, doe, res)
    manifest = verify_model(cfg)
    s.save(cfg.out_dir / "fem_surrogate.pkl")
    register_fem(cfg, manifest)
    print(f"FEM surrogate outputs: {list(s.models)}")


def cmd_report(a):
    cfg = load_config(a.config)
    path = cfg.out_dir / "model_manifest.json"
    if path.exists() and json.loads(path.read_text(encoding="utf-8")).get("status") != "ready":
        # The report will show the failed/incomplete run without using older artifacts.
        print(f"wrote {write_report(cfg.out_dir)}")
        return
    verify_model(cfg)
    verify_results(cfg)
    print(f"wrote {write_report(cfg.out_dir)}")


def cmd_all(a):
    cmd_audit(a)
    cmd_calibrate(a)
    cmd_validate(a)
    cfg = load_config(a.config)
    if cfg.section("belt_map"):
        cmd_belt_map(a)
    if cfg.section("optimize"):
        cmd_optimize(a)
    cmd_report(a)


def main(argv=None):
    p = argparse.ArgumentParser(prog="rollpress_sim", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    def add(name, fn, config=True):
        s = sub.add_parser(name)
        if config:
            s.add_argument("--config", required=True)
        s.add_argument("--n-jobs", type=int, default=None)
        s.add_argument("--quiet", action="store_true")
        s.add_argument("--posterior", default=None, choices=[None, "laplace", "mcmc"])
        s.add_argument("--max-nfev", type=int, default=None)
        s.set_defaults(fn=fn)
        return s

    s = add("synth", cmd_synth, config=False)
    s.add_argument("--out", default="examples/data")
    s.add_argument("--n", type=int, default=72)
    s.add_argument("--seed", type=int, default=0)
    add("prepress", cmd_prepress)
    add("audit", cmd_audit)
    add("calibrate", cmd_calibrate)
    add("validate", cmd_validate)
    s = add("predict", cmd_predict)
    s.add_argument("--conditions", required=True)
    s.add_argument("--output", default=None)
    s.add_argument("--n-samples", type=int, default=None)
    add("belt-map", cmd_belt_map)
    add("optimize", cmd_optimize)
    s = add("fem-export", cmd_fem_export)
    s.add_argument("--n", type=int, default=20)
    s = add("fem-import", cmd_fem_import)
    s.add_argument("--results", required=True)
    add("report", cmd_report)
    add("all", cmd_all)
    a = p.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main(sys.argv[1:])
