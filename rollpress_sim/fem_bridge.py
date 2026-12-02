"""Bridge to an external FEM (Abaqus, COMSOL, Kratos ...) run on the cloud.

export_doe()  writes a Latin-hypercube design over the optimisation variables, the L0 prediction for
              every run (peak pressure, contact length, dwell, layer densities) and a per-layer
              material table derived from the calibrated L0 (Heckel compaction curve as a hardening
              table, elastic modulus law). The FEM team uses these as consistent starting inputs.
import_fem()  reads FEM results and fits a surrogate per FEM output:
              * outputs that L0 also predicts (same key):  fem = rho * L0 + delta(x)   (AR1 co-kriging)
              * FEM-only outputs (edge density, Ni strain, interface shear ...): GP on the features
              The surrogate is attached to the HybridModel so FEM outputs can be used as constraints
              (output name "fem_<column>").

Sign/definition caveat for the hardening table: p is the through-thickness (K0) stress of a confined
compaction, not the hydrostatic stress p_b of a Drucker-Prager cap. Converting needs the lateral
stress ratio (instrumented die) or the cap shape; do not paste it into *CAP HARDENING unchanged.
"""
from __future__ import annotations

import json
import math
import pickle
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import qmc

from .discrepancy import _fit_gp, feature_matrix
from .hybrid import HybridModel
from .optimize import fill_stages

FEM_FEATURES = ["stage_index", "is_belt", "roll_diameter_mm", "speed_m_min", "temp_C", "belt_time_s",
                "sim_peak_pressure_MPa", "sim_log_dwell_s", "sim_HU_in"]


def material_table(cfg, hyb: HybridModel, stack_id: str, n_points: int = 25, p_max: float = 2000.0) -> dict:
    if n_points < 2 or not math.isfinite(p_max) or p_max <= 0:
        raise ValueError("material table needs at least two points and a finite positive p_max")
    ps = hyb.map_params
    spec = hyb.stacks[stack_id]
    out = {"stack_id": stack_id, "layers": []}
    for l in spec.layers:
        if l.kind == "foil":
            out["layers"].append({"name": l.name, "kind": "foil", "material": l.material, "thickness_um": l.thickness_um,
                                  "constrained_modulus_MPa": ps.foil_modulus(l.material),
                                  "note": "L0 treats foils as non-porous with finite elastic thickness compliance; give the FEM a measured tensile/hardening law"})
            continue
        m = ps.material(l.material)
        pc_in = m["pc_in"] if l.pc_in_MPa is None else l.pc_in_MPa
        if p_max <= pc_in:
            raise ValueError(f"p_max must exceed initial preconsolidation pressure of {l.name}")
        log_porosity = l.log_porosity_in if l.log_porosity_in is not None else math.log1p(-l.D_in)
        log_om_Da = log_porosity + m["K"] * pc_in
        p = np.linspace(pc_in, p_max, n_points)
        # Use the same stable inlet-anchored density law as StackState.
        D = -np.expm1(log_porosity - m["K"] * (p - pc_in))
        out["layers"].append({
            "name": l.name, "kind": "porous", "material": l.material, "D_in_nominal": l.D_in,
            "K_per_MPa": m["K"], "pc_in_MPa": pc_in, "D_a": 1 - math.exp(log_om_Da) if log_om_Da < 700 else None,
            "M_dense_MPa": m["M_dense"], "n_el": m["n_el"],
            "hardening_table_K0": {"axial_stress_MPa": p.tolist(), "relative_density": D.tolist(),
                                   "volumetric_plastic_strain_compaction_positive": (np.log(D) - np.log(D[0])).tolist()},
        })
    g = ps.glob()
    out["rate_law"] = {"form": "p_eq = p * (t_eff/t_ref)^alpha, t_eff = t*exp(Q/R*(1/T_ref - 1/T))",
                       "alpha": g["alpha"], "Q_kJ_mol": g["Q"], "t_ref_s": g["t_ref"], "T_ref_C": g["T_ref"]}
    return out


def export_doe(cfg, hyb: HybridModel, out_dir: str | Path, n_runs: int = 20, seed: int = 0) -> dict:
    if isinstance(n_runs, bool) or int(n_runs) != n_runs or n_runs < 1:
        raise ValueError("n_runs must be a positive integer")
    o = cfg.section("optimize")
    names = list(o["vars"].keys())
    lo = np.array([o["vars"][n][0] for n in names], float)
    hi = np.array([o["vars"][n][1] for n in names], float)
    X = qmc.scale(qmc.LatinHypercube(d=len(names), seed=seed).random(n_runs), lo, hi)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for i, x in enumerate(X):
        vals = dict(zip(names, x))
        stages = fill_stages(o["stages"], vals)
        pred = hyb.predict_stages(o["stack_id"], float(o["width_mm"]), stages, n_samples=8)
        if not pred["sim_ok"].all():
            raise ValueError(f"FEM design run {i + 1} failed L0 simulation; revise the design bounds")
        for j, s in enumerate(stages):
            r = {"run_id": f"F{i + 1:03d}", "stage_index": j + 1, "stack_id": o["stack_id"], "width_mm": float(o["width_mm"]), **{f"var_{k}": v for k, v in vals.items()}, **s}
            p = pred.iloc[j]
            for k in ["peak_pressure_MPa", "contact_in_mm", "dwell_s", "line_load_N_mm", "H_min_um",
                      "thickness_out_um", "elong_md_cum", "R_eff_mm", "rate_factor"]:
                r[f"L0_{k}"] = float(p[f"{k}__L0"])
            for l in hyb.stacks[o["stack_id"]].porous_names:
                r[f"L0_D_{l}"] = float(p[f"D_{l}__L0"])
            rows.append(r)
    doe = pd.DataFrame(rows)
    doe.to_csv(out / "fem_doe.csv", index=False)
    (out / "fem_materials.json").write_text(json.dumps(material_table(cfg, hyb, o["stack_id"]), indent=2), encoding="utf-8")
    template = pd.DataFrame({"run_id": doe["run_id"], "stage_index": doe["stage_index"]})
    template["fem_<output_name>"] = np.nan
    template.to_csv(out / "fem_results_TEMPLATE.csv", index=False)
    return {"doe": str(out / "fem_doe.csv"), "materials": str(out / "fem_materials.json"), "n_runs": n_runs}


class FemSurrogate:
    def __init__(self):
        self.models: dict[str, dict] = {}

    def fit(self, cfg, hyb: HybridModel, doe: pd.DataFrame, results: pd.DataFrame) -> "FemSurrogate":
        o = cfg.section("optimize")
        keys = ["run_id", "stage_index"]
        self.models = {}
        for label, frame in [("design", doe), ("results", results)]:
            if not set(keys).issubset(frame.columns) or frame.empty:
                raise ValueError(f"FEM {label} must contain non-empty run_id/stage_index keys")
            if frame[keys].isna().any().any() or frame.duplicated(keys).any():
                raise ValueError(f"FEM {label} contains missing or duplicate run/stage keys")
        unknown = results[keys].merge(doe[keys], on=keys, how="left", indicator=True)
        if (unknown["_merge"] != "both").any():
            raise ValueError("FEM results contain run/stage keys not present in the design")
        fem_cols = [c for c in results.columns if c.startswith("fem_") and "<" not in c]
        if not fem_cols:
            raise ValueError("Fill the FEM result template with named fem_<output> columns first")
        for col in fem_cols:
            vals = pd.to_numeric(results[col], errors="raise")
            if np.isinf(vals).any():
                raise ValueError(f"FEM output {col} contains infinite values")
        # Always simulate the COMPLETE design history, even for final-stage-only results.
        # Result rows may be partial and shuffled, so all joins use explicit one-to-one keys.
        feats = []
        for rid, g in doe.groupby("run_id", sort=False):
            g = g.sort_values("stage_index").reset_index(drop=True)
            if g["stage_index"].tolist() != list(range(1, len(o["stages"]) + 1)):
                raise ValueError(f"FEM design {rid} must contain the complete consecutive stage history")
            stages = [{k: row[k] for k in o["stages"][j]} for j, (_, row) in enumerate(g.iterrows())]
            if "stack_id" in g and (g["stack_id"] != o["stack_id"]).any():
                raise ValueError("FEM design stack_id differs from the configured stack")
            if "width_mm" in g and not np.allclose(g["width_mm"], float(o["width_mm"])):
                raise ValueError("FEM design width differs from the configured width")
            pred = hyb.predict_stages(o["stack_id"], float(o["width_mm"]), stages, n_samples=4)
            if not pred["sim_ok"].all():
                raise ValueError(f"FEM design {rid} failed L0 simulation")
            f = g.copy()
            f["is_belt"] = (pred["stage_type"].to_numpy() == "belt").astype(float)
            for col in pred:
                if col.endswith("__L0"):
                    f[f"sim_{col[:-4]}"] = pred[col].to_numpy()
            feats.append(f)
        F = pd.concat(feats, ignore_index=True).merge(
            results[keys + fem_cols], on=keys, how="inner", validate="one_to_one")
        for col in fem_cols:
            key = col[len("fem_"):]
            y_all = pd.to_numeric(F[col], errors="raise").to_numpy(float)
            ok = np.isfinite(y_all)
            if ok.sum() < 5:
                continue
            X = feature_matrix(F.loc[ok], FEM_FEATURES)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                fill = np.nanmedian(np.where(np.isfinite(X), X, np.nan), axis=0)
            fill = np.where(np.isfinite(fill), fill, 0.0)
            observed = np.isfinite(X).any(axis=0)
            X = np.where(np.isfinite(X), X, fill)
            mu, sd = X.mean(0), X.std(0)
            keep = sd > 1e-12
            Xs = (X[:, keep] - mu[keep]) / sd[keep] if keep.any() else np.zeros((len(X), 1))
            y = y_all[ok]
            rho = 0.0
            if f"sim_{key}" in F:
                a = F.loc[ok, f"sim_{key}"].to_numpy(float)
                if not np.isfinite(a).all():
                    raise ValueError(f"Non-finite L0 counterpart for {col}")
                rho = float(a @ y / (a @ a)) if a @ a > 0 else 0.0
                y = y - rho * a
            self.models[col] = {"key": key, "rho": rho, "fill": fill, "mu": mu, "sd": sd, "keep": keep,
                                "observed": observed, "lo": X.min(0), "hi": X.max(0), "gp": _fit_gp(Xs, y)}
        if not self.models:
            raise ValueError("Each FEM surrogate needs at least five finite result rows")
        return self

    def augment(self, out: pd.DataFrame, base: pd.DataFrame) -> pd.DataFrame:
        out = out.copy()
        for col, m in self.models.items():
            X = feature_matrix(base, FEM_FEATURES)
            missing = ~np.isfinite(X)
            X = np.where(~missing, X, m["fill"])
            Xs = (X[:, m["keep"]] - m["mu"][m["keep"]]) / m["sd"][m["keep"]] if m["keep"].any() else np.zeros((len(X), 1))
            mean, sd = m["gp"].predict(Xs, return_std=True)
            if m["rho"]:
                mean = mean + m["rho"] * base[f"sim_{m['key']}"].to_numpy(float)
            # Constant training inputs also define the domain; never mark every query in-domain.
            if "lo" in m:
                pad = 0.1 * (m["hi"] - m["lo"]) + 1e-9
                outside = (X < m["lo"] - pad) | (X > m["hi"] + pad) | missing
                ood = (outside & m["observed"]).any(axis=1)
                ood |= ((~missing) & ~m["observed"]).any(axis=1)
            else:
                ood = np.ones(len(X), dtype=bool)  # legacy pickle without domain metadata
            ood |= ~np.isfinite(mean) | ~np.isfinite(sd)
            out[f"{col}__mean"] = mean
            out[f"{col}__sd"] = sd
            out[f"{col}__ood"] = ood
            out[f"{col}__src"] = "FEM surrogate (GP uncertainty only; validation required)"
        return out

    def save(self, path):
        with open(path, "wb") as f:
            pickle.dump(self, f)

    @staticmethod
    def load(path):
        with open(path, "rb") as f:
            return pickle.load(f)
