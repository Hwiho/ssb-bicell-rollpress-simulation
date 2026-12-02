"""Grouped cross-validation: L0 only vs L0 + discrepancy vs data-only baseline.

Folds are split by lot (or any record-level column), never by random rows: rows of one lot are
correlated, and random splits flatter every model.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from .calibrate import CalibrationResult, calibrate, simulate_frame
from .config import Config
from .data import Dataset, obs_to_sim_key
from .discrepancy import BASELINE_FEATURES, Discrepancy
from .hybrid import HybridModel


def _metrics(y, m, s=None) -> dict:
    y, m = np.asarray(y, dtype=float), np.asarray(m, dtype=float)
    if y.ndim != 1 or m.shape != y.shape:
        raise ValueError("metric inputs must be equally sized one-dimensional arrays")
    if s is not None:
        s = np.asarray(s, dtype=float)
        if s.shape != y.shape:
            raise ValueError("prediction standard deviations must match observations")
    observed = np.isfinite(y)
    ok = observed & np.isfinite(m)
    counts = {"n": int(ok.sum()), "n_observed": int(observed.sum()),
              "n_failed_predictions": int((observed & ~np.isfinite(m)).sum()),
              "complete": bool(observed.any() and np.all(np.isfinite(m[observed])))}
    if not ok.any():
        return counts
    e = m[ok] - y[ok]
    out = {**counts, "rmse": float(np.sqrt(np.mean(e**2))), "mae": float(np.mean(np.abs(e))),
           "bias": float(np.mean(e))}
    if s is not None:
        ss = s[ok]
        good = np.isfinite(ss) & (ss >= 0)
        out["n_intervals"] = int(good.sum())
        out["n_missing_intervals"] = int(observed.sum() - good.sum())
        if good.any():
            out["coverage90"] = float(np.mean(np.abs(e[good]) <= 1.645 * ss[good]))
    return out


def make_discrepancy(cfg: Config, mode: str = "discrepancy") -> Discrepancy:
    d = cfg.section("discrepancy")
    if mode == "baseline":
        return Discrepancy(BASELINE_FEATURES, d.get("outputs", []), int(d.get("min_points", 15)), "none", "baseline")
    return Discrepancy(d.get("features", []), d.get("outputs", []), int(d.get("min_points", 15)),
                       d.get("scale", "none"), "discrepancy")


def cross_validate(cfg: Config, ds: Dataset, calib_full: CalibrationResult | None = None, n_jobs: int | None = None,
                   verbose: bool = False) -> dict:
    v = cfg.section("validation")
    group_by = v.get("group_by", "lot_id")
    n_splits = int(v.get("n_splits", 5))
    refit = bool(v.get("refit", True))
    if n_splits < 2:
        raise ValueError("n_splits must be at least 2")
    if group_by not in ds.frame:
        raise ValueError(f"cross-validation group column '{group_by}' is missing")
    if ds.frame[group_by].isna().any():
        raise ValueError(f"cross-validation group column '{group_by}' contains missing values")
    if (ds.frame.groupby("record_id")[group_by].nunique(dropna=False) != 1).any():
        raise ValueError(f"'{group_by}' must be constant within a record")
    if not refit:
        warnings.warn("refit=False reuses full-data parameters: scores are conditional diagnostics, "
                      "not independent cross-validation", UserWarning)
    rec_frame = ds.frame.drop_duplicates("record_id")
    groups = rec_frame[group_by].astype(str).to_numpy()
    n_groups = len(set(groups))
    if n_groups < 2:
        raise ValueError(f"cross-validation needs at least 2 distinct '{group_by}' values")
    n_splits = min(n_splits, n_groups)
    rec_ids = rec_frame["record_id"].to_numpy()
    outputs = [c for c in cfg.section("discrepancy").get("outputs", []) if c in ds.obs_columns]
    preds = []
    for k, (tr, te) in enumerate(GroupKFold(n_splits).split(rec_ids, groups=groups)):
        ds_tr, ds_te = ds.subset(rec_ids[tr]), ds.subset(rec_ids[te])
        if refit:
            # Full-data MAP values contain held-out information, even as an optimizer start.
            start = cfg.params.copy()
            cal = calibrate(cfg, ds_tr, params=start, n_jobs=n_jobs, verbose=False,
                            max_nfev=int(v.get("refit_max_nfev", 15)))
        else:
            if calib_full is None:
                raise ValueError("refit = false needs a full-data calibration result")
            cal = calib_full
        if cal.diagnostics.get("success") is not True or cal.diagnostics.get("failed_records_at_map", 0):
            raise ValueError(f"cross-validation fold {k + 1}: calibration did not succeed "
                             "or contains failed MAP simulations; no validation score is reported")
        tr_sim = simulate_frame(ds_tr, cal.params(cfg.params))
        disc = make_discrepancy(cfg).fit(tr_sim, groups=group_by)
        base = make_discrepancy(cfg, "baseline").fit(ds_tr.frame, groups=None)
        hyb = HybridModel(cfg, cal, disc, ds.stacks)
        hp = hyb.predict(ds_te, n_samples=int(v.get("n_samples", 16)))
        te_frame = ds_te.frame.reset_index(drop=True)
        index_columns = ["record_id", "stage_index"]
        if hp.duplicated(index_columns).any():
            raise ValueError("hybrid predictions contain duplicate record/stage keys")
        expected = pd.MultiIndex.from_frame(te_frame[index_columns])
        keyed = hp.set_index(index_columns)
        if len(keyed) != len(expected) or not expected.isin(keyed.index).all():
            raise ValueError("hybrid predictions do not match the held-out record/stage keys")
        hp = keyed.reindex(expected).reset_index()
        for col in outputs:
            key = obs_to_sim_key(col)
            y = te_frame[col].to_numpy(dtype=float)
            sim_valid = hp["sim_ok"].fillna(False).astype(bool).to_numpy() if "sim_ok" in hp else np.ones(len(hp), bool)
            posterior_valid = sim_valid.copy()
            if f"{key}__n_valid" in hp and "posterior_draws" in hp:
                posterior_valid &= (hp[f"{key}__n_valid"].to_numpy() == hp["posterior_draws"].to_numpy())
            hp.loc[~sim_valid, f"{key}__L0"] = np.nan
            hp.loc[~posterior_valid, [f"{key}__mean", f"{key}__sd"]] = np.nan
            p = pd.DataFrame({"fold": k, "column": col, "record_id": te_frame["record_id"], "lot": te_frame[group_by],
                              "y": y, "l0": hp[f"{key}__L0"].to_numpy(), "hyb_m": hp[f"{key}__mean"].to_numpy(),
                              "hyb_s": hp[f"{key}__sd"].to_numpy(), "ood": hp[f"{key}__ood"].to_numpy()})
            if col in base.models:
                bm, bs, _ = base.predict(te_frame, col)
                p["base_m"], p["base_s"] = bm, bs
            else:
                p["base_m"], p["base_s"] = np.nan, np.nan
            preds.append(p)
        if verbose:
            print(f"fold {k + 1}/{n_splits} done (test groups: {sorted(set(groups[te]))})")
    P = pd.concat(preds, ignore_index=True) if preds else pd.DataFrame()
    table = {}
    for col, g in (P.groupby("column") if not P.empty else []):
        y = g["y"].to_numpy()
        table[col] = {
            "L0_only": _metrics(y, g["l0"].to_numpy()),
            "L0_plus_delta": _metrics(y, g["hyb_m"].to_numpy(), g["hyb_s"].to_numpy()),
            "data_only_baseline": _metrics(y, g["base_m"].to_numpy(), g["base_s"].to_numpy()),
            "ood_fraction_observed_rows": float(np.mean(g.loc[np.isfinite(y), "ood"].astype(bool))) if np.isfinite(y).any() else None,
        }
    return {"group_by": group_by, "n_splits": n_splits, "refit": refit,
            "independent_validation": refit,
            "validation_complete": bool(table) and all(
                item["L0_only"]["complete"] and item["L0_plus_delta"]["complete"] for item in table.values()),
            "validation_scope": "training-only grouped refits" if refit else "full-data-conditioned diagnostic",
            "metrics": table, "predictions": P}
