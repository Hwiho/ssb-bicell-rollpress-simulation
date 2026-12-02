"""Hybrid predictor: L0 with parameter uncertainty + learned discrepancy (+ optional FEM surrogate).

predict(...) returns, for every simulated output key k (e.g. thickness_out_um, D_se_t,
elong_md_cum, peak_pressure_MPa):
    k__L0        L0 at the MAP parameters
    k__mean      best estimate (L0 sample mean, plus delta where a discrepancy model exists)
    k__sd        total standard deviation (parameter spread, plus delta sd where available)
    k__ood       True when the discrepancy model flags the point as outside the records' domain
    k__src       "L0+delta", "L0+residual" (delta switched off, sd = residual RMS) or "L0 only"
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from .calibrate import CalibrationResult, simulate_record
from .config import Config
from .data import Dataset, dataset_from_frame
from .discrepancy import Discrepancy

SIM_KEYS_BASE = ["thickness_out_um", "line_load_N_mm", "H_min_um", "peak_pressure_MPa", "contact_in_mm",
                 "dwell_s", "rate_factor", "R_eff_mm", "elong_md_cum", "elong_td_cum", "max_pc_MPa", "HU_in"]


def frame_from_stages(stack_id: str, width_mm: float, stages: list[dict], record_id: str = "X",
                      lot_id: str = "new", extra: dict | None = None) -> pd.DataFrame:
    rows = []
    for i, s in enumerate(stages):
        r = {"record_id": record_id, "stage_index": i + 1, "stack_id": stack_id, "width_mm": width_mm, "lot_id": lot_id}
        r.update(s)
        if i == 0 and extra:
            r.update(extra)
        rows.append(r)
    return pd.DataFrame(rows)


class HybridModel:
    def __init__(self, cfg: Config, calib: CalibrationResult, disc: Discrepancy | None, stacks: dict, fem=None):
        self.cfg = cfg
        self.calib = calib
        self.disc = disc
        self.stacks = stacks
        self.fem = fem
        self.map_params = calib.params(cfg.params)
        self.delta_for_key = {}
        self.resid_for_key = {}
        if disc is not None:
            for col, m in disc.models.items():
                self.delta_for_key[m.sim_key] = col
            for col, r in getattr(disc, "residual_only", {}).items():
                self.resid_for_key[r["key"]] = r["rms"]
        self._sample_cache: dict = {}

    def _samples(self, n: int, seed: int):
        k = (n, seed)
        if k not in self._sample_cache:
            self._sample_cache[k] = self.calib.sample_params(self.cfg.params, n, seed)
        return self._sample_cache[k]

    def _keys(self, ds: Dataset) -> list[str]:
        keys = list(SIM_KEYS_BASE)
        for sid in {r.stack_id for r in ds.records}:
            for l in self.stacks[sid].layers:
                keys.append(f"h_{l.name}_um")
                if l.kind == "porous":
                    keys += [f"D_{l.name}", f"pc_{l.name}_MPa"]
        return list(dict.fromkeys(keys))

    def _run(self, ds: Dataset, params, keys, pos) -> tuple[dict, np.ndarray]:
        n = len(ds.frame)
        arr = {k: np.full(n, np.nan) for k in keys}
        ok = np.zeros(n, dtype=bool)
        for rec in ds.records:
            outs = simulate_record(ds, rec, params)
            if outs is None:
                continue
            for i, o in enumerate(outs):
                j = pos[(rec.record_id, i + 1)]
                ok[j] = True
                for k in keys:
                    v = o.get(k)
                    if isinstance(v, (int, float, np.floating)):
                        arr[k][j] = float(v)
        return arr, ok

    def predict(self, frame: pd.DataFrame | Dataset, n_samples: int | None = None, seed: int = 0,
                infer_from_thickness: bool | None = None) -> pd.DataFrame:
        if isinstance(frame, Dataset):
            ds = frame
        else:
            if infer_from_thickness is None:
                infer_from_thickness = bool(self.cfg.section("data").get("infer_D_in_from_thickness", False))
            ds = dataset_from_frame(frame, self.stacks, infer_from_thickness)
        if n_samples is None:
            n_samples = int(self.cfg.section("calibration").get("n_samples", 64))
        if not isinstance(n_samples, (int, np.integer)) or n_samples < 1:
            raise ValueError("n_samples must be a positive integer")
        keys = self._keys(ds)
        fr = ds.frame.reset_index(drop=True)
        if fr.duplicated(["record_id", "stage_index"]).any():
            raise ValueError("prediction rows must have unique record_id/stage_index keys")
        pos = {(r, int(s)): i for i, (r, s) in enumerate(zip(fr["record_id"], fr["stage_index"]))}
        base_arr, ok = self._run(ds, self.map_params, keys, pos)
        stack = {k: [] for k in keys}
        sampled_params = self._samples(n_samples, seed)
        for ps in sampled_params:
            a, _ = self._run(ds, ps, keys, pos)
            for k in keys:
                stack[k].append(a[k])
        base = fr.copy()
        for k in keys:
            base[f"sim_{k}"] = base_arr[k]
        base["sim_ok"] = ok
        cols = {"record_id": fr["record_id"], "stage_index": fr["stage_index"], "stage_type": fr["stage_type"]}
        for k in keys:
            A = np.vstack(stack[k])
            valid = np.isfinite(A).sum(axis=0)
            failed = (~ok) | ~np.isfinite(base_arr[k]) | (valid < len(sampled_params))
            A = np.where(np.isfinite(A), A, np.nan)
            with np.errstate(all="ignore"), warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                m = np.nanmean(A, axis=0)
                s = np.nanstd(A, axis=0)
            # Dropping failed draws conditions the posterior on solver success and can
            # hide the tail that violates a constraint. Keep the count, not a biased estimate.
            m[failed] = np.nan
            s[failed] = np.nan
            cols[f"{k}__n_valid"] = valid
            cols[f"{k}__L0"] = base_arr[k]
            col = self.delta_for_key.get(k)
            if col is not None:
                dm, dsd, ood = self.disc.predict(base, col)
                model = self.disc.models[col]
                cols[f"{k}__mean"] = model.rho * m + dm
                cols[f"{k}__sd"] = np.sqrt((model.rho * s) ** 2 + dsd**2)
                cols[f"{k}__ood"] = ood | failed
                cols[f"{k}__src"] = "L0+delta" if model.active else "L0+residual"
            elif k in self.resid_for_key:
                cols[f"{k}__mean"] = m
                cols[f"{k}__sd"] = np.sqrt(s**2 + self.resid_for_key[k] ** 2)
                cols[f"{k}__ood"] = failed.copy()
                cols[f"{k}__src"] = "L0+residual(in-sample)"
            else:
                cols[f"{k}__mean"] = m
                cols[f"{k}__sd"] = s
                cols[f"{k}__ood"] = failed.copy()
                cols[f"{k}__src"] = "L0 only (parameter spread)"
        out = pd.DataFrame(cols)
        out["sim_ok"] = ok
        out["posterior_draws"] = len(sampled_params)
        out["parameter_uncertainty_estimated"] = bool(self.calib.names and len(sampled_params) > 1)
        if self.fem is not None:
            out = self.fem.augment(out, base)
        return out

    def predict_stages(self, stack_id: str, width_mm: float, stages: list[dict], n_samples: int = 16,
                       seed: int = 0, extra: dict | None = None) -> pd.DataFrame:
        return self.predict(frame_from_stages(stack_id, width_mm, stages, extra=extra), n_samples=n_samples,
                            seed=seed, infer_from_thickness=False)
