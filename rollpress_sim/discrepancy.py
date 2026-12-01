"""Model discrepancy (Kennedy-O'Hagan style, modular) and the pure-data baseline.

For each observed output column y:
    y_obs(x) = rho * y_L0(x, theta_MAP) + delta(x) + noise
delta(x) is a Gaussian process on standardised features. Where records are dense delta absorbs the
systematic L0 error; away from the records its variance returns to the prior level, so predictions
outside the data domain can be flagged. GP standard deviations are conditional estimates;
they are not a validated uncertainty guarantee for extrapolation or the synthetic L0 physics.

mode = "discrepancy": rho = 1 (scale="none") or fitted (scale="fit")
mode = "baseline":    rho = 0, i.e. a GP on the inputs only (the data-only reference model)
"""
from __future__ import annotations

import math
import pickle
import warnings
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import chi2
from sklearn.exceptions import ConvergenceWarning
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel, WhiteKernel

from .data import obs_to_sim_key

def _fit_gp(X: np.ndarray, y: np.ndarray, seed: int = 0) -> GaussianProcessRegressor:
    d = X.shape[1]
    kernel = ConstantKernel(1.0, (1e-4, 1e3)) * RBF(np.ones(d), (1e-2, 1e3)) + WhiteKernel(0.1, (1e-6, 10.0))
    gp = GaussianProcessRegressor(kernel, normalize_y=True, n_restarts_optimizer=2, random_state=seed)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        gp.fit(X, y)
    return gp


def _prepare_features(X: np.ndarray):
    """Fit imputation and scaling using training rows only."""
    X = np.asarray(X, dtype=float)
    X = np.where(np.isfinite(X), X, np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        fill = np.nanmedian(X, axis=0)
    fill = np.where(np.isfinite(fill), fill, 0.0)
    clean = np.where(np.isfinite(X), X, fill)
    mu, sd = clean.mean(axis=0), clean.std(axis=0)
    keep = sd > 1e-12
    scaled = (clean[:, keep] - mu[keep]) / sd[keep]
    return (scaled if scaled.shape[1] else np.zeros((len(X), 1))), fill, mu, sd, keep


def _scale_factor(y, ys, fit):
    denom = float(ys @ ys)
    return float(ys @ y / denom) if fit and denom > 0 else 1.0


def _grouped_gain(X: np.ndarray, y: np.ndarray, groups: np.ndarray, seed: int = 0,
                  ys: np.ndarray | None = None, fit_scale: bool = False) -> dict | None:
    """Hold out complete groups, including imputation, scale and rho estimation.

    The L0 parameters themselves are fixed here; this is an internal correction
    gate, not a replacement for the outer training-only calibration in validate.
    """
    from sklearn.model_selection import GroupKFold
    ng = len(set(groups))
    if ng < 3:
        return None
    ys = np.zeros(len(y)) if ys is None else np.asarray(ys)
    e_gp, e_0 = [], []
    for tr, te in GroupKFold(min(5, ng)).split(X, y, groups):
        Xt, fill, mu, sd, keep = _prepare_features(X[tr])
        Xe = np.where(np.isfinite(X[te]), X[te], fill)
        Xe = (Xe[:, keep] - mu[keep]) / sd[keep]
        if not Xe.shape[1]:
            Xe = np.zeros((len(te), 1))
        rho = _scale_factor(y[tr], ys[tr], fit_scale)
        target_train = y[tr] - rho * ys[tr]
        target_test = y[te] - rho * ys[te]
        gp = _fit_gp(Xt, target_train, seed)
        e_gp.append(gp.predict(Xe) - target_test)
        e_0.append(-target_test)
    e_gp, e_0 = np.concatenate(e_gp), np.concatenate(e_0)
    return {"gp_rmse": float(np.sqrt(np.mean(e_gp**2))),
            "zero_rmse": float(np.sqrt(np.mean(e_0**2))), "n_groups": ng,
            "scope": "correction gate conditional on fitted L0; not independent validation"}


BASELINE_FEATURES = ["stage_index", "is_belt", "roll_diameter_mm", "line_load_set_N_mm", "gap_set_um",
                     "speed_m_min", "temp_C", "belt_pressure_MPa", "belt_time_s", "rec_thickness_in_um",
                     "hist_max_load", "hist_min_gap"]


def feature_matrix(frame: pd.DataFrame, names: list[str]) -> np.ndarray:
    cols = []
    for n in names:
        if n == "sim_log_dwell_s":
            v = np.log10(np.clip(frame.get("sim_dwell_s", pd.Series(np.nan, index=frame.index)).astype(float), 1e-6, None))
        elif n == "is_belt" and n not in frame and "stage_type" in frame:
            v = (frame["stage_type"].astype(str).str.lower() == "belt").astype(float)
        elif n in frame:
            v = pd.to_numeric(frame[n], errors="coerce")
        else:
            v = pd.Series(np.nan, index=frame.index)
        cols.append(np.asarray(v, dtype=float))
    return np.column_stack(cols) if cols else np.zeros((len(frame), 0))


@dataclass
class _OutputModel:
    column: str
    sim_key: str
    rho: float
    features: list[str]
    fill: np.ndarray
    mu: np.ndarray
    sd: np.ndarray
    gp: GaussianProcessRegressor
    prior_sd: float
    Xmean: np.ndarray
    Xcov_inv: np.ndarray
    d2_limit: float
    n: int
    keep: np.ndarray  # feature columns that vary in training
    active: bool = True  # False -> delta switched off (grouped CV showed no gain); sd = residual RMS
    box_lo: np.ndarray | None = None  # per-feature training range (standardised), widened by 10 %
    box_hi: np.ndarray | None = None
    resid_rms: float = 0.0
    cv: dict | None = None
    observed: np.ndarray | None = None
    fully_observed: np.ndarray | None = None


@dataclass
class Discrepancy:
    features: list[str]
    outputs: list[str]
    min_points: int = 15
    scale: str = "none"
    mode: str = "discrepancy"  # or "baseline"
    models: dict[str, _OutputModel] = field(default_factory=dict)
    skipped: dict[str, str] = field(default_factory=dict)
    residual_only: dict[str, dict] = field(default_factory=dict)  # obs columns without a GP: in-sample residual RMS

    def fit(self, frame: pd.DataFrame, seed: int = 0, groups: str | None = "lot_id") -> "Discrepancy":
        if self.mode not in {"discrepancy", "baseline"} or self.scale not in {"none", "fit"}:
            raise ValueError("unknown discrepancy mode or scale")
        if self.min_points < 2:
            raise ValueError("min_points must be at least 2")
        self.models, self.skipped, self.residual_only = {}, {}, {}
        for col in self.outputs:
            if col not in frame:
                self.skipped[col] = "column not in records"
                continue
            key = obs_to_sim_key(col)
            if key is None:
                self.skipped[col] = "unrecognised observation column"
                continue
            y = pd.to_numeric(frame[col], errors="coerce")
            if self.mode == "baseline":
                ys = pd.Series(0.0, index=frame.index)
                ok = np.isfinite(y)
            else:
                ys = frame.get(f"sim_{key}")
                if ys is None:
                    self.skipped[col] = "no simulated counterpart"
                    continue
                ys = pd.to_numeric(ys, errors="coerce")
                sim_ok = frame.get("sim_ok", pd.Series(True, index=frame.index)).fillna(False).astype(bool)
                ok = np.isfinite(y) & np.isfinite(ys) & sim_ok
            if ok.sum() < self.min_points:
                self.skipped[col] = f"only {int(ok.sum())} points (< {self.min_points})"
                continue
            X = feature_matrix(frame.loc[ok], self.features)
            Xfit, fill, mu, sd, keep = _prepare_features(X)
            d = int(keep.sum())
            Xs = Xfit if d else np.zeros((len(X), 0))
            rho = 0.0 if self.mode == "baseline" else _scale_factor(
                y[ok].to_numpy(), ys[ok].to_numpy(), self.scale == "fit")
            target = (y[ok] - rho * ys[ok]).to_numpy()
            gp = _fit_gp(Xfit, target, seed)
            y_std = float(gp._y_train_std) if np.ndim(gp._y_train_std) == 0 else float(np.ravel(gp._y_train_std)[0])
            prior_sd = math.sqrt(float(gp.kernel_.k1.k1.constant_value)) * y_std
            if d:
                C = np.cov(Xs.T) if d > 1 else np.array([[np.var(Xs)]])
                C = np.atleast_2d(C) + 0.05 * np.eye(d)  # ridge: standardised features
                Cinv = np.linalg.inv(C)
                Xmean = Xs.mean(axis=0)
            else:
                Cinv, Xmean = np.zeros((0, 0)), np.zeros(0)
            model = _OutputModel(col, key, rho, list(self.features), fill, mu, sd, gp, prior_sd,
                                 Xmean, Cinv, float(chi2.ppf(0.999, max(d, 1))), int(ok.sum()), keep)
            model.observed = np.isfinite(X).any(axis=0)
            model.fully_observed = np.isfinite(X).all(axis=0)
            model.resid_rms = float(np.sqrt(np.mean(target**2)))
            if d:
                lo_, hi_ = Xs.min(axis=0), Xs.max(axis=0)
                pad = 0.1 * (hi_ - lo_)
                model.box_lo, model.box_hi = lo_ - pad, hi_ + pad
            if self.mode == "discrepancy" and groups and groups in frame:
                model.cv = _grouped_gain(
                    X, y[ok].to_numpy(), frame.loc[ok, groups].astype(str).to_numpy(), seed,
                    ys=ys[ok].to_numpy(), fit_scale=self.scale == "fit")
                if model.cv is not None and model.cv["gp_rmse"] >= 0.98 * model.cv["zero_rmse"]:
                    model.active = False
            self.models[col] = model
        if self.mode == "discrepancy":
            self.residual_only = {}
            for col in frame.columns:
                key = obs_to_sim_key(col)
                if key is None or col in self.models or f"sim_{key}" not in frame:
                    continue
                r = pd.to_numeric(frame[col], errors="coerce") - pd.to_numeric(frame[f"sim_{key}"], errors="coerce")
                valid = np.isfinite(r)
                if "sim_ok" in frame:
                    valid &= frame["sim_ok"].fillna(False).astype(bool)
                r = r[valid]
                if len(r) >= 3:
                    self.residual_only[col] = {"key": key, "rms": float(np.sqrt(np.mean(r**2))), "n": int(len(r))}
        return self

    def predict(self, frame: pd.DataFrame, col: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """delta mean, delta sd (includes the GP white noise = measurement scatter) and an OOD flag."""
        m = self.models[col]
        X = feature_matrix(frame, m.features)
        if not len(frame):
            return np.zeros(0), np.zeros(0), np.zeros(0, dtype=bool)
        finite = np.isfinite(X)
        observed = getattr(m, "observed", None)
        fully_observed = getattr(m, "fully_observed", None)
        missing = np.any(~finite & fully_observed, axis=1) if fully_observed is not None else np.zeros(len(X), bool)
        newly_observed = np.any(finite & ~observed, axis=1) if observed is not None else np.zeros(len(X), bool)
        constant_changed = np.any(finite[:, ~m.keep] & ~np.isclose(
            X[:, ~m.keep], m.mu[~m.keep], rtol=1e-7, atol=1e-10), axis=1)
        X = np.where(finite, X, m.fill)
        Xs = (X[:, m.keep] - m.mu[m.keep]) / m.sd[m.keep]
        if m.Xcov_inv.size:
            dX = Xs - m.Xmean
            d2 = np.einsum("ij,jk,ik->i", dX, m.Xcov_inv, dX)
        else:
            d2 = np.zeros(len(frame))
        far = (d2 > m.d2_limit) | missing | newly_observed | constant_changed
        if m.box_lo is not None and Xs.shape[1]:
            far = far | np.any((Xs < m.box_lo) | (Xs > m.box_hi), axis=1)
        if not m.active:
            return np.zeros(len(frame)), np.full(len(frame), m.resid_rms), far
        if Xs.shape[1] == 0:
            Xs = np.zeros((len(frame), 1))
        mean, std = m.gp.predict(Xs, return_std=True)
        # latent (noise-free) part of the GP variance vs its prior level
        y_std = float(np.ravel(m.gp._y_train_std)[0])
        noise_var = float(m.gp.kernel_.k2.noise_level) * y_std**2
        latent = np.sqrt(np.clip(std**2 - noise_var, 0.0, None))
        ood = far | (latent > 0.9 * max(m.prior_sd, 1e-12))
        return mean, std, ood

    def summary(self) -> dict:
        out = {"mode": self.mode, "fitted": {}, "skipped": self.skipped, "residual_only": self.residual_only}
        for c, m in self.models.items():
            out["fitted"][c] = {"n": m.n, "rho": m.rho, "active": m.active, "resid_rms": m.resid_rms,
                                "grouped_cv": m.cv, "kernel": str(m.gp.kernel_), "prior_sd": m.prior_sd}
        return out

    def save(self, path: str | Path) -> None:
        with open(path, "wb") as f:
            pickle.dump(self, f)

    @staticmethod
    def load(path: str | Path) -> "Discrepancy":
        with open(path, "rb") as f:
            return pickle.load(f)
