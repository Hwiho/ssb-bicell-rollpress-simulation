"""Bayesian calibration of the L0 parameters against historical records.

* MAP: weighted least squares (scipy.optimize.least_squares) of normalised data residuals
  (sim - obs)/sigma plus normalised prior residuals, in transformed coordinates (log for positive
  parameters).
* Posterior: Laplace (Gaussian at the MAP from J^T J) by default, or adaptive Metropolis MCMC.
* Identifiability: posterior/prior width ratio per parameter, strong correlations, and the
  stiff/sloppy directions of the data-only Fisher matrix. Parameters whose posterior stays at the
  prior width are NOT determined by the records -> they need a targeted experiment or a firm prior.

The model discrepancy is fitted afterwards (modular approach, see discrepancy.py).
"""
from __future__ import annotations

import json
import math
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

from .config import Config
from .data import Dataset, obs_to_sim_key
from .params import ParamSet
from .process import Options, simulate

FAIL_RESIDUAL = 30.0


# --------------------------------------------------------------------------------------------
# simulation over a dataset
# --------------------------------------------------------------------------------------------
def simulate_record(ds: Dataset, rec, params: ParamSet, opt: Options | None = None) -> list[dict] | None:
    try:
        return simulate(ds.stacks[rec.stack_id], rec.stages, params, rec.D_in_override, opt)
    except Exception:  # noqa: BLE001 - a failed specimen must not stop a calibration
        return None


def simulate_frame(ds: Dataset, params: ParamSet, opt: Options | None = None) -> pd.DataFrame:
    """Stage-level simulated outputs aligned with ds.frame (columns prefixed with sim_)."""
    rows = []
    for rec in ds.records:
        outs = simulate_record(ds, rec, params, opt)
        for i in range(len(rec.stages)):
            o = outs[i] if outs else {}
            rows.append({"record_id": rec.record_id, "stage_index": i + 1, "sim_ok": outs is not None,
                         **{f"sim_{k}": v for k, v in o.items() if isinstance(v, (int, float, bool, np.floating))}})
    sim = pd.DataFrame(rows)
    return ds.frame.merge(sim, on=["record_id", "stage_index"], how="left")


# --------------------------------------------------------------------------------------------
# residuals
# --------------------------------------------------------------------------------------------
@dataclass
class ObsItem:
    rec_idx: int
    stage: int  # 0-based
    sim_key: str
    value: float
    sigma: float
    column: str


def build_observations(cfg: Config, ds: Dataset) -> list[ObsItem]:
    items = []
    for ri, rec in enumerate(ds.records):
        for si, (_, row) in enumerate(rec.rows.iterrows()):
            for col in ds.obs_columns:
                v = row.get(col)
                if v is None or pd.isna(v):
                    continue
                key = obs_to_sim_key(col)
                if key is None:
                    continue
                value = float(v)
                sigma = float(cfg.noise_sigma(col, value))
                if not math.isfinite(value) or not math.isfinite(sigma) or sigma <= 0:
                    raise ValueError(f"{col}: observations must be finite and noise sigma must be finite and positive")
                items.append(ObsItem(ri, si, key, value, sigma, col))
    return items


_WORKER: dict = {}


def _init_worker(ds, obs_by_rec):
    _WORKER["ds"] = ds
    _WORKER["obs"] = obs_by_rec


def _residual_chunk(args, ds=None, obs_by_rec=None):
    values, base, rec_indices = args
    ds = _WORKER["ds"] if ds is None else ds
    obs_by_rec = _WORKER["obs"] if obs_by_rec is None else obs_by_rec
    params = base.with_values(values)
    out = []
    nfail = 0
    for ri in rec_indices:
        items = obs_by_rec.get(ri, [])
        if not items:
            continue
        sims = simulate_record(ds, ds.records[ri], params)
        if sims is None:
            nfail += 1
            out.extend([FAIL_RESIDUAL] * len(items))
            continue
        record_failed = False
        for it in items:
            try:
                s = sims[it.stage].get(it.sim_key, math.nan)
                r = (s - it.value) / it.sigma
                valid = math.isfinite(r)
            except (IndexError, AttributeError, TypeError, ValueError, OverflowError):
                valid = False
            if not valid:
                record_failed = True
            out.append(r if valid else FAIL_RESIDUAL)
        nfail += int(record_failed)
    return np.array(out, dtype=float), nfail


class Problem:
    def __init__(self, cfg: Config, ds: Dataset, params: ParamSet | None = None, n_jobs: int | None = None):
        self.cfg = cfg
        self.ds = ds
        self.base = params or cfg.params
        self.names = self.base.free_names
        for name in self.names:
            spec = self.base.specs[name]
            supported = (spec.prior == "lognormal" and spec.transform == "log") or (
                spec.prior != "lognormal" and spec.transform == "lin")
            if not supported:
                raise ValueError(
                    f"{name}: posterior requires lognormal prior with log transform, or "
                    "normal/uniform/none prior with linear transform; this combination needs "
                    "a transformed-density Jacobian not implemented by residual-based calibration")
        self.obs = build_observations(cfg, ds)
        if not self.obs:
            raise ValueError("the records contain no observation columns to calibrate against")
        self.obs_by_rec: dict[int, list[ObsItem]] = {}
        for it in self.obs:
            self.obs_by_rec.setdefault(it.rec_idx, []).append(it)
        self.n_jobs = int(n_jobs if n_jobs is not None else cfg.section("calibration").get("n_jobs", 1))
        if self.n_jobs < 1:
            raise ValueError("n_jobs must be a positive integer")
        self.pool = None
        rec_ids = sorted(self.obs_by_rec)
        k = max(1, self.n_jobs)
        self.chunks = [chunk.tolist() for chunk in np.array_split(rec_ids, k)]
        self.n_eval = 0
        self.last_fail = 0
        if self.n_jobs > 1:
            self.pool = ProcessPoolExecutor(self.n_jobs, initializer=_init_worker, initargs=(ds, self.obs_by_rec))
        else:
            _init_worker(ds, self.obs_by_rec)

    def close(self):
        if self.pool:
            self.pool.shutdown()
            self.pool = None

    def params_from_z(self, z) -> ParamSet:
        return self.base.set_z(np.asarray(z), self.names)

    def data_residuals(self, z) -> np.ndarray:
        values = self.params_from_z(z).values()
        tasks = [(values, self.base, ch) for ch in self.chunks]
        if self.pool:
            parts = list(self.pool.map(_residual_chunk, tasks))
        else:
            parts = [_residual_chunk(t, self.ds, self.obs_by_rec) for t in tasks]
        self.n_eval += 1
        self.last_fail = sum(p[1] for p in parts)
        return np.concatenate([p[0] for p in parts]) if parts else np.zeros(0)

    def residuals(self, z) -> np.ndarray:
        pr = self.params_from_z(z).prior_residuals(self.names)
        return np.concatenate([self.data_residuals(z), pr])

    def log_post(self, z) -> float:
        lo, hi = self.base.z_bounds(self.names)
        if not np.all(np.isfinite(z)) or np.any(z < lo) or np.any(z > hi):
            return -math.inf
        r = self.residuals(z)
        return -0.5 * float(r @ r)


# --------------------------------------------------------------------------------------------
# results
# --------------------------------------------------------------------------------------------
@dataclass
class CalibrationResult:
    names: list[str]
    z_map: np.ndarray
    cov_z: np.ndarray
    samples_z: np.ndarray
    base_values: dict[str, float]
    diagnostics: dict = field(default_factory=dict)
    identifiability: dict = field(default_factory=dict)

    def __post_init__(self):
        d = len(self.names)
        self.z_map = np.asarray(self.z_map, dtype=float)
        self.cov_z = np.asarray(self.cov_z, dtype=float)
        self.samples_z = np.asarray(self.samples_z, dtype=float)
        if not d:
            self.cov_z = self.cov_z.reshape(0, 0)
            if self.samples_z.size == 0:
                self.samples_z = np.zeros((max(len(self.samples_z), 1), 0))
        if self.z_map.shape != (d,) or self.cov_z.shape != (d, d):
            raise ValueError("calibration mean/covariance dimensions do not match parameter names")
        if self.samples_z.ndim != 2 or self.samples_z.shape[1] != d or not len(self.samples_z):
            raise ValueError("posterior samples must have shape (n_samples, n_parameters), n_samples >= 1")
        if not all(np.all(np.isfinite(a)) for a in (self.z_map, self.cov_z, self.samples_z)):
            raise ValueError("calibration arrays must be finite")
        if not np.allclose(self.cov_z, self.cov_z.T, atol=1e-12, rtol=1e-8):
            raise ValueError("posterior covariance must be symmetric")
        if d and np.linalg.eigvalsh(self.cov_z).min() < -1e-10 * max(1.0, np.linalg.norm(self.cov_z, ord=2)):
            raise ValueError("posterior covariance must be positive semidefinite")

    def params(self, base: ParamSet, z=None) -> ParamSet:
        return base.with_values(self.base_values).set_z(self.z_map if z is None else z, self.names)

    def sample_params(self, base: ParamSet, n: int | None = None, seed: int = 0) -> list[ParamSet]:
        S = self.samples_z
        if n is not None and (not isinstance(n, (int, np.integer)) or n < 1):
            raise ValueError("n must be a positive integer")
        if n is not None and n < len(S):
            idx = np.random.default_rng(seed).choice(len(S), n, replace=False)
            S = S[idx]
        return [self.params(base, z) for z in S]

    def to_json(self, base: ParamSet) -> dict:
        p = self.params(base)
        sd = np.sqrt(np.clip(np.diag(self.cov_z), 0, None))
        table = []
        for i, n in enumerate(self.names):
            s = base.specs[n]
            v = p.specs[n].value
            # Empirical posterior intervals respect parameter bounds and skew.
            lo_z, hi_z = np.quantile(self.samples_z[:, i], [0.025, 0.975])
            lo95, hi95 = s.from_z(lo_z), s.from_z(hi_z)
            table.append({"name": n, "map": v, "ci95": [lo95, hi95], "transform": s.transform, "unit": s.unit,
                          "prior": s.prior, "prior_mean": s.mean, "prior_sd": s.sd})
        return {"names": self.names, "z_map": self.z_map.tolist(), "cov_z": self.cov_z.tolist(),
                "samples_z": self.samples_z.tolist(), "base_values": self.base_values,
                "table": table, "diagnostics": self.diagnostics, "identifiability": self.identifiability}

    @staticmethod
    def from_json(d: dict) -> "CalibrationResult":
        return CalibrationResult(d["names"], np.array(d["z_map"]), np.array(d["cov_z"]), np.array(d["samples_z"]),
                                 d["base_values"], d.get("diagnostics", {}), d.get("identifiability", {}))

    def save(self, path: str | Path, base: ParamSet) -> None:
        Path(path).write_text(json.dumps(self.to_json(base), indent=2), encoding="utf-8")

    @staticmethod
    def load(path: str | Path) -> "CalibrationResult":
        return CalibrationResult.from_json(json.loads(Path(path).read_text(encoding="utf-8")))


def identifiability(problem: Problem, J: np.ndarray, cov_z: np.ndarray) -> dict:
    n_data = len(problem.obs)
    Jd = J[:n_data]
    names = problem.names
    sd_post = np.sqrt(np.clip(np.diag(cov_z), 0, None))
    rep = {"parameters": [], "strong_correlations": [], "sloppy_directions": []}
    for i, n in enumerate(names):
        psd = problem.base.specs[n].prior_sd_z()
        ratio = float(sd_post[i] / psd) if psd else None
        verdict = "determined_by_data"
        if ratio is not None and ratio > 0.7:
            verdict = "prior_dominated"
        elif ratio is not None and ratio > 0.4:
            verdict = "partly_determined"
        rep["parameters"].append({"name": n, "post_sd_z": float(sd_post[i]), "prior_sd_z": psd,
                                  "shrink_ratio": ratio, "verdict": verdict})
    with np.errstate(invalid="ignore", divide="ignore"):
        corr = cov_z / np.outer(sd_post, sd_post)
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            if np.isfinite(corr[i, j]) and abs(corr[i, j]) > 0.85:
                rep["strong_correlations"].append({"a": names[i], "b": names[j], "r": float(corr[i, j])})
    F = Jd.T @ Jd
    w, V = np.linalg.eigh(F)
    for k in range(min(3, len(w))):
        v = V[:, k]
        top = np.argsort(-np.abs(v))[:4]
        rep["sloppy_directions"].append({"eigenvalue": float(w[k]),
                                         "loadings": {names[t]: float(v[t]) for t in top}})
    rep["fisher_condition_number"] = float(w[-1] / max(w[0], 1e-300)) if len(w) else None
    return rep


def _adaptive_metropolis(problem: Problem, z0, cov0, steps: int, seed: int = 0, burn: float = 0.3):
    if steps < 3 or not 0 <= burn < 1 or steps - int(burn * steps) < 2:
        raise ValueError("MCMC needs at least two retained draws and burn in [0, 1)")
    rng = np.random.default_rng(seed)
    d = len(z0)
    sc = 2.38**2 / d
    cov = cov0 * sc + 1e-12 * np.eye(d)
    z = np.array(z0, float)
    lp = problem.log_post(z)
    chain = np.empty((steps, d))
    acc = 0
    for t in range(steps):
        prop = rng.multivariate_normal(z, cov)
        lpp = problem.log_post(prop)
        if math.log(rng.random()) < lpp - lp:
            z, lp = prop, lpp
            acc += 1
        chain[t] = z
        if t > 200 and t % 100 == 0:
            cov = np.cov(chain[t // 2:t].T) * sc + 1e-12 * np.eye(d)
    keep = chain[int(burn * steps):]
    return keep, acc / steps



def _bounded_gaussian_draws(mean, cov, lo, hi, n, rng):
    """Rejection sample the bounded Laplace approximation; never clip draws."""
    accepted, total, attempts = [], 0, 0
    budget = max(10000, n * 1000)
    while total < n and attempts < budget:
        size = min(max(64, (n - total) * 4), budget - attempts)
        proposal = rng.multivariate_normal(mean, cov, size=size, check_valid="raise")
        valid = proposal[np.all((proposal >= lo) & (proposal <= hi), axis=1)]
        accepted.append(valid)
        total += len(valid)
        attempts += size
    if total < n:
        raise ValueError("bounded Laplace sampling has low acceptance; use posterior='mcmc' or revise priors/bounds")
    return np.concatenate(accepted, axis=0)[:n]


def calibrate(cfg: Config, ds: Dataset, params: ParamSet | None = None, n_jobs: int | None = None,
              posterior: str | None = None, max_nfev: int | None = None, verbose: bool = True,
              seed: int = 0) -> CalibrationResult:
    cal = cfg.section("calibration")
    posterior = posterior or cal.get("posterior", "laplace")
    if posterior not in {"laplace", "mcmc"}:
        raise ValueError("posterior must be 'laplace' or 'mcmc'")
    max_nfev = int(cal.get("max_nfev", 60) if max_nfev is None else max_nfev)
    n_samples = int(cal.get("n_samples", 64))
    if n_samples < 1 or max_nfev < 1:
        raise ValueError("n_samples and max_nfev must be positive")
    base = params or cfg.params
    prob = Problem(cfg, ds, base, n_jobs)
    t0 = time.time()
    try:
        z0 = base.z_vector(prob.names)
        if not prob.names:
            rd = prob.data_residuals(z0)
            diag = {"posterior": "fixed", "success": prob.last_fail == 0,
                    "message": "all parameters fixed; no parameter uncertainty estimated",
                    "n_observations": len(prob.obs), "n_free": 0, "nfev": 0,
                    "chi2_per_obs": float(rd @ rd / len(rd)),
                    "failed_records_at_map": prob.last_fail, "seconds": time.time() - t0}
            result = CalibrationResult([], z0, np.zeros((0, 0)), np.zeros((1, 0)), base.values(), diag)
            result.identifiability = identifiability(prob, np.zeros((len(prob.obs), 0)), result.cov_z)
            return result
        lo, hi = base.z_bounds(prob.names)
        # scipy adjusts values on a bound; fixed-width epsilon can invert narrow intervals.
        z0 = np.clip(z0, lo, hi)
        res = least_squares(prob.residuals, z0, bounds=(lo, hi), x_scale="jac", max_nfev=max_nfev,
                            diff_step=1e-4, verbose=2 if verbose else 0)
        J = res.jac
        JTJ = J.T @ J
        if np.linalg.matrix_rank(JTJ) < len(prob.names):
            raise ValueError("posterior precision is rank deficient; fix unidentifiable parameters or supply proper priors")
        cov = np.linalg.inv(JTJ)
        cov = 0.5 * (cov + cov.T)
        rng = np.random.default_rng(seed)
        diag = {"posterior": posterior}
        if posterior == "mcmc":
            steps = int(cal.get("mcmc_steps", 3000))
            chain, acc = _adaptive_metropolis(prob, res.x, cov, steps, seed)
            idx = rng.choice(len(chain), min(n_samples, len(chain)), replace=False)
            samples = chain[idx]
            cov = np.atleast_2d(np.cov(chain, rowvar=False))
            diag["mcmc_acceptance"] = acc
            diag["mcmc_convergence"] = "not established: single adaptive chain; inspect traces/ESS before scientific use"
        else:
            samples = _bounded_gaussian_draws(res.x, cov, lo, hi, n_samples, rng)
            diag["laplace_sampling"] = "bounded rejection sampling; local Gaussian approximation"
        n_data = len(prob.obs)
        rd = prob.data_residuals(res.x)
        map_failures = prob.last_fail
        diag.update({
            "success": bool(res.success and map_failures == 0), "message": str(res.message), "nfev": int(res.nfev),
            "n_observations": n_data, "n_free": len(prob.names),
            "chi2_per_obs": float(rd @ rd / max(n_data, 1)),
            "failed_records_at_map": int(map_failures), "seconds": time.time() - t0,
        })
        by_col: dict[str, list[float]] = {}
        for it, r in zip(prob.obs, rd):
            by_col.setdefault(it.column, []).append(r)
        diag["normalised_rms_by_column"] = {c: float(np.sqrt(np.mean(np.square(v)))) for c, v in by_col.items()}
        result = CalibrationResult(prob.names, res.x, cov, samples, base.values(), diag)
        result.identifiability = identifiability(prob, J, cov)
        return result
    finally:
        prob.close()
