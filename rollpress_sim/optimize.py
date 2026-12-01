"""Decision support on top of the hybrid model.

* optimize():  choose stage settings (roll loads/gaps, speeds, temperatures, belt pressure/time/temp)
               under chance constraints, e.g. P(D_se >= 0.93) >= 0.9 and P(elongation <= 1.2 %) >= 0.9.
* belt_map():  minimum belt pressure that reaches target densities after a fixed pre-roll, on a
               grid of belt time x temperature (the pressure-time-temperature trade that sets the
               belt specification), and whether the result is scenario A (belt densifies) or B.

Common random numbers (fixed parameter samples) keep the objective deterministic for the optimiser.
"""
from __future__ import annotations

import copy
import math

import numpy as np
import pandas as pd
from scipy.optimize import brentq, differential_evolution
from scipy.stats import norm

from .hybrid import HybridModel


def fill_stages(template: list[dict], values: dict[str, float]) -> list[dict]:
    out = []
    for s in template:
        d = {}
        for k, v in s.items():
            if isinstance(v, str) and v.startswith("var:"):
                name = v[4:]
                if name not in values:
                    raise KeyError(f"decision variable '{name}' has no bounds in [optimize.vars]")
                d[k] = float(values[name])
            else:
                d[k] = v
        out.append(d)
    return out


def _rows(pred: pd.DataFrame, stage) -> pd.DataFrame:
    if stage in (None, "all"):
        rows = pred
    elif stage in ("roll", "belt"):
        rows = pred[pred["stage_type"] == stage]
    else:
        try:
            i = int(stage)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Invalid stage selector: {stage}") from exc
        if isinstance(stage, bool) or float(stage) != i or i == 0 or not -len(pred) <= i <= len(pred):
            raise ValueError(f"Stage selector out of range: {stage}")
        rows = pred.iloc[[i - 1 if i > 0 else len(pred) + i]]
    if rows.empty:
        raise ValueError(f"Stage selector {stage!r} matches no stages")
    return rows


def constraint_report(pred: pd.DataFrame, constraints: list[dict], stages: list[dict]) -> list[dict]:
    rep = []
    for c in constraints:
        if c.get("rule") == "preroll_below_belt":
            belt = _rows(pred, "belt")
            b = belt.iloc[0]
            roll = pred[(pred["stage_type"] == "roll") & (pred["stage_index"] < b["stage_index"])]
            if roll.empty:
                raise ValueError("preroll_below_belt requires a roll before the first belt stage")
            pc_pre = float(roll["max_pc_MPa__mean"].iloc[-1])
            p_eq = float(b["peak_pressure_MPa__mean"]) * float(b["rate_factor__mean"])
            margin = float(c.get("margin", 1.0))
            if not math.isfinite(margin) or margin <= 0:
                raise ValueError("preroll_below_belt margin must be finite and positive")
            valid = math.isfinite(pc_pre) and math.isfinite(p_eq) and p_eq >= 0
            viol = (pc_pre - margin * p_eq) / max(p_eq, 1e-9) if valid else math.inf
            rep.append({"constraint": "preroll_below_belt", "value": pc_pre, "limit": margin * p_eq,
                        "violation": max(0.0, viol), "ok": valid and viol <= 0})
            continue
        if "rule" in c:
            raise ValueError(f"Unknown constraint rule: {c['rule']}")
        if ("ge" in c) == ("le" in c):
            raise ValueError("Each output constraint must specify exactly one of ge or le")
        key = c["output"]
        rows = _rows(pred, c.get("stage", -1))
        m = rows[f"{key}__mean"].to_numpy(dtype=float)
        sd = rows[f"{key}__sd"].to_numpy(dtype=float)
        confidence = c.get("confidence")
        if confidence is not None and not 0 < float(confidence) < 1:
            raise ValueError("confidence must lie strictly between zero and one")
        z = norm.ppf(float(confidence)) if confidence is not None else 0.0
        lim = float(c["ge"] if "ge" in c else c["le"])
        if not math.isfinite(lim):
            raise ValueError("Constraint limit must be finite")
        valid = np.isfinite(m).all() and np.isfinite(sd).all() and (sd >= 0).all()
        if "sim_ok" in rows:
            valid = valid and bool(rows["sim_ok"].fillna(False).all())
        val = m - z * sd if "ge" in c else m + z * sd
        worst = float(np.min(val) if "ge" in c else np.max(val)) if valid else math.nan
        viol = ((lim - worst) if "ge" in c else (worst - lim)) / max(abs(lim), 1e-9) if valid else math.inf
        rep.append({"constraint": f"{key} {'>=' if 'ge' in c else '<='} {lim} (stage {c.get('stage', -1)}, conf {confidence if confidence is not None else 'mean'})",
                    "value": worst, "limit": lim, "violation": float(max(0.0, viol)), "ok": bool(valid and viol <= 0),
                    "ood": bool(rows[f"{key}__ood"].fillna(True).any()) if f"{key}__ood" in rows else True})
    return rep


def _objective(pred: pd.DataFrame, values: dict, objective: list[dict]) -> float:
    total = 0.0
    for t in objective:
        w = float(t.get("weight", 1.0))
        sc = float(t.get("scale", 1.0))
        if not math.isfinite(w) or not math.isfinite(sc) or sc <= 0:
            raise ValueError("Objective weights must be finite and scale must be positive")
        if t.get("sense", "min") not in ("min", "max"):
            raise ValueError("Objective sense must be min or max")
        if "var" in t:
            v = values[t["var"]]
        else:
            v = float(_rows(pred, t.get("stage", -1))[f"{t['output']}__mean"].mean())
        if not math.isfinite(v):
            return math.inf
        total += w * v / sc * (-1.0 if t.get("sense", "min") == "max" else 1.0)
    return total


def optimize(cfg, hyb: HybridModel, verbose: bool = True) -> dict:
    o = cfg.section("optimize")
    names = list(o["vars"].keys())
    bounds = [tuple(map(float, o["vars"][n])) for n in names]
    if not bounds or any(len(b) != 2 or not all(map(math.isfinite, b)) or b[0] >= b[1] for b in bounds):
        raise ValueError("Optimization variables need finite increasing bounds")
    n_samples = int(o.get("n_samples", 16))
    template = o["stages"]
    constraints = o.get("constraints", [])
    objective = o.get("objective", [])
    history = []

    def f(x):
        values = dict(zip(names, x))
        stages = fill_stages(template, values)
        try:
            pred = hyb.predict_stages(o["stack_id"], float(o["width_mm"]), stages, n_samples=n_samples, seed=0)
        except (ValueError, RuntimeError, FloatingPointError) as exc:
            history.append({**values, "objective": math.inf, "penalty": math.inf, "error": str(exc)})
            return math.inf
        if pred.empty or not pred["sim_ok"].fillna(False).all():
            return math.inf
        pen = sum(r["violation"] + 10 * r["violation"] ** 2 for r in constraint_report(pred, constraints, stages))
        val = _objective(pred, values, objective) + 100.0 * pen
        history.append({**values, "objective": val, "penalty": pen})
        return val

    res = differential_evolution(f, bounds, maxiter=int(o.get("maxiter", 40)), popsize=int(o.get("popsize", 12)),
                                 seed=int(o.get("seed", 1)), polish=False, tol=1e-7, disp=verbose)
    best = dict(zip(names, map(float, res.x)))
    stages = fill_stages(template, best)
    pred = hyb.predict_stages(o["stack_id"], float(o["width_mm"]), stages, n_samples=int(o.get("n_samples_final", 64)), seed=7)
    rep = constraint_report(pred, constraints, stages)
    final_objective = _objective(pred, best, objective)
    feasible = not pred.empty and bool(pred["sim_ok"].fillna(False).all()) and math.isfinite(final_objective) and all(r["ok"] for r in rep)
    return {"best": best, "objective": final_objective, "search_penalized_objective": float(res.fun),
            "feasible": feasible, "requires_validation": True, "has_ood_constraints": any(r.get("ood", False) for r in rep),
            "optimizer_converged": bool(res.success), "optimizer_message": str(res.message),
            "constraints": rep, "stages": stages, "prediction": pred, "n_evaluations": int(res.nfev),
            "history": pd.DataFrame(history)}


def belt_map(cfg, hyb: HybridModel, verbose: bool = True) -> pd.DataFrame:
    b = cfg.section("belt_map")
    targets = b["targets"]
    confidence = float(b.get("confidence", 0.9))
    if not targets or not 0 < confidence < 1 or not all(math.isfinite(float(v)) for v in targets.values()):
        raise ValueError("Belt map needs finite targets and confidence strictly between zero and one")
    z = norm.ppf(confidence)
    n_samples = int(b.get("n_samples", 32))
    pre = b["preroll"]
    p_max = float(b.get("p_max", 3000.0))
    if not math.isfinite(p_max) or p_max <= 0:
        raise ValueError("Belt maximum pressure must be finite and positive")
    belt_mode = "isobaric"
    rows = []
    # state after pre-roll only
    pre_pred = hyb.predict_stages(b["stack_id"], float(b["width_mm"]), pre, n_samples=n_samples, seed=0)
    if pre_pred.empty or not pre_pred["sim_ok"].all():
        raise ValueError("Pre-roll simulation failed")
    last = pre_pred.iloc[-1]
    pre_state = {k: float(last[f"{k}__mean"]) for k in targets}
    pre_pc = float(last["max_pc_MPa__mean"])
    for t in b["times_s"]:
        for T in b["temps_C"]:
            def margin(p):
                stages = copy.deepcopy(pre) + [{"stage_type": "belt", "belt_mode": belt_mode, "belt_pressure_MPa": float(p),
                                                "belt_time_s": float(t), "temp_C": float(T)}]
                pr = hyb.predict_stages(b["stack_id"], float(b["width_mm"]), stages, n_samples=n_samples, seed=0).iloc[-1]
                vals = [float(pr[f"{k}__mean"]) - z * float(pr[f"{k}__sd"]) - v for k, v in targets.items()]
                if not bool(pr["sim_ok"]) or not all(map(math.isfinite, vals)):
                    raise ValueError("Belt map prediction is invalid; revise pressure bounds")
                return min(vals), pr

            m_lo, pr_lo = margin(0.0)
            m_hi, pr_hi = margin(p_max)
            if m_lo >= 0:
                p_req, status = 0.0, "targets met at zero belt pressure"
            elif m_hi < 0:
                p_req, status = math.nan, f"not reachable below {p_max:g} MPa"
            else:
                p_req = brentq(lambda p: margin(p)[0], 0.0, p_max, xtol=0.01)
                status = "ok"
            r_belt = float(pr_hi["rate_factor__mean"])
            peq = p_req * r_belt if math.isfinite(p_req) else math.nan
            scenario = ("unresolved: target not reached" if not math.isfinite(peq) else
                        "A: belt densifies (belt p_eq > pre-roll p_c)" if peq > pre_pc else
                        "B: pre-roll sets p_c; L0 predicts no additional permanent compaction")
            accepted = margin(p_req)[1] if math.isfinite(p_req) else pr_hi
            ood = any(bool(accepted.get(f"{k}__ood", True)) for k in targets)
            rows.append({"belt_time_s": t, "belt_temp_C": T, "p_required_MPa": p_req, "status": status, "ood": ood, "requires_validation": True,
                         "rate_factor": r_belt, "p_equivalent_MPa": peq, "preroll_max_pc_MPa": pre_pc,
                         "scenario": scenario, **{f"preroll_{k}": v for k, v in pre_state.items()}})
            if verbose:
                print(f"belt map t={t:g}s T={T:g}C -> p_req={p_req:.1f} MPa ({status})")
    return pd.DataFrame(rows)
