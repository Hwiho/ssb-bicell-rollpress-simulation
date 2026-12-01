"""L0 process model: roll nips and belt stages acting on a StackState.

Roll nip (per unit width, plane strain, quasi-static, friction and shear ignored)
---------------------------------------------------------------------------------
* Gap profile between two equal rolls of (flattened) radius R':  h(x) = H_min + x^2 / R'
* Entry side (x < 0): loading. The pressure at each x is the pressure that holds the stack at h(x)
  on its monotone loading compliance curve. Contact starts where h(x) equals the incoming unloaded
  thickness.
* Exit side (x > 0): elastic unloading with the plastic state frozen at the peak; contact ends where
  the stack has recovered its unloaded thickness. The exit force integral has a closed form.
* Roll flattening: Hitchcock  R' = R * (1 + C * F' / dh),  C = 16 (1 - nu^2) / (pi E)
* Mill stretch (gap control): gauge-meter equation  H_min = S_set + S_offset + F' * w / M_mill
* Rate/time/temperature: the plastic state responds to p_eq = r * p with
  r = (t_eff / t_ref)^alpha,  t_eff = t * exp(Q/R_gas * (1/T_ref - 1/T)) (isotache-type equivalence).
  t is the loading time on the entry arc, l_in / v.

Belt stage
----------
* isobaric: constant pressure p for time t at temperature T.
* isochoric: constant loaded gap; the pressure follows from the compliance at the belt rate factor.

Everything here is an explicit simplification. The FEM is the place to resolve shear, friction,
elongation partition, edges and foil plasticity.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, fields
from typing import Callable

import numpy as np
from scipy.optimize import brentq

from .params import ParamSet
from .stack import Compliance, StackSpec, StackState, default_pressure_grid

R_GAS = 8.314462618e-3  # kJ/(mol K)
_GL_X, _GL_W = np.polynomial.legendre.leggauss(24)
_S = 0.5 * (_GL_X + 1.0)
_WS = 0.5 * _GL_W


def _positive(value: float, name: str, *, zero: bool = False) -> None:
    if not math.isfinite(value) or (value < 0 if zero else value <= 0):
        raise ValueError(f"{name} must be finite and {'non-negative' if zero else 'positive'}")


def _temperature(T_C: float) -> None:
    if not math.isfinite(T_C) or T_C <= -273.15:
        raise ValueError("temperature must be finite and above absolute zero")


def rate_factor(t_s: float, T_C: float, alpha: float, Q_kJ: float, t_ref: float = 1.0, T_ref_C: float = 25.0) -> float:
    _positive(t_s, "loading time")
    _positive(t_ref, "reference time")
    _temperature(T_C)
    _temperature(T_ref_C)
    if not math.isfinite(alpha) or not math.isfinite(Q_kJ):
        raise ValueError("rate exponent and activation energy must be finite")
    if alpha == 0:
        return 1.0
    # Combine in log space: the thermal shift alone may overflow even when
    # raising it to a small alpha gives a perfectly representable factor.
    log_r = alpha * (math.log(t_s) - math.log(t_ref) + Q_kJ / R_GAS *
                     (1.0 / (T_ref_C + 273.15) - 1.0 / (T_C + 273.15)))
    try:
        r = math.exp(log_r)
    except OverflowError as exc:
        raise ValueError("rate factor exceeds the numerical range") from exc
    _positive(r, "rate factor")
    return r


def hitchcock_C(E_roll: float, nu_roll: float) -> float:
    """Hitchcock constant C [mm^2/N], with E in MPa = N/mm^2."""
    _positive(E_roll, "roll elastic modulus")
    if not math.isfinite(nu_roll) or not -1 < nu_roll < 0.5:
        raise ValueError("roll Poisson ratio must be in (-1, 0.5)")
    return 16.0 * (1.0 - nu_roll**2) / (math.pi * E_roll)


@dataclass
class RollStage:
    machine_id: str
    roll_diameter_mm: float
    control_mode: str  # "gap" | "force"
    speed_m_min: float
    temp_C: float
    width_mm: float
    gap_set_um: float | None = None
    line_load_set_N_mm: float | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.machine_id, str) or not self.machine_id.strip():
            raise ValueError("machine_id must be a non-empty string")
        for name in ("roll_diameter_mm", "speed_m_min", "width_mm"):
            _positive(getattr(self, name), name)
        _temperature(self.temp_C)
        if self.control_mode == "gap":
            # A negative unloaded roll setting can be meaningful when the mill
            # opens elastically; the solved loaded gap must still be supported.
            if self.gap_set_um is None or not math.isfinite(self.gap_set_um):
                raise ValueError("gap control needs a finite gap_set_um")
        elif self.control_mode == "force":
            if self.line_load_set_N_mm is None:
                raise ValueError("force control needs line_load_set_N_mm")
            _positive(self.line_load_set_N_mm, "line_load_set_N_mm", zero=True)
        else:
            raise ValueError(f"unknown control_mode '{self.control_mode}'")


@dataclass
class BeltStage:
    belt_mode: str  # "isobaric" | "isochoric"
    belt_time_s: float
    temp_C: float
    belt_pressure_MPa: float | None = None
    belt_gap_um: float | None = None

    def __post_init__(self) -> None:
        _positive(self.belt_time_s, "belt_time_s")
        _temperature(self.temp_C)
        if self.belt_mode == "isobaric":
            if self.belt_pressure_MPa is None:
                raise ValueError("isobaric belt needs belt_pressure_MPa")
            _positive(self.belt_pressure_MPa, "belt_pressure_MPa", zero=True)
        elif self.belt_mode == "isochoric":
            if self.belt_gap_um is None:
                raise ValueError("isochoric belt needs belt_gap_um")
            _positive(self.belt_gap_um, "belt_gap_um")
        else:
            raise ValueError(f"unknown belt_mode '{self.belt_mode}'")


@dataclass
class Options:
    p_grid: np.ndarray | None = None
    hitchcock_iter: int = 30  # retained for API compatibility; the nip now has an exact solution
    rate_passes: int = 30
    # hook used only by the synthetic data generator to create a known model discrepancy
    p_multiplier: Callable[[str, float, float], float] | None = None

    def __post_init__(self) -> None:
        for name in ("rate_passes", "hitchcock_iter"):
            value = getattr(self, name)
            if not isinstance(value, (int, np.integer)) or isinstance(value, bool) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if self.p_grid is not None:
            self.p_grid = _pressure_grid(self.p_grid)


def _pressure_grid(p_grid) -> np.ndarray:
    p = np.asarray(p_grid, dtype=float)
    if (p.ndim != 1 or p.size < 2 or not np.all(np.isfinite(p)) or
            p[0] != 0 or np.any(np.diff(p) <= 0)):
        raise ValueError("pressure grid must start at zero and strictly increase through finite values")
    return p


def _loading_curve(state, opt, r, psi_md, psi_td) -> Compliance:
    """Use only the contiguous invertible branch within the elastic approximation.

    The pressure grid is a numerical limit, not a material pressure rating. High
    default-grid entries must not invalidate otherwise supported low-pressure work.
    """
    p = _pressure_grid(opt.p_grid if opt.p_grid is not None else default_pressure_grid())
    comp = state.compliance(p, r, psi_md, psi_td)
    bad = np.any(comp.elastic_strain >= 0.5, axis=0) | ~np.isfinite(comp.HL) | (comp.HL <= 0)
    bad[1:] |= np.diff(comp.HL) >= 0
    where = np.flatnonzero(bad)
    stop = int(where[0]) if where.size else p.size
    if stop < 2:
        raise ValueError("pressure grid has no supported monotone loading branch; refine the grid or check material parameters")
    return Compliance(**{f.name: getattr(comp, f.name)[..., :stop] for f in fields(Compliance)})


def _no_contact(state: StackState, Hmin: float) -> dict:
    return {
        "H_min_um": Hmin, "line_load_N_mm": 0.0, "peak_pressure_MPa": 0.0,
        "contact_in_mm": 0.0, "contact_out_mm": 0.0, "dwell_s": 0.0, "rate_factor": 1.0,
        "R_eff_mm": math.nan, "contact": False, "saturated": False,
        "total_force_N": 0.0, "hitchcock_converged": True, "rate_converged": True,
    }


def _nip_force(state, comp, Hmin, HU_in, R, C, p_max):
    """Return (F/width, p_peak, entry length, exit length, R_eff, converged).

    With this parabolic gap and a fixed loading curve, F = a*sqrt(R_eff).
    Substituting Hitchcock's equation gives a quadratic for F, so iteration is
    unnecessary. Forces and contact lengths now use the same flattened radius.
    state and p_max remain in the private signature for compatibility.
    """
    dh = HU_in - Hmin  # um
    if dh <= 0:
        return 0.0, 0.0, 0.0, 0.0, R, True
    p_peak = float(comp.p_at_thickness(Hmin))
    at = comp.at(p_peak)
    rec = max(at["HU"] - Hmin, 0.0)
    Ce = at["Ce"]
    h = Hmin + dh * _S**2
    a_in = math.sqrt(dh / 1000.0) * float(np.dot(_WS, comp.p_at_thickness(h)))
    a_out = (2.0 / 3.0) * math.sqrt(rec / 1000.0) * rec / Ce if Ce > 0 else 0.0
    a = a_in + a_out
    ar = a * math.sqrt(R)
    b = ar * ar * C / (dh / 1000.0)
    F = 0.5 * (b + math.hypot(b, 2.0 * ar))
    Rp = R * (1.0 + C * F / (dh / 1000.0))
    if not math.isfinite(F) or not math.isfinite(Rp):
        raise ValueError("roll flattening exceeds the numerical range")
    l_in = math.sqrt(Rp * dh / 1000.0)
    l_out = math.sqrt(Rp * rec / 1000.0)
    return F, p_peak, l_in, l_out, Rp, True


def solve_roll(state: StackState, st: RollStage, params: ParamSet, opt: Options) -> dict:
    st.__post_init__()
    opt.__post_init__()
    g = params.glob()
    mach = params.machine(st.machine_id)
    R = st.roll_diameter_mm / 2.0
    C = hitchcock_C(mach["E_roll"], mach["nu_roll"])
    stiff = mach["M_mill"]
    if math.isnan(stiff) or stiff <= 0:
        raise ValueError("mill stiffness must be positive (or positive infinity for a rigid mill)")
    if not math.isfinite(mach["gap_offset"]):
        raise ValueError("gap offset must be finite")
    v = st.speed_m_min * 1000.0 / 60.0  # mm/s
    HU_in = state.HU()
    S = st.gap_set_um + mach["gap_offset"] if st.control_mode == "gap" else HU_in
    if (st.control_mode == "gap" and S >= HU_in) or (st.control_mode == "force" and st.line_load_set_N_mm == 0):
        return {**_no_contact(state, S), **state.snapshot()}
    mult = opt.p_multiplier("roll", st.temp_C, st.speed_m_min) if opt.p_multiplier else 1.0
    _positive(mult, "pressure multiplier")
    r = rate_factor(math.sqrt(R * max(0.05 * HU_in, 1.0) / 1000.0) / v,
                    st.temp_C, g["alpha"], g["Q"], g["t_ref"], g["T_ref"]) * mult
    result = None
    for iteration in range(opt.rate_passes):
        comp = _loading_curve(state, opt, r, g["psi_md"], g["psi_td"])
        H_floor = float(comp.HL[-1])
        p_max = float(comp.p[-1])

        def F_of(H):
            return _nip_force(state, comp, H, HU_in, R, C, p_max)

        if st.control_mode == "gap":
            def gfun(H):
                F = F_of(H)[0]
                return H - (S + (F * st.width_mm / stiff if math.isfinite(stiff) else 0.0))

            lo = max(S, H_floor)
            if gfun(lo) > 1e-8:
                raise ValueError("requested roll gap is outside the supported pressure/elastic range")
            Hmin = lo if abs(gfun(lo)) <= 1e-8 else brentq(gfun, lo, HU_in, xtol=1e-8, rtol=1e-12, maxiter=200)
        else:
            target = st.line_load_set_N_mm
            if F_of(H_floor)[0] < target:
                raise ValueError("requested line load is outside the supported pressure/elastic range")
            Hmin = brentq(lambda H: F_of(H)[0] - target, H_floor, HU_in, xtol=1e-8, rtol=1e-12, maxiter=200)
        F, p_peak, l_in, l_out, Rp, conv = F_of(Hmin)
        dwell = l_in / v
        r_new = rate_factor(dwell, st.temp_C, g["alpha"], g["Q"], g["t_ref"], g["T_ref"]) * mult
        converged = abs(r_new - r) <= 1e-4 * r
        result = dict(H_min_um=Hmin, line_load_N_mm=F, peak_pressure_MPa=p_peak, contact_in_mm=l_in,
                      contact_out_mm=l_out, dwell_s=dwell, rate_factor=r, R_eff_mm=Rp, contact=True,
                      saturated=p_peak >= 0.999 * p_max, hitchcock_converged=conv,
                      rate_converged=converged, rate_iterations=iteration + 1)
        if converged:
            break
        r = r_new
    if not result["rate_converged"]:
        raise RuntimeError(f"roll rate/time iteration did not converge in {opt.rate_passes} passes; state was not advanced")
    state.apply(result["peak_pressure_MPa"], result["rate_factor"], g["psi_md"], g["psi_td"])
    result["total_force_N"] = result["line_load_N_mm"] * st.width_mm
    result.update(state.snapshot())
    return result


def solve_belt(state: StackState, st: BeltStage, params: ParamSet, opt: Options) -> dict:
    st.__post_init__()
    opt.__post_init__()
    g = params.glob()
    if ((st.belt_mode == "isobaric" and st.belt_pressure_MPa == 0) or
            (st.belt_mode == "isochoric" and st.belt_gap_um >= state.HU())):
        # With an open belt the specimen retains its unloaded thickness, and the
        # requested gap is not a loaded specimen thickness.
        out = _no_contact(state, state.HU())
        out.update(dwell_s=st.belt_time_s)
        return {**out, **state.snapshot()}
    mult = opt.p_multiplier("belt", st.temp_C, 0.0) if opt.p_multiplier else 1.0
    _positive(mult, "pressure multiplier")
    r = rate_factor(st.belt_time_s, st.temp_C, g["alpha"], g["Q"], g["t_ref"], g["T_ref"]) * mult
    if st.belt_mode == "isobaric":
        p = float(st.belt_pressure_MPa)
        loaded = float(state.compliance(np.array([p]), r, g["psi_md_belt"], g["psi_td_belt"]).HL[0])
    else:
        comp = _loading_curve(state, opt, r, g["psi_md_belt"], g["psi_td_belt"])
        gap = float(st.belt_gap_um)
        if gap < comp.HL[-1]:
            raise ValueError("requested belt gap is outside the supported pressure/elastic range")
        # Solve the constitutive curve itself so isobaric and isochoric paths
        # agree without pressure-grid interpolation error.
        def residual(p):
            return float(state.compliance(np.array([p]), r, g["psi_md_belt"], g["psi_td_belt"]).HL[0]) - gap
        p = brentq(residual, 0.0, float(comp.p[-1]), xtol=1e-9, rtol=1e-12)
        loaded = gap
    state.apply(p, r, g["psi_md_belt"], g["psi_td_belt"])
    out = dict(H_min_um=loaded, line_load_N_mm=math.nan, peak_pressure_MPa=p, contact_in_mm=math.nan,
               contact_out_mm=math.nan, dwell_s=st.belt_time_s, rate_factor=r, R_eff_mm=math.nan,
               contact=True, saturated=False, total_force_N=math.nan, rate_converged=True)
    out.update(state.snapshot())
    return out


def simulate(spec: StackSpec, stages: list, params: ParamSet, D_in_override: dict | None = None,
             opt: Options | None = None) -> list[dict]:
    """Run one specimen through its ordered stages. Returns one output dict per stage."""
    opt = opt or Options()
    state = StackState(spec, params, D_in_override)
    outs = []
    inlet = state.snapshot()
    for st in stages:
        HU_in = state.HU()
        if isinstance(st, RollStage):
            o = solve_roll(state, st, params, opt)
            o["stage_type"] = "roll"
        elif isinstance(st, BeltStage):
            o = solve_belt(state, st, params, opt)
            o["stage_type"] = "belt"
        else:
            raise TypeError(type(st))
        o["HU_in"] = HU_in
        o["thickness_out_um"] = o["HU"]
        o["max_pc_MPa"] = float(np.max(state.pc[state.porous])) if np.any(state.porous) else 0.0
        o["mass_balance_error"] = state.areal_mass_balance_error()
        outs.append(o)
    if outs:
        outs[0]["inlet_HU"] = inlet["HU"]
    return outs
