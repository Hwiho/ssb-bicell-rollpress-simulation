"""Layer stack definition, state and the through-thickness compliance of the stack.

Model assumptions (L0, deliberately simple and explicit)
--------------------------------------------------------
* Every layer carries the same through-thickness pressure p (traction continuity, shear ignored).
* Porous layers follow a Heckel-type virgin compaction curve written for the *unloaded* relative
  density D_u as a function of the equivalent pre-consolidation pressure p_c::

      D_u(p_c) = 1 - (1 - D_a) * exp(-K * p_c)

  The layer remembers p_c (the largest equivalent pressure it has seen). Reloading below p_c is
  elastic; above p_c the layer moves along the virgin curve. 1 - D_a is fixed so that the measured
  incoming density D_in sits on the virgin curve at p_c = pc_in.
* Elastic (recoverable) through-thickness strain under p: eps_el = p / M(D_u),
  M(D) = M_dense * D**n_el (constrained modulus).
* Foils are non-porous (unloaded D == 1) with a finite effective constrained modulus;
  elastic thickness compression is represented, but foil plasticity is not.
* The linear elastic approximation is restricted to strains below 0.5. Exceeding this
  existing numerical guard is reported as an unsupported state, never silently clipped.
* In-plane stretch during a stage is tied to the stack volumetric compaction of that stage::

      ln(lambda_MD) = psi_md * eps_v_stack,  ln(lambda_TD) = psi_td * eps_v_stack

  where eps_v_stack is the thickness-weighted ln(D_new/D_old) of all layers. All bonded layers share
  the same in-plane stretch, and areal mass of every layer scales with 1/(lambda_MD*lambda_TD).
  psi is an empirical partition coefficient to be calibrated; the FEM is where it is predicted.

Units: thickness um, pressure MPa, areal mass g/m^2, skeletal density g/cm^3
(g/m^2 divided by g/cm^3 is exactly um).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np

from .params import ParamSet


@dataclass
class LayerSpec:
    name: str
    kind: str  # "porous" | "foil"
    material: str
    areal_mass_g_m2: float | None = None
    skeletal_density_g_cm3: float | None = None
    D_in: float | None = None
    thickness_um: float | None = None
    # Optional unloaded incoming history, independent for each physical layer.
    pc_in_MPa: float | None = None
    log_porosity_in: float | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("layer name must be a non-empty string")
        if not isinstance(self.material, str) or not self.material.strip():
            raise ValueError(f"layer {self.name}: material must be a non-empty string")
        if self.kind not in {"porous", "foil"}:
            raise ValueError(f"layer {self.name}: kind must be 'porous' or 'foil'")
        if self.kind == "porous":
            for f in ("areal_mass_g_m2", "skeletal_density_g_cm3", "D_in"):
                if getattr(self, f) is None:
                    raise ValueError(f"porous layer {self.name}: '{f}' is required")
            for key in ("areal_mass_g_m2", "skeletal_density_g_cm3"):
                value = getattr(self, key)
                if not math.isfinite(value) or value <= 0:
                    raise ValueError(f"layer {self.name}: {key} must be finite and positive")
            if self.pc_in_MPa is not None and (not math.isfinite(self.pc_in_MPa) or self.pc_in_MPa < 0):
                raise ValueError(f"layer {self.name}: pc_in_MPa must be finite and non-negative")
            if self.log_porosity_in is not None:
                if not math.isfinite(self.log_porosity_in) or self.log_porosity_in >= 0:
                    raise ValueError(f"layer {self.name}: log_porosity_in must be finite and negative")
                represented = -math.expm1(self.log_porosity_in)
                if not math.isclose(self.D_in, represented, rel_tol=1e-12, abs_tol=0.0):
                    raise ValueError(f"layer {self.name}: D_in and log_porosity_in disagree")
            upper_ok = self.D_in < 1.0 or (self.D_in == 1.0 and self.log_porosity_in is not None)
            if not self.D_in > 0 or not upper_ok:
                raise ValueError(f"layer {self.name}: D_in must be in (0, 1), or 1 with a finite log_porosity_in")
        else:
            if self.pc_in_MPa is not None or self.log_porosity_in is not None:
                raise ValueError(f"foil layer {self.name}: porous compaction history is not applicable")
            if self.thickness_um is None:
                raise ValueError(f"foil layer {self.name}: 'thickness_um' is required")
            if not math.isfinite(self.thickness_um) or self.thickness_um <= 0:
                raise ValueError(f"foil layer {self.name}: thickness_um must be finite and positive")


@dataclass
class StackSpec:
    stack_id: str
    layers: list[LayerSpec]
    note: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.stack_id, str) or not self.stack_id.strip():
            raise ValueError("stack_id must be a non-empty string")
        if not self.layers:
            raise ValueError(f"stack {self.stack_id}: at least one layer is required")
        if len(set(self.names)) != len(self.layers):
            raise ValueError(f"stack {self.stack_id}: duplicate layer names")

    @property
    def names(self) -> list[str]:
        return [l.name for l in self.layers]

    @property
    def porous_names(self) -> list[str]:
        return [l.name for l in self.layers if l.kind == "porous"]

    @staticmethod
    def from_dict(d: dict) -> "StackSpec":
        layers = [LayerSpec(**l) for l in d["layers"]]
        names = [l.name for l in layers]
        if len(set(names)) != len(names):
            raise ValueError(f"stack {d['stack_id']}: duplicate layer names")
        return StackSpec(stack_id=d["stack_id"], layers=layers, note=d.get("note", ""))


@dataclass
class Compliance:
    """Stack response on a pressure grid (arrays shaped (n_layers, n_p) or (n_p,))."""

    p: np.ndarray
    HL: np.ndarray  # loaded total thickness
    HU: np.ndarray  # unloaded total thickness if released from this point
    Ce: np.ndarray  # elastic compliance sum(hU/M) [um/MPa]
    hU: np.ndarray
    D: np.ndarray
    pc: np.ndarray
    lmd: np.ndarray
    ltd: np.ndarray
    elastic_strain: np.ndarray

    def p_at_thickness(self, h: np.ndarray | float) -> np.ndarray:
        """Invert the supported loading branch; an open gap has zero pressure.

        Unlike np.interp's default endpoint clamping, an unattainably small gap
        must fail instead of being reported as achieved at the grid pressure cap.
        """
        h = np.asarray(h, dtype=float)
        if not np.all(np.isfinite(h)):
            raise ValueError("loaded thickness must be finite")
        if self.p.size < 2 or np.any(np.diff(self.HL) >= 0):
            raise ValueError("loading curve must have strictly decreasing thickness")
        tol = 1e-10 * max(1.0, abs(float(self.HL[0])))
        if np.any(h < self.HL[-1] - tol):
            raise ValueError("requested gap is outside the supported pressure/elastic range")
        return np.interp(h, self.HL[::-1], self.p[::-1])

    def at(self, p: float) -> dict:
        """Interpolated scalar quantities at pressure p."""
        if not math.isfinite(p) or not self.p[0] <= p <= self.p[-1]:
            raise ValueError("pressure is outside the compliance grid")
        hu = float(np.interp(p, self.p, self.HU))
        hl = float(np.interp(p, self.p, self.HL))
        # Preserve HU - HL = p*Ce at an interpolated peak. Interpolating Ce
        # independently violates this identity and gives a discontinuous exit pressure.
        ce = (hu - hl) / p if p > 0 else float(self.Ce[0])
        return {"HU": hu, "Ce": ce}


class StackState:
    """Mutable state of one specimen while it moves through the stages."""

    def __init__(self, spec: StackSpec, params: ParamSet, D_in_override: dict[str, float] | None = None):
        D_in_override = D_in_override or {}
        unknown = set(D_in_override) - set(spec.porous_names)
        if unknown:
            raise ValueError(f"incoming density overrides name unknown/non-porous layers: {sorted(unknown)}")
        n = len(spec.layers)
        self.spec = spec
        self.names = spec.names
        self.porous = np.array([l.kind == "porous" for l in spec.layers])
        self.b = np.zeros(n)  # dense-equivalent thickness (porous) or foil thickness [um]
        self.K = np.zeros(n)
        self.log_porosity_in = np.full(n, -np.inf)
        self.pc_in = np.zeros(n)
        self.pc = np.zeros(n)
        self.M_dense = np.zeros(n)
        self.n_el = np.zeros(n)
        self.D_in = np.ones(n)
        for i, l in enumerate(spec.layers):
            if l.kind == "porous":
                mp = params.material(l.material)
                D_in = float(D_in_override.get(l.name, l.D_in))
                if l.log_porosity_in is not None and not math.isclose(D_in, l.D_in, rel_tol=1e-12, abs_tol=0.0):
                    raise ValueError(f"layer {l.name}: density override conflicts with transferred compaction history")
                upper_ok = D_in < 1.0 or (D_in == 1.0 and l.log_porosity_in is not None)
                if not D_in > 0 or not upper_ok:
                    raise ValueError(f"layer {l.name}: D_in={D_in} outside supported incoming density range")
                self.b[i] = l.areal_mass_g_m2 / l.skeletal_density_g_cm3
                if not math.isfinite(self.b[i]) or self.b[i] <= 0:
                    raise ValueError(f"layer {l.name}: dense-equivalent thickness is outside the numerical range")
                for key in ("K", "pc_in", "n_el"):
                    if not math.isfinite(mp[key]) or mp[key] < 0:
                        raise ValueError(f"material {l.material}: {key} must be finite and non-negative")
                if not math.isfinite(mp["M_dense"]) or mp["M_dense"] <= 0:
                    raise ValueError(f"material {l.material}: M_dense must be finite and positive")
                self.K[i] = mp["K"]
                self.pc[i] = self.pc_in[i] = mp["pc_in"] if l.pc_in_MPa is None else l.pc_in_MPa
                # Anchor the curve at the known inlet state. This avoids exp(K*pc_in)
                # overflow followed by an indeterminate infinity*zero product.
                self.log_porosity_in[i] = math.log1p(-D_in) if l.log_porosity_in is None else l.log_porosity_in
                self.M_dense[i] = mp["M_dense"]
                self.n_el[i] = mp["n_el"]
                self.D_in[i] = D_in
            else:
                self.b[i] = l.thickness_um
                self.M_dense[i] = params.foil_modulus(l.material)
                self.n_el[i] = 0.0
                if not math.isfinite(self.M_dense[i]) or self.M_dense[i] <= 0:
                    raise ValueError(f"foil {l.material}: modulus must be finite and positive")
        self.lam_md = 1.0
        self.lam_td = 1.0
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            initial_h = self.hU()
            initial_total = initial_h.sum()
        if (not np.all(np.isfinite(initial_h)) or np.any(initial_h <= 0) or
                not math.isfinite(initial_total)):
            raise ValueError("initial stack thickness is outside the numerical range")

    # current (unloaded) quantities ---------------------------------------------
    def D(self) -> np.ndarray:
        return -np.expm1(self.log_porosity_in - self.K * (self.pc - self.pc_in))

    def hU(self) -> np.ndarray:
        return self.b / (self.D() * self.lam_md * self.lam_td)

    def HU(self) -> float:
        return float(self.hU().sum())

    def snapshot(self) -> dict:
        D = self.D()
        hU = self.hU()
        out = {
            "HU": float(hU.sum()),
            "elong_md_cum": self.lam_md - 1.0,
            "elong_td_cum": self.lam_td - 1.0,
        }
        for i, n in enumerate(self.names):
            out[f"h_{n}_um"] = float(hU[i])
            if self.porous[i]:
                out[f"D_{n}"] = float(D[i])
                out[f"pc_{n}_MPa"] = float(self.pc[i])
        return out

    def rebase_unloaded(self, stack_id: str | None = None) -> StackSpec:
        """Use this unloaded state as a new area/strain reference without losing hardening.

        Cutting uniform sheets changes total area, not areal mass or thickness. Prior
        stretch is intentionally not assigned to the new common assembly reference;
        callers retain it as per-component provenance and compose material stretches.
        """
        area = self.lam_md * self.lam_td
        if not math.isfinite(area) or area <= 0:
            raise ValueError("cannot transfer a nonfinite or nonpositive area stretch")
        density, thickness = self.D(), self.hU()
        layers = []
        for i, layer in enumerate(self.spec.layers):
            if self.porous[i]:
                log_porosity = self.log_porosity_in[i] - self.K[i] * (self.pc[i] - self.pc_in[i])
                layers.append(replace(layer, areal_mass_g_m2=float(self.b[i] / area * layer.skeletal_density_g_cm3),
                                      D_in=float(density[i]), pc_in_MPa=float(self.pc[i]),
                                      log_porosity_in=float(log_porosity)))
            else:
                layers.append(replace(layer, thickness_um=float(thickness[i])))
        return StackSpec(stack_id or self.spec.stack_id, layers,
                         "Unloaded transferred state; density, areal mass and per-layer hardening preserved")

    # compliance -------------------------------------------------------------------
    def compliance(self, p: np.ndarray, r: float, psi_md: float, psi_td: float) -> Compliance:
        """Loaded and unloaded thickness when loaded monotonically to each p (from the current state).

        r is the rate/time/temperature factor: the plastic state responds to r*p.
        """
        p = np.atleast_1d(np.asarray(p, dtype=float))
        if p.ndim != 1 or not p.size or not np.all(np.isfinite(p)) or np.any(p < 0):
            raise ValueError("pressures must be a non-empty finite non-negative 1D array")
        if not math.isfinite(r) or r <= 0:
            raise ValueError("rate factor must be finite and positive")
        if not math.isfinite(psi_md) or not math.isfinite(psi_td):
            raise ValueError("strain partition coefficients must be finite")
        equivalent = r * p
        if not np.all(np.isfinite(equivalent)):
            raise ValueError("equivalent pressure overflow")
        pc_new = np.where(self.porous[:, None], np.maximum(self.pc[:, None], equivalent[None, :]), self.pc[:, None])
        D = -np.expm1(self.log_porosity_in[:, None] - self.K[:, None] * (pc_new - self.pc_in[:, None]))
        D0 = self.D()
        hU0 = self.hU()
        w = hU0 / hU0.sum()
        # Log differences avoid overflow in D/D0 for a very small valid inlet density.
        epsv = (w[:, None] * (np.log(D) - np.log(D0[:, None]))).sum(axis=0)
        lmd = np.exp(psi_md * epsv)
        ltd = np.exp(psi_td * epsv)
        hU = self.b[:, None] / (D * (self.lam_md * lmd) * (self.lam_td * ltd))
        M = self.M_dense[:, None] * D ** self.n_el[:, None]
        if np.any(M <= 0) or not np.all(np.isfinite(M)):
            raise ValueError("effective elastic modulus must be finite and positive")
        if not np.all(np.isfinite(hU)) or np.any(hU <= 0):
            raise ValueError("strain partition produces an invalid thickness")
        eps_el = p[None, :] / M
        hL = hU * (1.0 - eps_el)
        return Compliance(
            p=p, HL=hL.sum(axis=0), HU=hU.sum(axis=0), Ce=(hU / M).sum(axis=0),
            hU=hU, D=D, pc=pc_new, lmd=lmd, ltd=ltd, elastic_strain=eps_el,
        )

    def apply(self, p_peak: float, r: float, psi_md: float, psi_td: float) -> None:
        """Commit the plastic state reached at p_peak (call after the stage is solved)."""
        c = self.compliance(np.array([p_peak]), r, psi_md, psi_td)
        if np.any(c.elastic_strain[:, 0] >= 0.5):
            raise ValueError("requested pressure exceeds the linear-elastic strain validity limit (0.5)")
        self.pc = np.where(self.porous, c.pc[:, 0], self.pc)
        self.lam_md *= float(c.lmd[0])
        self.lam_td *= float(c.ltd[0])

    # checks ----------------------------------------------------------------------
    def areal_mass_balance_error(self) -> float:
        """Relative error of sum(rho_s * D * h * lambda_md * lambda_td) against the inlet areal mass."""
        D = self.D()
        h = self.hU()
        recon = (D * h * self.lam_md * self.lam_td)[self.porous]
        ref = self.b[self.porous]
        return float(np.max(np.abs(recon - ref) / ref)) if ref.size else 0.0


def default_pressure_grid(p_max: float = 5000.0, n: int = 240) -> np.ndarray:
    if not math.isfinite(p_max) or p_max <= 0:
        raise ValueError("p_max must be finite and positive")
    if not isinstance(n, (int, np.integer)) or n < 2:
        raise ValueError("pressure grid needs at least two points")
    if n == 2:
        return np.array([0.0, p_max])
    p_min = min(0.01, p_max / 100.0)
    return np.concatenate([[0.0], np.geomspace(p_min, p_max, n - 1)])
