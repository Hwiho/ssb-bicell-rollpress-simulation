"""Parameter registry with priors, bounds and transforms.

Parameter names are dotted strings:

* ``mat.<material>.K``        Heckel slope of the virgin compaction curve [1/MPa]
* ``mat.<material>.pc_in``    equivalent pre-consolidation pressure of the incoming layer [MPa]
* ``mat.<material>.M_dense``  constrained (through-thickness) elastic modulus at full density [MPa]
* ``mat.<material>.n_el``     density exponent of the elastic modulus, M(D) = M_dense * D**n_el [-]
* ``foil.<material>.M``       constrained modulus of a non-porous foil [MPa]
* ``glob.alpha``              rate/time exponent of the equivalent pressure [-]
* ``glob.Q``                  activation energy of the time-temperature shift [kJ/mol]
* ``glob.psi_md`` / ``glob.psi_td``            in-plane strain per unit volumetric compaction in a roll nip [-]
* ``glob.psi_md_belt`` / ``glob.psi_td_belt``  the same for a belt stage [-]
* ``mach.<machine_id>.M_mill``      mill modulus (total force per loaded-gap opening) [N/um]
* ``mach.<machine_id>.gap_offset``  zero error of the gap setting [um]
* ``mach.<machine_id>.E_roll``      roll Young's modulus [MPa]
* ``mach.<machine_id>.nu_roll``     roll Poisson ratio [-]
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Iterable

import numpy as np


@dataclass
class ParamSpec:
    name: str
    value: float
    free: bool = False
    prior: str = "none"  # none | normal | lognormal | uniform
    mean: float | None = None
    sd: float | None = None
    lo: float = -math.inf
    hi: float = math.inf
    transform: str = "auto"  # auto | lin | log
    unit: str = ""
    note: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("parameter name must be a non-empty string")
        if not isinstance(self.free, (bool, np.bool_)):
            raise ValueError(f"{self.name}: free must be a boolean")
        self.free = bool(self.free)
        for key in ("value", "lo", "hi"):
            v = getattr(self, key)
            if isinstance(v, (bool, np.bool_)):
                raise ValueError(f"{self.name}: {key} must be numeric, not boolean")
            try:
                setattr(self, key, float(v))
            except (TypeError, ValueError, OverflowError) as exc:
                raise ValueError(f"{self.name}: {key} must be numeric") from exc
        if not math.isfinite(self.value):
            raise ValueError(f"{self.name}: value must be finite")
        if math.isnan(self.lo) or math.isnan(self.hi) or self.lo > self.hi:
            raise ValueError(f"{self.name}: bounds must be ordered and not NaN")
        if self.free and self.lo >= self.hi:
            raise ValueError(f"{self.name}: a free parameter needs lo < hi")
        if self.mean is None:
            self.mean = self.value
        try:
            self.mean = float(self.mean)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f"{self.name}: mean must be finite") from exc
        if not math.isfinite(self.mean):
            raise ValueError(f"{self.name}: mean must be finite")
        if self.prior not in {"none", "normal", "lognormal", "uniform"}:
            raise ValueError(f"{self.name}: unknown prior '{self.prior}'")
        if self.sd is not None:
            try:
                self.sd = float(self.sd)
            except (TypeError, ValueError, OverflowError) as exc:
                raise ValueError(f"{self.name}: sd must be finite and > 0") from exc
            if not math.isfinite(self.sd) or self.sd <= 0:
                raise ValueError(f"{self.name}: sd must be finite and > 0")
        if self.prior in {"normal", "lognormal"} and self.sd is None:
            raise ValueError(f"{self.name}: prior '{self.prior}' needs sd > 0")
        if self.prior == "lognormal" and self.mean <= 0:
            raise ValueError(f"{self.name}: lognormal prior needs a positive mean")
        if self.prior == "uniform" and not (math.isfinite(self.lo) and math.isfinite(self.hi) and self.lo < self.hi):
            raise ValueError(f"{self.name}: uniform prior needs finite lo < hi")
        if self.transform not in {"auto", "lin", "log"}:
            raise ValueError(f"{self.name}: unknown transform '{self.transform}'")
        if self.transform == "auto":
            self.transform = "log" if (self.lo > 0 or self.prior == "lognormal") and self.value > 0 else "lin"
        if self.transform == "log" and (self.value <= 0 or self.hi <= 0 or (math.isfinite(self.lo) and self.lo < 0)):
            raise ValueError(f"{self.name}: log transform needs a positive value and non-negative lower bound")
        if self.prior == "lognormal" and self.value <= 0:
            raise ValueError(f"{self.name}: lognormal prior needs a positive value")
        self.validate_value(self.value)

    def validate_value(self, value: float) -> float:
        if isinstance(value, (bool, np.bool_)):
            raise ValueError(f"{self.name}: value must be a finite number")
        try:
            value = float(value)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f"{self.name}: value must be a finite number") from exc
        if not math.isfinite(value) or not self.lo <= value <= self.hi:
            raise ValueError(f"{self.name}: value {value} outside finite [{self.lo}, {self.hi}]")
        if (self.transform == "log" or self.prior == "lognormal") and value <= 0:
            raise ValueError(f"{self.name}: value must be positive")
        return value

    # transformed coordinates -------------------------------------------------
    def to_z(self, v: float) -> float:
        v = self.validate_value(v)
        return math.log(v) if self.transform == "log" else v

    def from_z(self, z: float) -> float:
        z = float(z)
        if not math.isfinite(z):
            raise ValueError(f"{self.name}: transformed value must be finite")
        try:
            value = math.exp(z) if self.transform == "log" else z
        except OverflowError as exc:
            raise ValueError(f"{self.name}: transformed value overflows") from exc
        if not math.isfinite(value) or (self.transform == "log" and value <= 0):
            raise ValueError(f"{self.name}: transformed value is outside floating-point range")
        return value

    def z_bounds(self) -> tuple[float, float]:
        lo, hi = self.lo, self.hi
        if self.transform == "log":
            lo = math.log(lo) if lo > 0 else -math.inf
            hi = math.log(hi) if math.isfinite(hi) else math.inf
        elif self.prior == "lognormal":
            lo = max(lo, np.nextafter(0.0, 1.0))
        return lo, hi

    def prior_residual(self, v: float) -> float | None:
        """Normalised prior residual so that -0.5*r**2 is the log prior (up to a constant)."""
        if self.prior == "normal":
            return (v - self.mean) / self.sd
        if self.prior == "lognormal":
            return (math.log(v) - math.log(self.mean)) / self.sd
        return None

    def prior_sd_z(self) -> float | None:
        """Prior standard deviation in transformed coordinates (for shrinkage diagnostics)."""
        if self.prior == "lognormal":
            return self.sd if self.transform == "log" else self.sd * self.mean
        if self.prior == "normal":
            return (self.sd / self.mean if self.mean > 0 else None) if self.transform == "log" else self.sd
        if self.prior == "uniform" and math.isfinite(self.lo) and math.isfinite(self.hi):
            lo, hi = self.z_bounds()
            return (hi - lo) / math.sqrt(12.0)
        return None


@dataclass
class ParamSet:
    specs: dict[str, ParamSpec] = field(default_factory=dict)

    # basic access --------------------------------------------------------------
    def add(self, spec: ParamSpec) -> None:
        if spec.name in self.specs:
            raise ValueError(f"duplicate parameter {spec.name!r}")
        self.specs[spec.name] = spec

    def __contains__(self, name: str) -> bool:
        return name in self.specs

    def get(self, name: str, default: float | None = None) -> float:
        if name in self.specs:
            return self.specs[name].value
        if default is None:
            raise KeyError(f"parameter '{name}' is not defined in the config")
        return default

    def values(self) -> dict[str, float]:
        return {k: s.value for k, s in self.specs.items()}

    def copy(self) -> "ParamSet":
        return ParamSet({k: ParamSpec(**{**s.__dict__}) for k, s in self.specs.items()})

    def with_values(self, values: dict[str, float]) -> "ParamSet":
        out = self.copy()
        for name, value in values.items():
            if name not in out.specs:
                raise KeyError(f"unknown parameter '{name}'")
            out.specs[name].value = out.specs[name].validate_value(value)
        return out

    # free-parameter vectors ----------------------------------------------------
    @property
    def free_names(self) -> list[str]:
        return [k for k, spec in self.specs.items() if spec.free]

    def _names(self, names: Iterable[str] | None) -> list[str]:
        names = list(self.free_names if names is None else names)
        if len(names) != len(set(names)):
            raise ValueError("parameter names must be unique")
        for name in names:
            if name not in self.specs:
                raise KeyError(f"unknown parameter '{name}'")
        return names

    def z_vector(self, names: Iterable[str] | None = None) -> np.ndarray:
        names = self._names(names)
        return np.array([self.specs[n].to_z(self.specs[n].value) for n in names], dtype=float)

    def set_z(self, z: np.ndarray, names: Iterable[str] | None = None) -> "ParamSet":
        names = self._names(names)
        z = np.asarray(z, dtype=float)
        if z.ndim != 1 or len(z) != len(names):
            raise ValueError(f"transformed parameter vector must have shape ({len(names)},)")
        if not np.isfinite(z).all():
            raise ValueError("transformed parameter vector must be finite")
        out = self.copy()
        for name, zi in zip(names, z):
            spec = out.specs[name]
            lo, hi = spec.z_bounds()
            if not lo <= zi <= hi:
                raise ValueError(f"{name}: transformed value outside [{lo}, {hi}]")
            value = spec.from_z(float(zi))
            # exp(log(bound)) may differ by one ULP; transformed bounds were
            # checked above, so this only reconciles the round trip at endpoints.
            value = min(max(value, spec.lo), spec.hi)
            spec.value = spec.validate_value(value)
        return out

    def z_bounds(self, names: Iterable[str] | None = None) -> tuple[np.ndarray, np.ndarray]:
        names = self._names(names)
        bounds = [self.specs[n].z_bounds() for n in names]
        return np.array([b[0] for b in bounds], dtype=float), np.array([b[1] for b in bounds], dtype=float)

    def prior_residuals(self, names: Iterable[str] | None = None) -> np.ndarray:
        names = self._names(names)
        residuals = []
        for name in names:
            spec = self.specs[name]
            residual = spec.prior_residual(spec.value)
            if residual is not None:
                residuals.append(residual)
        return np.array(residuals, dtype=float)

    # lookups used by the physics ------------------------------------------------
    def material(self, material: str) -> dict[str, float]:
        p = f"mat.{material}."
        try:
            return {
                "K": self.get(p + "K"),
                "pc_in": self.get(p + "pc_in"),
                "M_dense": self.get(p + "M_dense"),
                "n_el": self.get(p + "n_el"),
            }
        except KeyError as e:
            raise KeyError(f"material '{material}' is missing parameters: {e}") from None

    def foil_modulus(self, material: str) -> float:
        return self.get(f"foil.{material}.M", 2.0e5)

    def machine(self, machine_id: str) -> dict[str, float]:
        p = f"mach.{machine_id}."
        return {
            "M_mill": self.get(p + "M_mill", math.inf),
            "gap_offset": self.get(p + "gap_offset", 0.0),
            "E_roll": self.get(p + "E_roll", 2.1e5),
            "nu_roll": self.get(p + "nu_roll", 0.3),
        }

    def glob(self) -> dict[str, float]:
        return {
            "alpha": self.get("glob.alpha", 0.0),
            "Q": self.get("glob.Q", 0.0),
            "t_ref": self.get("glob.t_ref", 1.0),
            "T_ref": self.get("glob.T_ref", 25.0),
            "psi_md": self.get("glob.psi_md", 0.0),
            "psi_td": self.get("glob.psi_td", 0.0),
            "psi_md_belt": self.get("glob.psi_md_belt", 0.0),
            "psi_td_belt": self.get("glob.psi_td_belt", 0.0),
        }
