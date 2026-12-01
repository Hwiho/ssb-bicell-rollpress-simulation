"""Configuration loading (TOML or JSON). Relative paths are resolved against the config file."""
from __future__ import annotations

import json
import math
import copy
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

from .params import ParamSet, ParamSpec

try:  # Python 3.11+
    import tomllib as _toml
except ModuleNotFoundError:  # pragma: no cover
    try:
        import tomli as _toml  # type: ignore
    except ModuleNotFoundError:
        _toml = None

DEFAULT_NOISE = {
    "thickness_out_um": {"abs": 1.0},
    "line_load_meas_N_mm": {"rel": 0.05},
    "loaded_gap_um": {"abs": 2.0},
    "elong_md_cum": {"abs": 5e-4},
    "elong_td_cum": {"abs": 5e-4},
    "D_out": {"abs": 0.01},
    "h_out": {"abs": 1.5},
}


@dataclass
class Config:
    path: Path
    raw: dict
    params: ParamSet
    noise: dict = field(default_factory=dict)

    def section(self, name: str) -> dict:
        value = self.raw.get(name, {})
        if not isinstance(value, Mapping):
            raise ValueError(f"config section {name!r} must be a mapping")
        return dict(value)

    def resolve(self, p: str | None) -> Path | None:
        if p is None:
            return None
        if not isinstance(p, (str, Path)) or not str(p).strip():
            raise ValueError("config path must be a non-empty path string")
        q = Path(p).expanduser()
        return q.resolve() if q.is_absolute() else (self.path.parent / q).resolve()

    @property
    def out_dir(self) -> Path:
        d = self.resolve(self.section("output").get("dir", "out"))
        if d is None:
            raise ValueError("output.dir must not be null")
        d.mkdir(parents=True, exist_ok=True)
        return d

    def noise_sigma(self, col: str, value: float) -> float:
        key = col
        if col.startswith("D_out_"):
            key = col if col in self.noise else "D_out"
        elif col.startswith("h_out_"):
            key = col if col in self.noise else "h_out"
        spec = self.noise.get(key)
        if spec is None:
            raise KeyError(f"no noise level for observation column '{col}' (add it to [noise])")
        _validate_noise(col, spec)
        value = float(value)
        if not math.isfinite(value):
            raise ValueError(f"observation {col!r} must be finite")
        a = float(spec.get("abs", 0.0))
        r = float(spec.get("rel", 0.0)) * abs(value)
        s = math.hypot(a, r)
        if not math.isfinite(s) or s <= 0:
            raise ValueError(f"noise for '{col}' must be > 0")
        return s


def _read(path: Path) -> dict:
    text = path.read_text(encoding="utf-8-sig")
    if path.suffix.lower() == ".json":
        return json.loads(text)
    if _toml is None:
        raise RuntimeError("TOML config needs Python 3.11+ or the 'tomli' package; or use a .json config")
    return _toml.loads(text)


def params_from_dict(d: dict) -> ParamSet:
    if not isinstance(d, Mapping):
        raise ValueError("params must be a mapping")
    ps = ParamSet()
    fields = set(ParamSpec.__dataclass_fields__)
    for name, spec in d.items():
        spec = dict(spec) if isinstance(spec, Mapping) else {"value": spec}
        extra = set(spec) - fields
        if extra:
            raise ValueError(f"parameter {name!r}: unknown fields {sorted(extra)}")
        if "name" in spec and spec["name"] != name:
            raise ValueError(f"parameter {name!r}: embedded name does not match")
        spec.pop("name", None)
        if "value" not in spec:
            raise ValueError(f"parameter {name!r}: value is required")
        ps.add(ParamSpec(name=name, **spec))
    return ps


def _validate_noise(name: str, spec) -> None:
    if not isinstance(spec, Mapping) or set(spec) - {"abs", "rel"}:
        raise ValueError(f"noise {name!r} must contain only abs/rel coefficients")
    values = []
    for key in ("abs", "rel"):
        try:
            value = float(spec.get(key, 0.0))
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f"noise {name!r}.{key} must be finite and non-negative") from exc
        if not math.isfinite(value) or value < 0:
            raise ValueError(f"noise {name!r}.{key} must be finite and non-negative")
        values.append(value)
    if not any(value > 0 for value in values):
        raise ValueError(f"noise {name!r} needs a positive abs or rel coefficient")


def load_config(path: str | Path) -> Config:
    path = Path(path).expanduser().resolve()
    raw = _read(path)
    if not isinstance(raw, dict):
        raise ValueError("config root must be a mapping")
    for name, value in raw.items():
        if not isinstance(value, Mapping):
            raise ValueError(f"config section {name!r} must be a mapping")
    params = params_from_dict(raw.get("params", {}))
    noise = {**copy.deepcopy(DEFAULT_NOISE), **raw.get("noise", {})}
    for name, spec in noise.items():
        _validate_noise(name, spec)
    return Config(path=path, raw=raw, params=params, noise=noise)
