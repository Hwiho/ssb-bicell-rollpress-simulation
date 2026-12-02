"""Data contract for historical records and stack definitions, plus an audit report.

records CSV: one row per (record_id, stage_index)
-------------------------------------------------
Required on every row
    record_id, stage_index (1..n), stage_type ("roll" | "belt"), stack_id, width_mm
Roll rows
    machine_id, roll_diameter_mm, control_mode ("gap" | "force"), speed_m_min, temp_C,
    gap_set_um (gap control) or line_load_set_N_mm (force control)
Belt rows
    belt_mode ("isobaric" | "isochoric"), belt_time_s, temp_C,
    belt_pressure_MPa (isobaric) or belt_gap_um (isochoric)
Optional, record level (read from the stage_index == 1 row)
    lot_id, date, thickness_in_um, D_in_<layer>
Observations (optional, leave empty when not measured)
    thickness_out_um      unloaded total thickness after the stage
    line_load_meas_N_mm   measured roll force per width
    loaded_gap_um         measured loaded gap (minimum stack thickness in the nip)
    elong_md_cum, elong_td_cum   engineering strain from the record inlet to after this stage
    D_out_<layer>         relative density of a porous layer after the stage
    h_out_<layer>_um      layer thickness after the stage

stacks JSON: {"stacks": [StackSpec dicts]} (see examples/stacks_example.json)
"""
from __future__ import annotations

import json
import csv
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from .process import BeltStage, RollStage
from .stack import StackSpec

OBS_MAP = {
    "thickness_out_um": "thickness_out_um",
    "line_load_meas_N_mm": "line_load_N_mm",
    "loaded_gap_um": "H_min_um",
    "elong_md_cum": "elong_md_cum",
    "elong_td_cum": "elong_td_cum",
}
REQUIRED = ["record_id", "stage_index", "stage_type", "stack_id", "width_mm"]
ROLL_REQUIRED = ["machine_id", "roll_diameter_mm", "control_mode", "speed_m_min", "temp_C"]
BELT_REQUIRED = ["belt_mode", "belt_time_s", "temp_C"]
INPUT_NUMERIC = ["roll_diameter_mm", "gap_set_um", "line_load_set_N_mm", "speed_m_min", "temp_C",
                 "belt_pressure_MPa", "belt_gap_um", "belt_time_s", "width_mm"]


def obs_to_sim_key(col: str) -> str | None:
    if col in OBS_MAP:
        return OBS_MAP[col]
    if col.startswith("D_out_"):
        return "D_" + col[len("D_out_"):]
    if col.startswith("h_out_") and col.endswith("_um"):
        return "h_" + col[len("h_out_"):-3] + "_um"
    return None


def is_obs_column(col: str) -> bool:
    return obs_to_sim_key(col) is not None


@dataclass
class RecordCase:
    record_id: str
    lot_id: str
    stack_id: str
    stages: list
    D_in_override: dict[str, float]
    rows: pd.DataFrame  # the stage rows of this record (sorted)
    thickness_in_um: float | None = None


@dataclass
class Dataset:
    stacks: dict[str, StackSpec]
    records: list[RecordCase]
    frame: pd.DataFrame
    obs_columns: list[str] = field(default_factory=list)

    def subset(self, record_ids) -> "Dataset":
        ids = set(record_ids)
        recs = [r for r in self.records if r.record_id in ids]
        fr = self.frame[self.frame["record_id"].isin(ids)].copy()
        return Dataset(self.stacks, recs, fr, self.obs_columns)

    @property
    def lots(self) -> list[str]:
        return sorted({r.lot_id for r in self.records})


def load_stacks(path: str | Path) -> dict[str, StackSpec]:
    d = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    items = d.get("stacks") if isinstance(d, dict) else d
    if not isinstance(items, list) or not items:
        raise ValueError("stacks JSON must contain a non-empty list of stacks")
    stacks = {}
    for item in items:
        if not isinstance(item, dict):
            raise ValueError("each stack must be an object")
        sid = _text(item.get("stack_id"), "stack_id")
        if sid in stacks:
            raise ValueError(f"duplicate stack_id '{sid}'")
        stacks[sid] = StackSpec.from_dict({**item, "stack_id": sid})
    return stacks


def _missing(v) -> bool:
    return v is None or (isinstance(v, str) and not v.strip()) or bool(pd.isna(v))


def _text(v, label: str) -> str:
    if _missing(v):
        raise ValueError(f"{label} is required and must not be blank")
    return str(v).strip()


def _num(v, label: str = "value"):
    if _missing(v):
        return None
    if isinstance(v, (bool, np.bool_)):
        raise ValueError(f"{label} must be a finite number, not a boolean")
    try:
        f = float(v)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{label} must be a finite number, got {v!r}") from exc
    if not math.isfinite(f):
        raise ValueError(f"{label} must be finite, got {v!r}")
    return f


def _required_number(row, name: str, context: str, *, minimum: float = 0.0, strict: bool = True):
    v = _num(row.get(name), f"{context}: {name}")
    if v is None:
        raise ValueError(f"{context}: {name} is required")
    if v < minimum or (strict and v == minimum):
        op = ">" if strict else ">="
        raise ValueError(f"{context}: {name} must be {op} {minimum}")
    return v


def stage_from_row(row: pd.Series):
    context = f"record {row.get('record_id', '?')} stage {row.get('stage_index', '?')}"
    st = _text(row.get("stage_type"), f"{context}: stage_type").lower()
    temperature = _required_number(row, "temp_C", context, minimum=-273.15)
    if st == "roll":
        mode = _text(row.get("control_mode"), f"{context}: control_mode").lower()
        if mode not in {"gap", "force"}:
            raise ValueError(f"{context}: unknown control_mode '{mode}'")
        gap = _num(row.get("gap_set_um"), f"{context}: gap_set_um")
        load = _num(row.get("line_load_set_N_mm"), f"{context}: line_load_set_N_mm")
        if mode == "gap":
            gap = _required_number(row, "gap_set_um", context, strict=False)
        else:
            load = _required_number(row, "line_load_set_N_mm", context, strict=False)
        return RollStage(
            machine_id=_text(row.get("machine_id"), f"{context}: machine_id"),
            roll_diameter_mm=_required_number(row, "roll_diameter_mm", context),
            control_mode=mode,
            speed_m_min=_required_number(row, "speed_m_min", context),
            temp_C=temperature,
            width_mm=_required_number(row, "width_mm", context),
            gap_set_um=gap,
            line_load_set_N_mm=load,
        )
    if st == "belt":
        mode = _text(row.get("belt_mode"), f"{context}: belt_mode").lower()
        if mode not in {"isobaric", "isochoric"}:
            raise ValueError(f"{context}: unknown belt_mode '{mode}'")
        pressure = _num(row.get("belt_pressure_MPa"), f"{context}: belt_pressure_MPa")
        gap = _num(row.get("belt_gap_um"), f"{context}: belt_gap_um")
        if mode == "isobaric":
            pressure = _required_number(row, "belt_pressure_MPa", context, strict=False)
        else:
            gap = _required_number(row, "belt_gap_um", context)
        return BeltStage(
            belt_mode=mode,
            belt_time_s=_required_number(row, "belt_time_s", context),
            temp_C=temperature,
            belt_pressure_MPa=pressure,
            belt_gap_um=gap,
        )
    raise ValueError(f"{context}: unknown stage_type '{st}'")


def _known_incoming_densities(spec: StackSpec, base: dict[str, float]) -> dict[str, float]:
    """Preserve transferred states and validate explicit inlet density values."""
    porous = {l.name: l for l in spec.layers if l.kind == "porous"}
    unknown = set(base) - set(porous)
    if unknown:
        raise ValueError(f"D_in override references unknown/non-porous layers: {sorted(unknown)}")
    # A transferred log-porosity anchors the hardening curve. It cannot be
    # re-estimated from total thickness without changing the saved material state.
    known = {name: float(layer.D_in) for name, layer in porous.items()
             if layer.log_porosity_in is not None}
    for name, value in base.items():
        v = _num(value, f"D_in_{name}")
        layer = porous[name]
        if layer.log_porosity_in is not None:
            if (v is None or not 0 < v <= 1 or
                    not math.isclose(v, layer.D_in, rel_tol=1e-12, abs_tol=0.0)):
                raise ValueError(f"D_in_{name} conflicts with transferred compaction history")
            # Keep the exact saved reference even when an explicit value differs
            # only by serialization round-off (including a rounded D == 1).
            known[name] = float(layer.D_in)
        else:
            if v is None or not 0 < v < 1:
                raise ValueError(f"D_in_{name} must be in (0,1)")
            known[name] = v
    return known


def infer_D_in(spec: StackSpec, thickness_um: float, base: dict[str, float]) -> dict[str, float]:
    """Infer missing ordinary densities, preserving measurements and transferred states.

    Missing densities share a scale factor; known layer thickness contributions are
    subtracted first. A single total thickness cannot identify all layer densities.
    Layers carrying log_porosity_in are fixed, including valid rounded D == 1.
    """
    thickness = _num(thickness_um, "thickness_in_um")
    if thickness is None or thickness <= 0:
        raise ValueError("thickness_in_um must be finite and > 0")
    porous = {l.name: l for l in spec.layers if l.kind == "porous"}
    known = _known_incoming_densities(spec, base)
    foil = sum(l.thickness_um for l in spec.layers if l.kind == "foil")
    used = foil + sum(porous[n].areal_mass_g_m2 / porous[n].skeletal_density_g_cm3 / v
                      for n, v in known.items())
    missing = [l for n, l in porous.items() if n not in known]
    if not missing:
        if not math.isclose(used, thickness, rel_tol=1e-9, abs_tol=1e-9):
            raise ValueError("no missing porous D_in values can reconcile thickness_in_um")
        return known
    available = thickness - used
    if available <= 0:
        raise ValueError("measured inlet thickness is smaller than the foils and known layer thicknesses")
    scale = sum(l.areal_mass_g_m2 / l.skeletal_density_g_cm3 / l.D_in for l in missing) / available
    out = dict(known)
    for l in missing:
        density = l.D_in * scale
        if not math.isfinite(density) or not 0.0 < density < 1.0:
            raise ValueError(f"inferred D_in for {l.name} = {density:.3f} is outside (0,1); check thickness_in_um")
        out[l.name] = density
    return out


def read_records_csv(records_csv: str | Path) -> pd.DataFrame:
    """Read training or prediction CSVs without changing identifiers or headers."""
    with Path(records_csv).open(encoding="utf-8-sig", newline="") as stream:
        header = next(csv.reader(stream), [])
    if not header or any(not col.strip() for col in header):
        raise ValueError("records CSV needs non-empty column names")
    if len(header) != len(set(header)):
        raise ValueError("records CSV has duplicate column names")
    # Preserve identifiers such as 001 and the literal ID NA; blank cells alone
    # are missing and numeric parsing below rejects malformed/non-finite values.
    df = pd.read_csv(records_csv, dtype={c: "string" for c in ["record_id", "stack_id", "lot_id", "machine_id"]},
                     keep_default_na=False)
    return df


def load_dataset(records_csv: str | Path, stacks_json: str | Path, infer_from_thickness: bool = False) -> Dataset:
    return dataset_from_frame(read_records_csv(records_csv), load_stacks(stacks_json), infer_from_thickness)


def _add_derived(df: pd.DataFrame) -> pd.DataFrame:
    """Past/current settings only, after validated stage ordering."""
    df = df.copy()
    df["is_belt"] = (df["stage_type"] == "belt").astype(float)
    inlet = df[df["stage_index"] == 1].set_index("record_id")
    thickness = inlet["thickness_in_um"] if "thickness_in_um" in inlet else pd.Series(dtype=float)
    df["rec_thickness_in_um"] = df["record_id"].map(thickness)
    # Do not lose history at a belt/gap-controlled row with no load setting, and
    # never backfill an early unknown using a later stage.
    load = df["line_load_set_N_mm"].where((df["stage_type"] == "roll") & (df["control_mode"] == "force"))
    gap = df["gap_set_um"].where((df["stage_type"] == "roll") & (df["control_mode"] == "gap"))
    df["hist_max_load"] = load.groupby(df["record_id"]).transform(lambda x: x.cummax().ffill())
    df["hist_min_gap"] = gap.groupby(df["record_id"]).transform(lambda x: x.cummin().ffill())
    return df


def dataset_from_frame(df: pd.DataFrame, stacks: dict[str, StackSpec], infer_from_thickness: bool = False) -> Dataset:
    df = df.copy()
    if any(not isinstance(col, str) or not col.strip() for col in df.columns):
        raise ValueError("records need non-empty string column names")
    if df.columns.duplicated().any():
        raise ValueError("records have duplicate column names")
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise ValueError(f"records CSV is missing required columns: {missing}")
    if df.empty:
        raise ValueError("records must contain at least one stage row")
    if not stacks:
        raise ValueError("at least one stack definition is required")
    for col in ["record_id", "stack_id", "stage_type"]:
        df[col] = [_text(v, col) for v in df[col]]
    df["stage_type"] = df["stage_type"].str.lower()
    unknown_types = set(df["stage_type"]) - {"roll", "belt"}
    if unknown_types:
        raise ValueError(f"unknown stage_type: {sorted(unknown_types)}")
    if "lot_id" not in df:
        df["lot_id"] = "lot_unknown"
    else:
        df["lot_id"] = ["lot_unknown" if _missing(v) else str(v).strip() for v in df["lot_id"]]
    for col in ["control_mode", "belt_mode", "machine_id"]:
        if col not in df:
            df[col] = None
        df[col] = [None if _missing(v) else str(v).strip() for v in df[col]]
        if col != "machine_id":
            df[col] = df[col].str.lower()
    for col in INPUT_NUMERIC:
        if col not in df:
            df[col] = np.nan
    obs_cols = [c for c in df.columns if is_obs_column(c)]
    numeric = list(dict.fromkeys(INPUT_NUMERIC + ["stage_index"] + obs_cols +
                  [c for c in df if c == "thickness_in_um" or c.startswith("D_in_")]))
    for col in numeric:
        df[col] = pd.Series([_num(v, col) for v in df[col]], index=df.index, dtype=float)
    index = df["stage_index"].to_numpy()
    if not np.all(np.isfinite(index)) or not np.all((index >= 1) & (index == np.floor(index))) or np.any(index >= 2**63):
        raise ValueError("stage_index must contain positive finite integers")
    df["stage_index"] = df["stage_index"].astype(np.int64)
    df = df.sort_values(["record_id", "stage_index"]).reset_index(drop=True)
    # Validate record-level identity/order before deriving features or indexing by ID.
    for rid, g in df.groupby("record_id", sort=False):
        idx = g["stage_index"].to_numpy()
        if not np.array_equal(idx, np.arange(1, len(idx) + 1)):
            raise ValueError(f"record {rid}: stage_index must run 1..n without gaps, got {list(idx)}")
        if g["stack_id"].nunique() != 1:
            raise ValueError(f"record {rid}: stack_id changes between stages")
        sid = g.iloc[0]["stack_id"]
        if sid not in stacks:
            raise ValueError(f"record {rid}: unknown stack_id '{sid}'")
        lots = [v for v in g["lot_id"].unique() if v != "lot_unknown"]
        if len(lots) > 1:
            raise ValueError(f"record {rid}: lot_id changes between stages")
        df.loc[g.index, "lot_id"] = lots[0] if lots else "lot_unknown"
        spec = stacks[sid]
        for col in [c for c in g if c == "thickness_in_um" or c.startswith("D_in_")]:
            values = g[col].dropna()
            if len(values) and (pd.isna(g.iloc[0][col]) or not np.all(values == g.iloc[0][col])):
                raise ValueError(f"record {rid}: record-level {col} must be provided on stage 1 and remain unchanged")
        for col in obs_cols + [c for c in g if c.startswith("D_in_")]:
            values = g[col].dropna()
            if values.empty:
                continue
            if col.startswith(("D_in_", "D_out_")):
                layer = col[5:] if col.startswith("D_in_") else col[6:]
                if layer not in spec.porous_names:
                    raise ValueError(f"record {rid}: {col} references an unknown/non-porous layer")
                incoming = col.startswith("D_in_")
                transferred = incoming and any(l.name == layer and l.log_porosity_in is not None
                                               for l in spec.layers)
                valid = (values > 0) & ((values < 1) if incoming and not transferred else (values <= 1))
                if not valid.all():
                    raise ValueError(f"record {rid}: {col} is outside its relative-density range")
            elif col.startswith("h_out_"):
                if col[6:-3] not in spec.names:
                    raise ValueError(f"record {rid}: {col} references an unknown layer")
                if not (values > 0).all():
                    raise ValueError(f"record {rid}: {col} must be > 0")
            elif col in {"thickness_out_um", "loaded_gap_um"} and not (values > 0).all():
                raise ValueError(f"record {rid}: {col} must be > 0")
            elif col == "line_load_meas_N_mm" and not (values >= 0).all():
                raise ValueError(f"record {rid}: {col} must be >= 0")
            elif col.startswith("elong_") and not (values > -1).all():
                raise ValueError(f"record {rid}: {col} must be > -1")
        for _, row in g.iterrows():
            _required_number(row, "width_mm", f"record {rid} stage {row['stage_index']}")
            stage_from_row(row)
        if "thickness_in_um" in g and g["thickness_in_um"].notna().any() and not (g["thickness_in_um"].dropna() > 0).all():
            raise ValueError(f"record {rid}: thickness_in_um must be > 0")
    df = _add_derived(df)
    records = []
    for rid, g in df.groupby("record_id", sort=False):
        first = g.iloc[0]
        spec = stacks[first["stack_id"]]
        D_override = {n: _num(first.get(f"D_in_{n}")) for n in spec.porous_names}
        D_override = _known_incoming_densities(spec, {n: v for n, v in D_override.items() if v is not None})
        t_in = _num(first.get("thickness_in_um"))
        transferred = any(l.kind == "porous" and l.log_porosity_in is not None for l in spec.layers)
        if infer_from_thickness and t_in is not None and (len(D_override) < len(spec.porous_names) or transferred):
            D_override = infer_D_in(spec, t_in, D_override)
        stages = [stage_from_row(row) for _, row in g.iterrows()]
        records.append(RecordCase(rid, str(first["lot_id"]), first["stack_id"], stages, D_override, g.copy(), t_in))
    return Dataset(stacks, records, df, obs_cols)


def audit(ds: Dataset, sim_inlet_thickness: dict[str, float] | None = None) -> dict:
    """Checks that decide which model layers the records can calibrate (see doc section on records)."""
    df = ds.frame
    rep: dict = {"n_records": len(ds.records), "n_stage_rows": int(len(df)), "n_lots": len(ds.lots)}
    rep["records_per_lot"] = df.drop_duplicates("record_id")["lot_id"].value_counts().to_dict()
    rep["stage_types"] = df["stage_type"].value_counts().to_dict()
    cover = {}
    for c in ds.obs_columns:
        cover[c] = int(df[c].notna().sum())
    rep["observation_counts"] = cover
    roll = df[df["stage_type"] == "roll"]
    if len(roll):
        rep["roll_control_modes"] = roll["control_mode"].value_counts().to_dict()
        rep["has_measured_force"] = bool(cover.get("line_load_meas_N_mm", 0) > 0)
    rep["has_layer_resolved_data"] = any(c.startswith(("D_out_", "h_out_")) and cover[c] > 0 for c in cover)
    rep["per_stage_thickness"] = bool(df.groupby("record_id")["thickness_out_um"].apply(lambda s: s.notna().sum() > 1).mean() > 0.5) \
        if "thickness_out_um" in df else False
    # spread and collinearity of the settings that were actually varied
    cols = [c for c in ["gap_set_um", "line_load_set_N_mm", "speed_m_min", "temp_C", "roll_diameter_mm",
                        "belt_pressure_MPa", "belt_time_s"] if c in df and df[c].notna().sum() > 3 and df[c].nunique() > 1]
    spread = {}
    for c in cols:
        s = df[c].dropna()
        spread[c] = {"min": float(s.min()), "max": float(s.max()), "n_unique": int(s.nunique()),
                     "cv": float(s.std() / s.mean()) if s.mean() else None}
    rep["input_spread"] = spread
    high = []
    if len(cols) >= 2:
        corr = df[cols].corr()
        for i, a in enumerate(cols):
            for b in cols[i + 1:]:
                v = corr.loc[a, b]
                if pd.notna(v) and abs(v) > 0.8:
                    high.append({"a": a, "b": b, "r": float(v)})
    rep["collinear_inputs"] = high
    if sim_inlet_thickness:
        mism = []
        for r in ds.records:
            if r.thickness_in_um and r.record_id in sim_inlet_thickness:
                e = (sim_inlet_thickness[r.record_id] - r.thickness_in_um) / r.thickness_in_um
                if abs(e) > 0.03:
                    mism.append({"record_id": r.record_id, "rel_error": float(e)})
        rep["inlet_thickness_mismatch"] = mism
    warn = []
    if not rep.get("has_measured_force", False):
        warn.append("실측 하중이 없어 밀 강성과 재료 응답을 분리할 수 없습니다 (mach.*.M_mill은 prior에 의존).")
    if not rep["has_layer_resolved_data"]:
        warn.append("층별 밀도·두께 관측이 없어 층별 치밀화 분배는 prior와 물리 가정에 의존합니다.")
    if not rep["per_stage_thickness"]:
        warn.append("단별 두께가 대부분 없어 단별 이력 보정이 약합니다.")
    if high:
        warn.append("서로 강하게 상관된 입력이 있어 효과를 분리하기 어렵습니다: " +
                    ", ".join(f"{h['a']}~{h['b']} (r={h['r']:.2f})" for h in high))
    if rep["n_lots"] < 3:
        warn.append("로트 수가 3 미만이라 로트 단위 검증이 불가능합니다.")
    if "belt" not in rep["stage_types"]:
        warn.append("벨트 단계 기록이 없어 glob.psi_*_belt와 장시간 거동은 prior/평판 유지 시험에 의존합니다.")
    rep["warnings"] = warn
    return rep
