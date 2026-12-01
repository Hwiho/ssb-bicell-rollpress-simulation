"""Synthetic records for testing the pipeline end to end before real data are connected.

The generator uses the same L0 physics with a known 'true' parameter set PLUS effects the L0 model
cannot represent, so that calibration, discrepancy learning and validation are exercised honestly:

* a binder-softening-like pressure gain above ~80 C (sigmoid), which no L0 parameter can mimic;
* lot-to-lot and layer-specific scatter of the incoming densities (the loader only sees the total
  inlet thickness, so it must infer D_in with a common scale factor);
* measurement noise, missing values, and density cross-sections on only a few records.

All numbers here are illustrative test values, not material data.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from .params import ParamSet, ParamSpec
from .process import BeltStage, Options, RollStage, simulate
from .stack import StackSpec

TRUE_VALUES = {
    "mat.cathode.K": 0.0015, "mat.cathode.pc_in": 300.0, "mat.cathode.M_dense": 40000.0, "mat.cathode.n_el": 3.0,
    "mat.se.K": 0.0025, "mat.se.pc_in": 120.0, "mat.se.M_dense": 25000.0, "mat.se.n_el": 3.0,
    "mat.anode.K": 0.0020, "mat.anode.pc_in": 150.0, "mat.anode.M_dense": 15000.0, "mat.anode.n_el": 3.0,
    "foil.nicuni.M": 2.0e5,
    "glob.alpha": 0.04, "glob.Q": 30.0, "glob.psi_md": 0.08, "glob.psi_td": 0.0,
    "glob.psi_md_belt": 0.0, "glob.psi_td_belt": 0.0,
    "mach.M1.M_mill": 3000.0, "mach.M1.gap_offset": 5.0,
    "mach.M2.M_mill": 6000.0, "mach.M2.gap_offset": -3.0,
}

STACK = {
    "stack_id": "bicell_A",
    "note": "synthetic test stack: cathode / SE / anode / Ni-Cu-Ni / anode / SE / cathode (no outer Al)",
    "layers": [
        {"name": "cat_t", "kind": "porous", "material": "cathode", "areal_mass_g_m2": 250, "skeletal_density_g_cm3": 3.6, "D_in": 0.78},
        {"name": "se_t", "kind": "porous", "material": "se", "areal_mass_g_m2": 40, "skeletal_density_g_cm3": 1.86, "D_in": 0.80},
        {"name": "an_t", "kind": "porous", "material": "anode", "areal_mass_g_m2": 80, "skeletal_density_g_cm3": 2.2, "D_in": 0.70},
        {"name": "foil", "kind": "foil", "material": "nicuni", "thickness_um": 10},
        {"name": "an_b", "kind": "porous", "material": "anode", "areal_mass_g_m2": 80, "skeletal_density_g_cm3": 2.2, "D_in": 0.70},
        {"name": "se_b", "kind": "porous", "material": "se", "areal_mass_g_m2": 40, "skeletal_density_g_cm3": 1.86, "D_in": 0.80},
        {"name": "cat_b", "kind": "porous", "material": "cathode", "areal_mass_g_m2": 250, "skeletal_density_g_cm3": 3.6, "D_in": 0.78},
    ],
}
MACHINES = {"M1": 200.0, "M2": 300.0}


def true_params() -> ParamSet:
    ps = ParamSet()
    for k, v in TRUE_VALUES.items():
        ps.add(ParamSpec(k, v))
    return ps


def hidden_multiplier(kind: str, T_C: float, speed: float) -> float:
    return 1.0 + 0.12 / (1.0 + math.exp(-(T_C - 80.0) / 6.0))


def make_synthetic(out_dir: str | Path, n_records: int = 72, n_lots: int = 6, belt_fraction: float = 0.25,
                   section_fraction: float = 0.15, seed: int = 0, hidden: bool = True) -> dict:
    if isinstance(n_records, bool) or int(n_records) != n_records or n_records < 1:
        raise ValueError("n_records must be a positive integer")
    if isinstance(n_lots, bool) or int(n_lots) != n_lots or n_lots < 1:
        raise ValueError("n_lots must be a positive integer")
    if not 0 <= belt_fraction <= 1 or not 0 <= section_fraction <= 1:
        raise ValueError("Synthetic sampling fractions must be between zero and one")
    rng = np.random.default_rng(seed)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    spec = StackSpec.from_dict(STACK)
    ps = true_params()
    opt = Options(p_multiplier=hidden_multiplier if hidden else None)
    lot_shift = {f"L{i+1:02d}": rng.normal(0.0, 0.012) for i in range(n_lots)}
    rows = []
    for k in range(n_records):
        rid = f"R{k+1:04d}"
        lot = f"L{(k % n_lots) + 1:02d}"
        machine = "M1" if rng.random() < 0.7 else "M2"
        D_in = {l["name"]: float(np.clip(l["D_in"] + lot_shift[lot] + rng.normal(0, 0.006), 0.5, 0.95))
                for l in STACK["layers"] if l["kind"] == "porous"}
        mode = "force" if rng.random() < 0.6 else "gap"
        speed = float(rng.choice([0.5, 1.0, 2.0, 5.0]))
        temp = float(rng.choice([25.0, 60.0, 90.0, 120.0]))
        loads = sorted(rng.uniform([150, 350, 700], [400, 900, 1600]))
        stages = []
        for i, L in enumerate(loads):
            if mode == "force":
                stages.append(RollStage(machine, MACHINES[machine], "force", speed, temp, 100.0, line_load_set_N_mm=float(L)))
            else:
                gap = float(rng.uniform(*[(300, 330), (270, 305), (230, 280)][i]))
                stages.append(RollStage(machine, MACHINES[machine], "gap", speed, temp, 100.0, gap_set_um=gap))
        has_belt = rng.random() < belt_fraction
        if has_belt:
            stages.append(BeltStage("isobaric", float(rng.choice([10.0, 60.0, 300.0])), float(rng.choice([60.0, 100.0, 140.0])),
                                    belt_pressure_MPa=float(rng.uniform(150, 600))))
        sims = simulate(spec, stages, ps, D_in_override=D_in, opt=opt)
        inlet = sims[0]["inlet_HU"]
        sectioned = rng.random() < section_fraction
        for i, (st, o) in enumerate(zip(stages, sims)):
            r = {"record_id": rid, "stage_index": i + 1, "stack_id": "bicell_A", "width_mm": 100.0, "lot_id": lot,
                 "date": f"2026-{(k % 9) + 1:02d}-{(k % 27) + 1:02d}"}
            if isinstance(st, RollStage):
                r.update(stage_type="roll", machine_id=st.machine_id, roll_diameter_mm=st.roll_diameter_mm,
                         control_mode=st.control_mode, speed_m_min=st.speed_m_min, temp_C=st.temp_C,
                         gap_set_um=st.gap_set_um, line_load_set_N_mm=st.line_load_set_N_mm)
            else:
                r.update(stage_type="belt", belt_mode=st.belt_mode, belt_time_s=st.belt_time_s, temp_C=st.temp_C,
                         belt_pressure_MPa=st.belt_pressure_MPa)
            if i == 0:
                r["thickness_in_um"] = inlet + rng.normal(0, 1.5)
            if rng.random() < 0.9:
                r["thickness_out_um"] = o["thickness_out_um"] + rng.normal(0, 1.0)
            if isinstance(st, RollStage):
                if st.control_mode == "gap":
                    r["line_load_meas_N_mm"] = o["line_load_N_mm"] * (1 + rng.normal(0, 0.03))
                elif rng.random() < 0.5:
                    r["loaded_gap_um"] = o["H_min_um"] + rng.normal(0, 2.0)
            last = i == len(stages) - 1
            if last or (isinstance(st, RollStage) and i == 2):
                r["elong_md_cum"] = o["elong_md_cum"] + rng.normal(0, 5e-4)
            if last and sectioned:
                for l in STACK["layers"]:
                    if l["kind"] == "porous":
                        r[f"D_out_{l['name']}"] = o[f"D_{l['name']}"] + rng.normal(0, 0.01)
            rows.append(r)
    df = pd.DataFrame(rows)
    df.to_csv(out / "records_synthetic.csv", index=False)
    (out / "stacks_example.json").write_text(json.dumps({"stacks": [STACK]}, indent=2, ensure_ascii=False), encoding="utf-8")
    truth = {"params": TRUE_VALUES, "hidden_effect": "pressure gain 1 + 0.12/(1+exp(-(T-80)/6)) in every stage" if hidden else None,
             "synthetic": True, "seed": seed,
             "lot_shift_D_in": lot_shift}
    (out / "truth.json").write_text(json.dumps(truth, indent=2), encoding="utf-8")
    return {"records": str(out / "records_synthetic.csv"), "stacks": str(out / "stacks_example.json"),
            "n_rows": len(df), "n_records": n_records}
