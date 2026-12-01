import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rollpress_sim.config import load_config, params_from_dict  # noqa: E402
from rollpress_sim.data import infer_D_in, load_dataset  # noqa: E402
from rollpress_sim.discrepancy import Discrepancy  # noqa: E402
from rollpress_sim.process import BeltStage, RollStage, hitchcock_C, rate_factor, simulate  # noqa: E402
from rollpress_sim.stack import StackSpec, StackState  # noqa: E402
from rollpress_sim.synthetic import STACK, make_synthetic, true_params  # noqa: E402

SPEC = StackSpec.from_dict(STACK)


def roll(**kw):
    d = dict(machine_id="M1", roll_diameter_mm=200.0, control_mode="force", speed_m_min=1.0, temp_C=25.0, width_mm=100.0)
    d.update(kw)
    return RollStage(**d)


def test_hitchcock_matches_doc_table():
    C = hitchcock_C(2.1e5, 0.3)
    for F, dh, ratio in [(500, 20, 1.55), (1000, 20, 2.10), (1000, 10, 3.21)]:
        assert round(1 + C * F / (dh / 1000), 2) == ratio


def test_rate_factor_behaviour():
    assert rate_factor(0.05, 25, 0.0, 30) == 1.0
    assert rate_factor(60, 25, 0.04, 0) > rate_factor(0.05, 25, 0.04, 0)
    assert rate_factor(1, 120, 0.04, 30) > rate_factor(1, 25, 0.04, 30)


def test_areal_mass_is_conserved():
    outs = simulate(SPEC, [roll(line_load_set_N_mm=400), roll(line_load_set_N_mm=1200),
                           BeltStage("isobaric", 60, 100, belt_pressure_MPa=600)], true_params())
    for o in outs:
        assert o["mass_balance_error"] < 1e-12


def test_force_control_hits_target_and_gap_follows_gauge_meter():
    ps = true_params()
    o = simulate(SPEC, [roll(line_load_set_N_mm=800)], ps)[0]
    assert o["line_load_N_mm"] == pytest.approx(800, rel=1e-6)
    g = simulate(SPEC, [roll(control_mode="gap", gap_set_um=280.0)], ps)[0]
    m = ps.machine("M1")
    expect = 280.0 + m["gap_offset"] + g["line_load_N_mm"] * 100.0 / m["M_mill"]
    assert g["H_min_um"] == pytest.approx(expect, abs=1e-3)


def test_preconsolidation_memory():
    ps = true_params()
    a = simulate(SPEC, [roll(line_load_set_N_mm=1200), roll(line_load_set_N_mm=300)], ps)
    # the weaker second pass stays below p_c: no further densification
    for n in SPEC.porous_names:
        assert a[1][f"D_{n}"] == pytest.approx(a[0][f"D_{n}"], abs=1e-12)
    b = simulate(SPEC, [roll(line_load_set_N_mm=300), roll(line_load_set_N_mm=1200)], ps)
    assert b[1]["D_se_t"] > b[0]["D_se_t"]


def test_density_monotone_in_belt_pressure():
    ps = true_params()
    D = [simulate(SPEC, [BeltStage("isobaric", 60, 80, belt_pressure_MPa=p)], ps)[0]["D_se_t"] for p in (100, 300, 600, 900)]
    assert all(np.diff(D) >= -1e-12)


def test_isochoric_matches_isobaric():
    ps = true_params()
    iso = simulate(SPEC, [BeltStage("isobaric", 60, 80, belt_pressure_MPa=500)], ps)[0]
    cho = simulate(SPEC, [BeltStage("isochoric", 60, 80, belt_gap_um=iso["H_min_um"])], ps)[0]
    assert cho["peak_pressure_MPa"] == pytest.approx(500, rel=1e-3)


def test_infer_D_in_reproduces_thickness():
    st = StackState(SPEC, true_params())
    target = st.HU() * 1.03
    D = infer_D_in(SPEC, target, {})
    st2 = StackState(SPEC, true_params(), D)
    assert st2.HU() == pytest.approx(target, rel=1e-9)


def test_discrepancy_switches_off_on_pure_noise():
    rng = np.random.default_rng(0)
    n = 120
    fr = pd.DataFrame({"x1": rng.normal(size=n), "x2": rng.normal(size=n), "lot_id": [f"L{i % 6}" for i in range(n)],
                       "sim_thickness_out_um": 300.0})
    fr["thickness_out_um"] = 300.0 + rng.normal(0, 1.0, n)
    d = Discrepancy(["x1", "x2"], ["thickness_out_um"], min_points=10).fit(fr, groups="lot_id")
    assert not d.models["thickness_out_um"].active


def test_calibration_recovers_parameters(tmp_path):
    from rollpress_sim.calibrate import calibrate
    make_synthetic(tmp_path / "data", n_records=24, n_lots=4, seed=3, hidden=False)
    cfg_text = (ROOT / "examples" / "config_example.toml").read_text(encoding="utf-8")
    p = tmp_path / "cfg.toml"
    p.write_text(cfg_text, encoding="utf-8")
    cfg = load_config(p)
    for name, s in cfg.params.specs.items():  # free only a few parameters for speed
        s.free = name in {"mat.se.K", "mat.cathode.K", "mat.anode.K", "mach.M1.M_mill", "glob.psi_md"}
    truth = true_params().values()
    for name, s in cfg.params.specs.items():
        if not s.free and name in truth:
            s.value = truth[name]
    ds = load_dataset(tmp_path / "data" / "records_synthetic.csv", tmp_path / "data" / "stacks_example.json", True)
    res = calibrate(cfg, ds, n_jobs=1, max_nfev=30, verbose=False)
    est = res.params(cfg.params).values()
    for n in ["mat.se.K", "mat.cathode.K", "mat.anode.K", "mach.M1.M_mill", "glob.psi_md"]:
        assert est[n] == pytest.approx(truth[n], rel=0.15), n
