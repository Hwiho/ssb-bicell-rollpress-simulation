import json
from pathlib import Path

import pandas as pd

from rollpress_sim.cli import main
from rollpress_sim.config import load_config
from rollpress_sim.synthetic import make_synthetic, true_params


def test_cli_three_roll_pipeline_and_partial_fem_roundtrip(tmp_path):
    source = Path(__file__).resolve().parents[1]
    make_synthetic(tmp_path / "data", n_records=9, n_lots=3, hidden=False)
    cfg = load_config(source / "examples" / "config_three_rolls.toml").raw
    cfg["data"].update(records="data/records_synthetic.csv", stacks="data/stacks_example.json")
    cfg["output"] = {"dir":"out"}
    truth = true_params().values()
    for name, spec in cfg["params"].items():
        spec["free"] = False
        spec["value"] = truth.get(name, spec["value"])
    cfg["calibration"].update(n_samples=2, max_nfev=2)
    cfg["discrepancy"].update(min_points=1000)
    cfg["validation"].update(n_splits=3, n_samples=2)
    cfg["optimize"].update(maxiter=1, popsize=2, n_samples=1, n_samples_final=1)
    config = tmp_path / "config.json"
    config.write_text(json.dumps(cfg), encoding="utf-8")
    main(["all", "--config",str(config), "--quiet", "--n-jobs","1"])
    for name in ["audit.json","calibration.json","validation.json","optimize.json","report.md"]:
        assert (tmp_path / "out" / name).exists()
    assert not (tmp_path / "out" / "belt_map.csv").exists()
    main(["fem-export","--config",str(config),"--n","6"])
    doe = pd.read_csv(tmp_path / "out" / "fem" / "fem_doe.csv")
    results = doe.loc[doe["stage_index"] == 3, ["run_id","stage_index"]].copy()
    # Synthetic stand-in exercises only the connector, not an actual FEM solver.
    results["fem_thickness_out_um"] = doe.loc[doe["stage_index"] == 3,"L0_thickness_out_um"].to_numpy() * 1.01
    path = tmp_path / "synthetic_fem_results.csv"
    results.iloc[::-1].to_csv(path,index=False)
    main(["fem-import","--config",str(config),"--results",str(path)])
    main(["fem-import","--config",str(config),"--results",str(path)])
    conditions = tmp_path / "data" / "records_synthetic.csv"
    main(["predict","--config",str(config),"--conditions",str(conditions),"--n-samples","1"])
    pred = pd.read_csv(tmp_path / "out" / "predictions.csv")
    assert pred["sim_ok"].all()
    assert "fem_thickness_out_um__mean" in pred
    assert pred.loc[pred["stage_index"] == 1,"fem_thickness_out_um__ood"].all()
