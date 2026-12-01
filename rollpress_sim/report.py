"""Markdown report (Korean) collecting audit, calibration, validation, belt map and optimisation."""
from __future__ import annotations

import json
import math
from pathlib import Path

import pandas as pd

VERDICT_KO = {"determined_by_data": "기록으로 결정됨", "partly_determined": "부분적으로 결정됨",
              "prior_dominated": "기록으로 결정 안 됨 (prior 의존)"}


def _fmt(v, nd=4):
    if v is None or (isinstance(v, float) and not math.isfinite(v)):
        return "–"
    if isinstance(v, float):
        return f"{v:.{nd}g}"
    return str(v)


def _table(rows: list[list], header: list[str]) -> str:
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    out += ["| " + " | ".join(_fmt(x) for x in r) + " |" for r in rows]
    return "\n".join(out)


def write_report(out_dir: str | Path) -> Path:
    d = Path(out_dir)
    md = ["# 롤프레스 L0 하이브리드 모델 리포트", ""]
    audit = d / "audit.json"
    if audit.exists():
        a = json.loads(audit.read_text(encoding="utf-8"))
        md += ["## 1. 데이터 점검", "",
               f"기록 {a['n_records']}건, 단 {a['n_stage_rows']}행, 로트 {a['n_lots']}개.", ""]
        md += [_table([[k, v] for k, v in a["observation_counts"].items()], ["관측 컬럼", "개수"]), ""]
        if a.get("warnings"):
            md += ["**주의**", ""] + [f"- {w}" for w in a["warnings"]] + [""]
    cal = d / "calibration.json"
    if cal.exists():
        c = json.loads(cal.read_text(encoding="utf-8"))
        dg = c["diagnostics"]
        md += ["## 2. 보정 결과", "",
               f"관측 {dg['n_observations']}개, 자유 파라미터 {dg['n_free']}개, 정규화 χ²/관측 = {dg['chi2_per_obs']:.2f} "
               f"(1 근처면 노이즈 수준까지 설명, 크면 모델 불일치가 남음). 사후분포: {dg['posterior']}.", ""]
        ident = {p["name"]: p for p in c["identifiability"]["parameters"]}
        rows = []
        for t in c["table"]:
            i = ident.get(t["name"], {})
            rows.append([t["name"], t["map"], f"{_fmt(t['ci95'][0])} – {_fmt(t['ci95'][1])}", t.get("unit", ""),
                         i.get("shrink_ratio"), VERDICT_KO.get(i.get("verdict"), "")])
        md += [_table(rows, ["파라미터", "MAP", "95% 구간", "단위", "사후/사전 폭", "판정"]), ""]
        sc = c["identifiability"].get("strong_correlations", [])
        if sc:
            md += ["강한 상관(서로 맞바꿀 수 있는 파라미터 쌍): " + ", ".join(f"{s['a']}↔{s['b']} (r={s['r']:.2f})" for s in sc), ""]
        md += ["사전/사후 폭 비가 0.7을 넘는 파라미터는 기록으로 정해지지 않았습니다. 이 파라미터부터 표적 실험이나 확실한 사전정보로 채우십시오.", ""]
    disc = d / "discrepancy_summary.json"
    if disc.exists():
        s = json.loads(disc.read_text(encoding="utf-8"))
        rows = [[c, m["n"], "켜짐" if m["active"] else "꺼짐 (그룹 CV에서 이득 없음)", m["resid_rms"]]
                for c, m in s["fitted"].items()]
        md += ["## 3. 불일치 항(δ)", "", _table(rows, ["출력", "점 수", "δ 상태", "L0 잔차 RMS"]), ""]
        if s.get("skipped"):
            md += ["학습하지 않은 출력: " + ", ".join(f"{k} ({v})" for k, v in s["skipped"].items()), ""]
    val = d / "validation.json"
    if val.exists():
        v = json.loads(val.read_text(encoding="utf-8"))
        rows = []
        for col, m in v["metrics"].items():
            rows.append([col, m["L0_only"].get("rmse"), m["L0_plus_delta"].get("rmse"), m["L0_plus_delta"].get("coverage90"),
                         m["data_only_baseline"].get("rmse"), m.get("ood_fraction_observed_rows")])
        md += ["## 4. 그룹 교차검증", "",
               f"분할 기준 `{v['group_by']}`, {v['n_splits']}겹, 폴드마다 재보정: {v['refit']}.", "",
               _table(rows, ["출력", "L0 RMSE", "L0+δ RMSE", "L0+δ 90% 구간 포함률", "데이터 전용 RMSE", "OOD 비율"]), "",
               "90% 구간 포함률이 0.9보다 많이 낮으면 불확도가 과소평가된 것입니다. L0+δ가 데이터 전용 모델보다 못하면 물리모델 구조부터 다시 보십시오.", ""]
    bm = d / "belt_map.csv"
    if bm.exists():
        b = pd.read_csv(bm)
        rows = b[["belt_time_s", "belt_temp_C", "p_required_MPa", "p_equivalent_MPa", "preroll_max_pc_MPa", "scenario"]].values.tolist()
        md += ["## 5. 벨트 요구 압력 맵", "", _table(rows, ["벨트 시간 s", "온도 °C", "필요 압력 MPa", "등가 압력 MPa", "사전압연 p_c MPa", "시나리오"]), ""]
    opt = d / "optimize.json"
    if opt.exists():
        o = json.loads(opt.read_text(encoding="utf-8"))
        md += ["## 6. 최적화", "", f"가능해 여부: {'예' if o['feasible'] else '아니오'}, 목적함수 {o['objective']:.4g}", "",
               _table([[k, v] for k, v in o["best"].items()], ["변수", "값"]), "",
               _table([[r["constraint"], r["value"], r["limit"], "충족" if r["ok"] else "위반", r.get("ood", False)] for r in o["constraints"]],
                      ["제약", "값(신뢰수준 반영)", "한계", "판정", "OOD"]), ""]
    md += ["---", "이 리포트의 모든 수치는 L0 축약모델의 가정(층별 동일 압력, 전단·마찰 무시, 경험적 연신 분배)에 기반합니다. "
           "OOD로 표시된 예측은 기록 범위 밖의 외삽이므로 FEM 또는 실험으로 확인하십시오."]
    path = d / "report.md"
    path.write_text("\n".join(md), encoding="utf-8")
    return path
