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
    failed_cal = d / "calibration_failed.json"
    manifest_path = d / "model_manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("status") != "ready":
            md += [f"**현재 모델 상태: `{manifest.get('status', '미확인')}`. 성공한 모델이 준비되지 않았습니다.**", "",
                   "이전 보정·검증·최적화 파일은 현재 실행 결과로 합치지 않았습니다.", ""]
            if manifest.get("error"):
                md += [f"실패 사유: {manifest['error']}", ""]
            if manifest.get("status") == "failed" and failed_cal.exists():
                failed = json.loads(failed_cal.read_text(encoding="utf-8"))
                dg = failed.get("diagnostics", {})
                md += ["저장된 실패 보정 진단(현재 실패 사유는 위 상태 기록 참조):", "",
                       f"{dg.get('message', '상세 메시지 없음')}", "",
                       f"관측 {_fmt(dg.get('n_observations'))}개, 자유 파라미터 {_fmt(dg.get('n_free'))}개, "
                       f"MAP 계산 실패 기록 {_fmt(dg.get('failed_records_at_map'))}개.", ""]
            path = d / "report.md"
            path.write_text("\n".join(md), encoding="utf-8")
            return path
    if failed_cal.exists():
        md += ["**보정 실패 기록이 있습니다. 성공한 보정·실행 가능 조건으로 해석하지 마십시오.**", ""]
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
               f"관측 {dg['n_observations']}개, 자유 파라미터 {dg['n_free']}개, 정규화 χ²/관측 = {_fmt(dg.get('chi2_per_obs'))} "
               f"(1 근처면 노이즈 수준까지 설명, 크면 모델 불일치가 남음). 사후분포: {dg['posterior']}.", ""]
        success = dg.get("success") is True and not dg.get("failed_records_at_map", 0)
        md += [f"보정 성공: {'예' if success else '아니오 또는 미확인'}. {dg.get('message', '')}", ""]
        if not success:
            md += ["**보정이 확인되지 않았습니다. 아래 값은 검증된 보정 결과가 아닙니다.**", ""]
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
        rows = [[c, m["n"], "켜짐" if m["active"] else "꺼짐 (활성화 근거 불충분)", m["resid_rms"]]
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
        if not v.get("independent_validation", v.get("refit", False)):
            md += ["**조건부 진단: 전체 데이터로 보정한 파라미터를 재사용했습니다. 독립 교차검증 성능으로 해석하지 마십시오.**", ""]
        if not v.get("validation_complete", True):
            md += ["**검증 예측에 실패 또는 누락이 있습니다. 표의 오차는 계산 가능한 예측에 한정됩니다.**", ""]
    bm = d / "belt_map.csv"
    if bm.exists():
        b = pd.read_csv(bm)
        columns = ["belt_time_s", "belt_temp_C", "p_required_MPa", "target_met", "status", "candidate_status", "ood", "scenario"]
        rows = b.reindex(columns=columns).values.tolist()
        md += ["## 5. 벨트 요구 압력 맵", "", _table(rows, ["벨트 시간 s", "온도 °C", "필요 압력 MPa", "수치상 목표 충족", "계산 상태", "후보 상태", "OOD", "시나리오"]), "",
               "목표 충족은 모델 계산의 판정입니다. 압력 탐색은 목표 하한이 압력에 따라 단조 증가한다고 가정하며, 모든 후보는 FEM 또는 실험 확인이 필요합니다.", ""]
    opt = d / "optimize.json"
    if opt.exists():
        o = json.loads(opt.read_text(encoding="utf-8"))
        md += ["## 6. 최적화", "", f"후보 상태: `{o.get('candidate_status', '미확인')}`. "
               f"최적화 수렴: {'예' if o.get('optimizer_converged') is True else '아니오 또는 미확인'}. "
               f"{o.get('optimizer_message', '')}", "",
               "수치상 제약 충족은 실행 추천을 뜻하지 않습니다. OOD·미수렴·불완전 불확도 표본 여부와 실험 검증이 필요합니다.", ""]
        md += [f"수치상 제약 충족: {'예' if o['feasible'] else '아니오'}, 목적함수 {_fmt(o.get('objective'))}", "",
               _table([[k, v] for k, v in o["best"].items()], ["변수", "값"]), "",
               _table([[r["constraint"], r["value"], r["limit"], "충족" if r["ok"] else "위반", r.get("ood", False)] for r in o["constraints"]],
                      ["제약", "값(신뢰수준 반영)", "한계", "판정", "OOD"]), ""]
    md += ["---", "이 리포트의 모든 수치는 L0 축약모델의 가정(층별 동일 압력, 전단·마찰 무시, 경험적 연신 분배)에 기반합니다. "
           "OOD로 표시된 예측은 기록 범위 밖의 외삽이므로 FEM 또는 실험으로 확인하십시오."]
    path = d / "report.md"
    path.write_text("\n".join(md), encoding="utf-8")
    return path
