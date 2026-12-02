"""Small standalone report for the direct prepress workflow."""
from html import escape
import math
from pathlib import Path


def _number(value, percent=False):
    if value is None or not math.isfinite(float(value)):
        return "—"
    return f"{float(value) * (100 if percent else 1):.4f}" + ("%" if percent else "")


def _table(headers, rows):
    return "<table><thead><tr>" + "".join(f"<th>{escape(str(x))}</th>" for x in headers) + "</tr></thead><tbody>" + "".join(
        "<tr>" + "".join(f"<td>{escape(str(x))}</td>" for x in row) + "</tr>" for row in rows) + "</tbody></table>"


def write_prepress_report(out, result=None, status="ready", error=None):
    body = "<h1>반제품 선압연 → 바이셀 압연</h1>"
    if status != "ready":
        body += f"<p>실행 상태: {escape(status)}. 현재 실행의 완료된 결과가 없습니다.</p>"
        if error:
            body += f"<pre>{escape(error)}</pre>"
    else:
        body += "<p>설정한 물성을 그대로 사용한 L0 계산입니다. 이 실행은 물성 보정이나 실험 검증을 수행하지 않습니다. 예제 설정은 합성값입니다.</p>"
        body += "<h2>1. 선압연 후 완전히 제하한 상태</h2>"
        rows, density_rows = [], []
        for name, artifact in result["components"].items():
            s = artifact["prepress_summary"]
            rows.append([name, _number(s["inlet_thickness_um"]), _number(s["outlet_thickness_um"]),
                         _number(s["thickness_reduction_fraction"], True), _number(s["elong_md_increment"], True),
                         _number(s["elong_td_increment"], True)])
            initial = {l["name"]: l for l in artifact["input_stack"]["layers"]}
            for layer in artifact["stack"]["layers"]:
                if layer["kind"] == "porous":
                    density_rows.append([name, layer["name"], _number(initial[layer["name"]]["D_in"],True),
                        _number(layer["D_in"],True), _number(layer["pc_in_MPa"]), _number(layer["areal_mass_g_m2"])])
        body += _table(["반제품", "입력 두께 μm", "출력 두께 μm", "감소율", "추가 MD 연신", "추가 TD 연신"], rows)
        body += _table(["반제품", "층", "입력 상대밀도", "선압연 후 상대밀도", "등가 압밀 이력 MPa", "현재 면밀도 g/m²"], density_rows)
        body += "<p>상대밀도는 치밀화 상태이며, 총두께 감소율과 다릅니다. 등가 압밀 이력은 마지막 롤 압력과도 다를 수 있습니다.</p>"
        a = result.get("assembly")
        if a:
            body += "<h2>2. 조립 후 바이셀 압연</h2>"
            body += f'<p>두께 {_number(a["inlet"]["HU"])} → {_number(a["outlet"]["HU"])} μm / 조립 이후 MD 연신 {_number(a["outlet"]["elong_md_cum"], True)} / TD 연신 {_number(a["outlet"]["elong_td_cum"], True)}</p>'
            body += _table(["단", "공정", "출력 두께 μm", "입력 폭 mm", "출력 폭 mm", "최대압력 MPa"], [
                [o["stage_index"], o["stage_type"], _number(o["thickness_out_um"]), _number(o["width_in_mm"]),
                 _number(o["width_out_mm"]), _number(o["peak_pressure_MPa"])] for o in a["stage_outputs"]])
            body += _table(["층 (위→아래)", "조립시 상대밀도", "최종 상대밀도", "최종 두께 μm", "기존 MD 연신", "재료 기준 누적 MD 연신"], [
                [r["layer"], _number(r["D_in"],True), _number(r["D_out"],True), _number(r["thickness_out_um"]),
                 _number(r["prior_elong_md"],True), _number(r["material_origin_elong_md"],True)] for r in a["layers"]])
        body += "<h2>해석 범위와 결과 사용</h2><p>누적 연신은 같은 재료점의 배율을 곱해 계산합니다. 서로 다르게 선압연한 층은 시작 기준이 다르므로 하나의 누적 연신률로 합치지 않습니다. 조립 중 변형은 없고 모든 층은 압연 중 같은 면내 추가 연신을 갖는다고 가정합니다.</p>"
        body += "<p>현재 모델에는 계면 미끄럼·접합·손상, 잔류응력, foil 소성, 지연 회복이 없습니다. 개별 시트의 실제 지지체와 음극 선압연 구조를 확인하고 물성을 보정해야 실제 공정 비교에 사용할 수 있습니다.</p>"
        body += "<p>재사용: *_state.json. 전체 데이터: prepress_result.json. 층별 이력: layer_history.csv. 완료 여부와 파일 일치: prepress_manifest.json.</p>"
    html = '<!doctype html><html lang="ko"><meta charset="utf-8"><title>선압연–바이셀 결과</title><style>body{font-family:system-ui,sans-serif;max-width:1180px;margin:36px auto;padding:0 20px;line-height:1.7;color:#172b3a}h1,h2{color:#12556b}table{border-collapse:collapse;width:100%;margin:22px 0;font-size:14px}th,td{padding:10px;border:1px solid #ccd9df;text-align:right}th{background:#e7f0f4}td:first-child,th:first-child{text-align:left}pre{white-space:pre-wrap}p{max-width:1050px}</style><body>' + body + '</body></html>'
    path = Path(out) / "prepress_report.html"
    path.write_text(html, encoding="utf-8")
    return path
