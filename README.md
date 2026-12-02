# 전고체 바이셀 롤프레스 시뮬레이션

치밀화도와 연신률을 다루는 **3단 바이셀 압연의 설계·조사 자료와 실행 가능한 L0 축약모델**입니다. 벨트프레스 예제와 외부 FEM 결과 연결을 포함합니다.

**현재 상태:** 제공된 `rollpress_sim.zip`의 코드를 검토·수정하여 보정, 로트별 검증, 예측, 최적화 기능을 추가했습니다. **실제 FEM/DEM 솔버나 실험으로 검증된 바이셀 예측 모델은 아닙니다.** 예제 수치는 모두 합성값입니다.

- [반제품 선압연 → 바이셀 압연: 실행·상태 전달·다음 단계](docs/PREPRESS_TO_BICELL.md)
- [설치·실행 안내](README_SIM.md)
- [Sobol 2,048개 공정 이력 검증](docs/SOBOL_VALIDATION_2026-12-02.md)
- [코드 재점검·추가 수정 내역 (v0.1.2)](docs/CODE_RECHECK_2026-12-02.md)
- [최초 코드 검토 내역](docs/CODE_REVIEW_2026-12-01.md)
- [롤 3단 설정](examples/config_three_rolls.toml) / [롤 3단 + 벨트 설정](examples/config_example.toml)

    python -m pip install -e ".[dev]"
    python -m pytest -q tests
    python -m rollpress_sim all --config examples/config_three_rolls.toml --n-jobs 1

기존 `docs/SSB_SIMULATION_INPUT_SCHEMA.json`은 상세 FEM 설계를 위한 개념 입력 정의이며, Python 패키지는 `README_SIM.md`의 CSV·적층 JSON·설정 TOML 형식을 사용합니다. 아래 12월 1일 조사 문서는 당시 설계 기록으로 보존합니다.

## 확정된 적층 구조

위에서 아래로:

    양극
    고체전해질
    음극
    Ni / Cu / Ni foil
    음극
    고체전해질
    양극

구성 전극은 이미 코팅되고 어느 정도 압축된 상태입니다. 바이셀 전체의 이전 가압·접합 상태는 별도로 확인해야 합니다. 적층 순서가 대칭이어도 상하 두께·물성·초기 상태까지 대칭이라고 가정하지 않습니다.

## 주요 자료

| 파일 | 내용 |
|---|---|
| [조사 보고서 HTML](docs/SSB_3STAGE_SIMULATION_2026-12-01.html) | 적층도, FEM/DEM 도입 판단, 20개 후보, 논문 활용, 검증 순서 |
| [현재 확정 조건](docs/SSB_CONFIRMED_SCOPE.json) | 사용자 확인 사항과 미확정 입력. 실행용 solver deck은 아님 |
| [입력 스키마 1.2](docs/SSB_SIMULATION_INPUT_SCHEMA.json) | 층별 상태, Ni/Cu/Ni, 계면, 3단 이력 및 벨트 확장 |
| [코드·모듈 조사](docs/SSB_SIMULATION_REPOS.json) | 저장소·문서 링크, 기능, 라이선스 확인 내용과 적용 한계 |
| [논문 근거](docs/SSB_SIMULATION_PAPER_EVIDENCE.json) | 13편의 기존 추출 근거, DOI·페이지·원문 SHA256 |
| [인계 요약](docs/SSB_SIMULATION_CONTEXT.txt) | 확정 목표와 다음 단계 |
| [상세 맥락](docs/SSB_SIMULATION_CONTEXT_DETAIL.txt) | 기존 자료와 모델링 근거 |

GitHub에서 HTML 링크를 열면 소스가 표시됩니다. **저장소를 내려받은 뒤 <code>docs/SSB_3STAGE_SIMULATION_2026-12-01.html</code>을 브라우저로 열면** 적층도와 검색·필터를 사용할 수 있습니다. HTML과 함께 JSON/TXT 파일도 같은 docs 폴더에 유지하세요. 별도 서버나 외부 JavaScript 라이브러리는 필요하지 않습니다.

## 모델링 방향

1. 실험으로 보정한 **전체 적층 FEM**을 우선합니다. 각 전극·전해질의 압축/복원, 변형 가능한 중앙 Ni–Cu–Ni foil, 실제 계면과 이송 조건을 포함합니다.
2. 1단에서 생긴 밀도·소성변형·경화·잔류응력·회복 상태를 다음 단으로 전달합니다.
3. **각 층의 치밀화와 전체·층별 연신을 구분**합니다. 총두께 감소만으로 각 층의 상대밀도를 결정할 수 없습니다.
4. DEM은 입자 접촉·재배열·손상을 추가로 조사할 때 사용합니다. FEM과 DEM 모두 재료 실험에 의한 보정·검증이 필요합니다.
5. 벨트프레스는 압력·온도·체류·회복 이력을 가진 후속 단계로 확장합니다.

## 구현 전 남은 입력

- 바깥 양극의 Al foil 포함 여부와 실제 롤 접촉면·보호재
- 각 층 두께·조성·현재 밀도와 재압축/제하 데이터
- Ni/Cu/Ni 각 층의 두께·물성, 계면 접합 상태
- 실제 3단 설비 구성, 갭/하중·속도·온도·이송/지지 조건
- 단품 바이셀인지 연속 웹인지, 단간 시간과 회복 조건

미확정 값은 null/unknown으로 남겨 두며, 문헌 수치를 사용자 재료의 기본값으로 사용하지 않습니다.

## 문헌과 외부 코드

논문 PDF는 [기존 비공개 문헌 저장소](https://github.com/Hwiho/battery-electrode-calendering-papers)에 별도로 보관합니다. 이 저장소에는 원문 PDF와 외부 솔버 소스를 복제하지 않았습니다.

근거 JSON의 <code>file: null</code>은 PDF가 이 저장소에 없다는 뜻입니다. original_library_relative_path, SHA256, DOI와 출판사 링크는 원문 식별을 위해 보존했습니다. 외부 코드의 라이선스·검증 범위는 조사 데이터와 각 원 저장소를 확인하세요.

PACKAGE_MANIFEST.json에 원본 산출물과 저장소용 사본의 SHA256 및 링크 변경 내역을 기록했습니다.

확인 기준일: 2026-12-01.
