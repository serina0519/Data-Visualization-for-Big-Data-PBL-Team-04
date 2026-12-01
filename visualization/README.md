# 시각화 결과와 발표자료 · Figures, Paper & Slides

| 폴더 | 내용 |
|---|---|
| `figures/paper/` | **논문 그림 1·2 재현본** (`code/src/paper_analysis.py`) |
| `figures/word/` | 본 분석 그림 1–7 (단어 임베딩, 예산 10% 기준 포함 전체) |
| `figures/char/` | 민감도 분석 그림 1–7 (문자 임베딩) — 부록용 |
| `paper/` | 학술대회 논문 PDF (연락처 쪽 삭제 공개본) + 정오표 |
| `presentation/` | 발표자료 PDF (중복 쪽 정리본) + 정오표 |

## 논문 그림 · Paper figures

| 논문 | 파일 | 내용 |
|---|---|---|
| 그림 1 | `figures/paper/paper_fig1_weekly` | 1주 갱신·예산 5% 의 주차별 재현율·오탐률·정밀도·F1 (논문에 없던 B3 추가) |
| 그림 2 | `figures/paper/paper_fig2_budget` | (a) 추가 라벨 수 대비 F1, (b) C2 의 갱신 주기 × 예산 F1 |

## 전체 그림 목록 · All figures (`figures/word/`, `figures/char/`)

| 번호 | 파일 | 무엇을 보여주나 | 읽는 법 |
|---|---|---|---|
| 1 | `fig1_data_overview` | 주차별 프롬프트 수와 출처 구성 | 분포 변화가 실제로 있는지 확인 |
| 2 | `fig2_weekly_metrics_p{1,2,4}_b10` | 방식별 주차 Recall·FPR·Precision·F1 (예산 10%) | 선이 시간에 따라 무너지는지 확인. B3 Precision 이 끊기는 구간은 탈옥 판정이 0건이라 값이 없는 것 |
| 3 | `fig3_labels_vs_performance` | 추가 사람 라벨 수 대비 성능 | 같은 라벨 수에서 위에 있을수록 효율적 |
| 4 | `fig4_paired_differences_vs_A1` | A1 대비 차이와 95% 부트스트랩 신뢰구간 | 막대가 0 을 넘지 않으면 차이가 유의하지 않음 |
| 5 | `fig5_per_source_metrics` | 출처 계열별 Recall·FPR | 특정 출처에서만 약한 방식 확인 |
| 6 | `fig6_r1_ablations` | R1 구성요소 제거 실험 (시드 5개 평균 ± 표준편차) | 표준편차는 시드 변동만 반영 |
| 7 | `fig7_novel_vs_repeated` | (a) 신규 문장 Recall, (b) 신규 vs 재등장 정상 문장 FPR | 재등장 문장 1,037건은 모두 정상 → Recall 비교 불가 |

- 형식: 300 DPI PNG(발표·웹) + 벡터 PDF(논문 삽입, 확대해도 깨지지 않음)
- 모든 그림은 `code/main.py` 가 생성합니다. 그림만 다시 만들려면 `--skip-runs` 를 붙여 실행합니다.
- 그림 1–6 은 그림 안에 "Figure N." 제목이 들어 있습니다. 논문에서는 캡션과 번호가 겹치지 않게 주의하십시오.
