# 코드 안내 · Code Guide

## 1. 파일 구성 · Files

```
code/
├── Jailbreak_Adaptation_All_in_One.ipynb  # 개조식 설명 셀 + 주석 코드 셀 (9개 장)
├── main.py                 # 전체 파이프라인: 검증 → 임베딩 → 250회 실험 → 지표 → 통계 → 그림·표
├── compare_embeddings.py   # word vs char 민감도 비교표
├── configs/
│   ├── version1.json       # V1: 기준·라벨 없음·소량 라벨 방식 34개 설정 / 70회
│   └── version2.json       # V2: 제안 방식 R1 9개 설정 / 45회
├── src/
│   ├── data.py             # 입력 검증, 주차 부여, QC, 초기 4주 고정 임베딩
│   ├── models.py           # 가중 L2 로지스틱 회귀(자체 구현), 코사인 kNN 메모리
│   ├── experiment.py       # 설정 격자, LabelOracle(라벨 접근 차단), 시간순 학습 루프, R1 선택 규칙
│   ├── evaluation.py       # 주차별·전체·층화 지표, AUROC, Recall@FPR
│   ├── statistics.py       # 짝지은 순환 이동블록 부트스트랩, Holm 보정
│   ├── visualization.py    # 그림 1–6 (300 DPI PNG + PDF)
│   ├── tables.py           # 표 1(main_table), 민감도 표, 그림 7(신규성), 묶음 전체 Holm 보정
│   └── paper_analysis.py   # 논문 표 2·그림 1·2·3.2–3.4절 수치 재현 (템플릿 신규성 포함)
└── tests/
    ├── test_label_access.py       # 라벨 없는 방식이 참라벨을 못 보게 막는지
    ├── test_prequential_order.py  # "먼저 평가, 나중 학습" 순서와 갱신 시점
    └── test_budget_accounting.py  # R1 의 세 선택 묶음이 겹치지 않고 예산과 정확히 같은지, Holm 보정의 단조성
```

`configs/*.json` 은 사람이 읽기 위한 명세이며, 실제 격자는 `src/experiment.py` 의 `grid()` 가 만듭니다(두 내용은 같습니다).

## 2. 설정 이름 읽는 법 · Setting names

`R1_p2_b05_no_novelty` = 방식 **R1**, 갱신 주기 **2주**(p2), 라벨 예산 **5%**(b05), 절제 변형 **신규성 제거**.
결과 파일의 `_s3` 는 시드 3 을 뜻합니다.

## 3. 고정 하이퍼파라미터 · Fixed hyperparameters

| 이름 | 값 | 위치 |
|---|---|---|
| 초기 학습 구간 | 1–4주 | `experiment.run_one` |
| 임베딩 | TF-IDF 단어 1–2gram, 최대 25,000, min_df 2 → SVD 96 → L2 | `data.embed` |
| 로지스틱 회귀 L2 | 0.001 (절편 제외) | `models.LogisticDetector` |
| 판정 임계값 | 0.5 | `evaluation.THRESHOLD` |
| B2 확신도 임계 τ | 0.9 | `run_one(tau)` |
| B4 이웃 수 k | 10 | `run_one(k)` |
| R1 배분 | 무작위 20% / 불확실도 40% / 신규성 나머지 | `experiment.ALLOCATION` |
| R1 시간가중 반감기 | 8주 (초기 4주 라벨은 가중 1 유지) | `run_one(half_life)` |
| 시드 | C1·R1: 0–4, 그 외 0 | `experiment.SEEDS` |
| 부트스트랩 | 2,000회, 블록 2·4·8주, seed 12345 | `statistics` |

모든 값은 결과를 보기 전에 고정했으며, 미래 라벨로 튜닝하지 않았습니다.

## 4. 원본 코드와 달라진 점 · Changes from the original team code

결과 수치는 바뀌지 않았습니다. 수정 후 전체 실험을 다시 돌려 `main_table`, `setting_summary`, `weekly_metrics`, `paired_block_bootstrap` 이 원래 값과 소수점까지 같은지 확인했습니다.

- `main.py`: 기본 경로를 `results/`, `visualization/` 구조에 맞춤, `--fig-dir` 추가, 실행 기록에 절대경로 대신 상대경로 저장, `--skip-runs` 때 실행 기록을 덮어쓰지 않음, 한/영 주석 추가
- `src/tables.py` 신설: 원래 코드로는 만들 수 없던 `main_table.csv`, `embedding_sensitivity_word_vs_char.csv`, 신규성 그림을 코드로 재현
- 신규성 그림 수정: 재등장 문장에 탈옥이 0건이라 비어 있던 Recall 막대 대신 "(a) 신규 문장 Recall + (b) 신규/재등장 FPR" 로 변경
- `visualization.make_all`: 그림 저장 폴더 지정 인자 추가
- 그림 PDF 의 생성일 메타데이터를 비워 다시 실행해도 파일이 바이트 단위로 같게 함
- `paper_analysis.py` 신설: 논문의 템플릿 신규성(소문자 `\w+` 앞 20단어, 초기 4주에 없는 서명), C2 비교 검정, 그림 1·2 를 코드로 재현. 임베딩 거리 신규성(504건)은 기준값 규칙이 논문에 없어 재현하지 못함
- `tables.family_holm` 신설: R1 비교·절제 실험의 Holm 보정이 설정 1개 단위로만 적용되던 문제를 보완한 보충 표(`p_holm_family`) 생성. 원래 `p_holm` 열은 논문과 맞추기 위해 그대로 둠
