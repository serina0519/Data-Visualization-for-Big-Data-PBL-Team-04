# 코드 안내 · Code Guide

## 1. 어디서부터 보면 되나요? · Where to start

| 목적 | 열 파일 |
|---|---|
| 연구 전체를 설명과 함께 따라가기 | [`Jailbreak_Adaptation_All_in_One.ipynb`](Jailbreak_Adaptation_All_in_One.ipynb) — 실행 결과가 저장되어 있어 GitHub 에서 바로 읽힙니다 |
| 논문 결과를 처음부터 다시 만들기 | `main.py` — 실행 명령은 최상위 [README §7](../README.md#7-재현-방법--how-to-reproduce) |
| 특정 계산이 어떻게 되는지 확인 | `src/` 의 해당 모듈 (아래 표) |
| 논문 숫자가 어디서 나왔는지 확인 | `src/paper_analysis.py` → 결과는 `results/word/paper/` |
| 실험 규칙이 지켜지는지 확인 | `tests/` → `python -m pytest code/tests -q` |

## 2. 파일 구성 · Files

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
│   └── paper_analysis.py   # 논문 표 2·그림 1·2·3.2–3.4절 수치 재현 (템플릿·임베딩 거리 신규성 포함)
└── tests/
    ├── test_label_access.py       # 라벨 없는 방식이 참라벨을 못 보게 막는지
    ├── test_prequential_order.py  # "먼저 평가, 나중 학습" 순서와 갱신 시점
    ├── test_budget_accounting.py  # R1 의 세 선택 묶음이 겹치지 않고 예산과 정확히 같은지, Holm 보정의 단조성
    └── test_embedding_novelty.py  # 임베딩 거리 신규성: 이전 주차만 참조, 영벡터 제외, 2–4주 75백분위수 기준값
```

`configs/*.json` 은 사람이 읽기 위한 명세이며, 실제 격자는 `src/experiment.py` 의 `grid()` 가 만듭니다(두 내용은 같습니다).

## 3. 설정 이름 읽는 법 · Setting names

`R1_p2_b05_no_novelty` = 방식 **R1**, 갱신 주기 **2주**(p2), 라벨 예산 **5%**(b05), 절제 변형 **신규성 제거**.
결과 파일의 `_s3` 는 시드 3 을 뜻합니다.

## 4. 고정 하이퍼파라미터 · Fixed hyperparameters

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
