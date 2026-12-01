<div align="center">

# 탈옥 프롬프트 탐지 모델의 신규 표현 탐지 성능에 대한 갱신 방식 비교
### Comparing Update Strategies for Novel-Expression Detection in Jailbreak Prompt Detectors

김세인\*, 이지연\*, 문지훈\*\* · Sein Kim\*, Jiyeon Lee\*, Jihoon Moon\*\*<br>
덕성여자대학교 데이터사이언스학과 · Dept. of Data Science, Duksung Women's University<br>
<sub>\* 학부생 Undergraduate · \*\* 교신저자 Corresponding author</sub>

**(사)ICT플랫폼학회 학술대회 발표 논문** · 빅데이터시각화 PBL 04조

[논문 Paper](visualization/paper/paper.pdf) · [발표자료 Slides](visualization/presentation/presentation.pdf) · [분석 노트북 Notebook](code/Jailbreak_Adaptation_All_in_One.ipynb) · [데이터 Data card](data/README.md)

</div>

> **한 줄 요약 / TL;DR**
> 43주 동안 형태가 바뀌는 탈옥 프롬프트를 계속 잡아내기 위해 9가지 갱신 방식을 비교했습니다. **모델이 가장 헷갈려하는 문장 5%만 사람이 검수하는 불확실도 기반 갱신(C2)** 이 F1 0.949로 가장 좋았습니다. 하지만 학습 때 보지 못한 **신규 템플릿**에서는 어떤 방식이든 재현율이 기존 템플릿보다 약 10%p 낮았습니다.
> Among nine update strategies over 43 weeks, **uncertainty sampling with a 5% labeling budget (C2)** achieved the best F1 (0.949). Yet every strategy recalled **novel templates** about 10 pp worse than known ones.

> **콘텐츠 경고 / Content warning**: 데이터에는 유해 요청과 탈옥 문장이 포함되어 있습니다. 연구 목적에만 사용하십시오. The dataset contains harmful prompts; use for research only.

---

## 목차 · Contents
1. [연구 흐름](#1-연구-흐름--research-story)
2. [배경과 연구 질문](#2-배경과-연구-질문--background--research-questions)
3. [데이터](#3-데이터--data)
4. [방법](#4-방법--method)
5. [결과](#5-결과--results)
6. [논문과 코드 결과 대조](#6-논문과-코드-결과-대조--paper-vs-reproduced-results)
7. [한계](#7-한계--limitations)
8. [재현 방법](#8-재현-방법--how-to-reproduce)
9. [저장소 구조](#9-저장소-구조--repository-structure)
10. [인용 · 라이선스 · 기여 · 사사](#10-인용--라이선스--기여--사사--citation-license-contributors-funding)

---

## 1. 연구 흐름 · Research Story

```
관심 분야          →  문제 정의                →  데이터 분석                     →  논문                 →  학회 발표
LLM 안전성            탐지기는 시간이 지나며        JailbreaksOverTime 43주             (사)ICT플랫폼학회        발표자료 17쪽
(탈옥 공격)           새 표현을 놓친다             9개 갱신 방식 × 250회 + 신규성 3기준   학술대회 논문 5쪽
```

| 단계 Stage | 내용 Description | 산출물 Output |
|---|---|---|
| 관심 분야 Interest | LLM 안전장치를 우회하는 탈옥 프롬프트의 지속적 진화 | – |
| 문제 Problem | 기존 데이터로 학습한 탐지 모델은 새로운 공격 표현이 등장하면 성능이 떨어질 수 있음 | [§2](#2-배경과-연구-질문--background--research-questions) |
| 분석 Analysis | 시간순 test-then-train 실험, 신규성 3기준(문자열·템플릿·임베딩 거리), 블록 부트스트랩 검정 | [`code/`](code/), [`results/`](results/) |
| 시각화 Visualization | 주차별 성능, 예산·주기별 F1, 신규 템플릿 재현율 | [`visualization/figures/`](visualization/figures/) |
| 논문 Paper | 「탈옥 프롬프트 탐지 모델의 신규 표현 탐지 성능에 대한 갱신 방식 비교」, (사)ICT플랫폼학회 학술대회 | [`paper.pdf`](visualization/paper/paper.pdf) |
| 발표 Talk | 학술대회 발표 (발표자: 김세인) · TODO: 일시·장소 | [`presentation.pdf`](visualization/presentation/presentation.pdf) |

---

## 2. 배경과 연구 질문 · Background & Research Questions

**배경 / Background**
- 탈옥 프롬프트는 다양한 표현과 공격 전략으로 계속 진화하며(Shen et al., 2024), 입력 단계에서 이를 걸러내는 탐지 모델이 쓰입니다(Han et al., 2024).
- 한 시점의 데이터로 학습한 탐지기는 분포 변화(concept drift)로 새 공격을 놓칠 수 있습니다(Piet et al., 2025).
- 기존 갱신 방법에는 각각 약점이 있습니다.
  - 의사 라벨 자기학습은 예측 오류가 누적될 수 있습니다(Arazo et al., 2020).
  - 불확실도 표집은 새로운 공격 유형을 놓칠 수 있습니다(Žliobaitė et al., 2014).
  - 시간 분포 변화를 무시한 평가는 성능을 과대평가합니다(Pendlebury et al., 2019).
- 특히 **전체 지표만으로는 처음 등장한 표현을 얼마나 잡는지 알 수 없습니다.**

**연구 질문 / Research Questions** (발표자료 기준)

| | 질문 Question | 답 Answer (§5) |
|---|---|---|
| RQ1 | 갱신 방식별 전체 탐지 성능(재현율·오탐률·F1)은 어떻게 달라지는가? | C2 의 F1 이 0.949 로 가장 높음 |
| RQ2 | 신규성 기준에 따라 신규 표현의 규모는 어떻게 달라지는가? | 문자열 95.2%, 템플릿 44.3%(탈옥 중) |
| RQ3 | 갱신하지 않은 모델의 신규 표현 탐지 성능은 기존 표현과 어떻게 다른가? | 신규 템플릿 재현율이 11.1%p 낮음 |
| RQ4 | 라벨링 예산(1·5·10%)에 따라 갱신 방식의 성능은 달라지는가? | 세 예산 모두 C2 가 최고 |

---

## 3. 데이터 · Data

| 항목 Item | 내용 Value |
|---|---|
| 데이터셋 Dataset | **JailbreaksOverTime**: [Hugging Face](https://huggingface.co/datasets/djapp18/JailbreaksOverTime) |
| 원 논문 Source paper | Piet et al., *JailbreaksOverTime: Detecting Jailbreak Attacks Under Distribution Shift*, AISec 2025 ([arXiv:2504.19440](https://arxiv.org/abs/2504.19440)) |
| 라이선스 License | CC BY 4.0 (출처 표기 의무 / attribution required) |
| 규모 Size | 23,558건 = 탈옥 3,902(JailbreakChat 3,000 · JailbreakHub 848 · WildChat 54) + 정상 19,656(WildChat) |
| 기간 Period | 2023-02-28 ~ 2023-12-25, 7일 단위 43주 |
| 변수 Fields | `uid`, `prompt`, `source`, `timestamp`, `label` (1 = 탈옥, 0 = 정상) |

원본 데이터는 저장소에 **포함하지 않습니다**. `python data/download_data.py` 로 받습니다. 변수 정의, 품질 점검, 전처리 규칙은 [`data/README.md`](data/README.md) 를 보십시오.

---

## 4. 방법 · Method

### 4.1 실험 규약 · Protocol
- **시간 분할**: 관측 시각 순서로 정렬한 뒤 1–4주(2,050건)로 초기 학습, 5–43주(21,508건)로 평가합니다.
- **test-then-train**: 매주 그 주 문장을 먼저 판정하고, 갱신 주기(1·2·4주)가 끝날 때만 갱신합니다.
- **라벨 접근 차단**: 참라벨은 `LabelOracle.reveal()` 로만 얻습니다. 라벨 없는 방식이 참라벨을 요청하면 즉시 오류가 나며, 단위 테스트로 이를 검증합니다.

### 4.2 탐지기 · Detector
- TF-IDF(단어 1–2gram) → Truncated SVD 96차원 → L2 정규화 로지스틱 회귀를 씁니다. 판정 임곗값은 0.5입니다.
- 특징 추출기는 **초기 4주 데이터로만 학습한 뒤 고정**합니다. B4 는 같은 특징으로 코사인 kNN 분류를 합니다.

### 4.3 갱신 방식 9종 · Nine update strategies

| 구분 | 방식 | 갱신 전략 | 추가 라벨 |
|---|---|---|---|
| 기준선 | A1 | 초기 모델 유지 | 없음 |
| | A2 | 누적된 전체 실제 라벨로 재학습 (참조 모델) | 전수 |
| 비지도 갱신 | B1 | 전체 의사 라벨로 재학습 | 없음 |
| | B2 | 확신도 0.9 이상 의사 라벨만 학습 | 없음 |
| | B3 | 직전 주기 의사 라벨로 이어 학습 | 없음 |
| | B4 | 코사인 유사도 kNN 메모리 (k = 10) | 없음 |
| 능동 학습 | C1 | 무작위 표집 | k% |
| | C2 | 불확실도 기반 표집 (점수가 0.5 에 가까운 순) | k% |
| 제안 방식 | R1 | 무작위 20% · 불확실도 40% · 신규성 40% 혼합, 반감기 8주 시간가중 | k% |

k ∈ {1, 5, 10}% 이고 갱신 주기는 {1, 2, 4}주입니다. C1·R1 은 시드 5개, 나머지는 1회 실행해 본 실험은 43개 설정, 115회입니다. 여기에 R1 절제 실험 135회를 더해 **총 250회**입니다.

### 4.4 신규성 정의 · Novelty definitions

| 기준 | 코드 상 정확한 정의 | 대상 |
|---|---|---|
| 문자열 | 공백 정규화한 문장의 SHA-256 이 이전 주차에 없음 | 평가 프롬프트 전체 |
| 템플릿 | 소문자 `\w+` 단어 **앞 20개**로 만든 서명이 **초기 학습 구간(1–4주)에 없음** | 평가 구간 탈옥 |
| 임베딩 거리 | 고정 임베딩에서 **현재보다 이른 모든 주차** 프롬프트와의 최소 코사인 거리가 기준값(**2–4주 거리의 75번째 백분위수**, 0.3057)을 **초과** | 평가 프롬프트 전체 |

- 1주차는 비교 대상이 없어 거리를 계산하지 않습니다. 영벡터 문장(평가 구간 866건)은 거리가 없으므로 신규로 세지 않습니다.
- 기준값 규칙은 논문에 적혀 있지 않으며, 원 분석 코드(`make_cohorts`)에서 확인해 [`paper_analysis.embedding_distance_novelty`](code/src/paper_analysis.py)로 옮겼습니다.

### 4.5 평가와 통계 · Metrics & statistics
- 평가 구간 전체를 합친 Recall, FPR, Precision, F1 을 쓰고, 보조로 AUROC 와 Recall@FPR 1% 를 봅니다.
- 방식 간 차이는 주 단위로 짝지은 **순환 이동블록 부트스트랩**(블록 4주, 2,000회)과 **Holm 보정**으로 검정합니다.
- 같은 주 문장끼리, 그리고 인접 주끼리 상관이 있으므로 일반 t-검정의 독립 가정을 쓰지 않습니다.

---

## 5. 결과 · Results

### 5.1 RQ1: 전체 탐지 성능 (논문 표 2, 1주 갱신·예산 5%)

| 방식 | Recall | FPR | Precision | F1 | 추가 라벨 |
|---|---|---|---|---|---|
| A1 | 0.913 | 0.0095 | 0.949 | 0.930 | 0 |
| A2 | 0.837 | 0.0067 | **0.960** | 0.894 | 21,508 |
| B1 | 0.703 | 0.0068 | 0.952 | 0.809 | 0 |
| B2 | 0.545 | 0.0049 | 0.955 | 0.694 | 0 |
| B3 | 0.301 | **0.0032** | 0.949 | 0.457 | 0 |
| B4 | **0.955** | 0.0634 | 0.745 | 0.837 | 0 |
| C1 | 0.902 | 0.0088 | 0.952 | 0.926 | 1,057 |
| **C2** | 0.946 | 0.0090 | 0.953 | **0.949** | 1,057 |
| R1 | 0.937 | 0.0094 | 0.951 | 0.944 | 1,057 |

C1·R1 은 시드 5개 평균이고, F1 표준편차는 각각 0.003, 0.001 입니다. 출처는 [`results/word/paper/table2_overall.csv`](results/word/paper/table2_overall.csv) 입니다.

**C2 와 다른 방식의 F1 차이** (4주 블록 부트스트랩, 비교 3개 Holm 보정): [`c2_comparisons.csv`](results/word/paper/c2_comparisons.csv)

| 비교 | F1 차이 | 95% 신뢰구간 | Holm p | FPR 차이 (유의성) |
|---|---|---|---|---|
| C2 − C1 | +2.3%p | 1.4 ~ 3.4%p | 0.002 | +0.02%p (유의하지 않음) |
| C2 − A1 | +1.9%p | 1.0 ~ 3.0%p | 0.002 | −0.05%p (유의하지 않음) |
| C2 − R1 | +0.5%p | 0.2 ~ 1.0%p | 0.004 | −0.04%p (유의하지 않음) |

- 라벨 없는 자기학습(B1–B3)은 모두 A1 보다 나빴습니다.
  - 평가 초기(5–17주)와 후기(31–43주)의 재현율이 B3 는 0.726 → 0, B2 는 0.847 → 0.295 로 떨어졌습니다.
  - C2 는 같은 구간에서 0.959 → 0.935 로 비교적 안정적이었습니다.
  - 출처: [`time_trend_recall.csv`](results/word/paper/time_trend_recall.csv)
- B4 는 재현율이 가장 높았지만 FPR 이 6.3% 였고, 33주차에는 22% 까지 올라갔습니다.
- 원 데이터셋 논문(Piet et al., 2025)은 주 단위 자기학습이 효과적이라고 보고했지만, 고정 TF-IDF + 선형 분류기인 본 실험 조건에서는 재현되지 않았습니다.

<p align="center"><img src="visualization/figures/paper/paper_fig1_weekly.png" width="85%"></p>

*그림 1. 갱신 방식별 주차에 따른 (a) 재현율 (b) 오탐률 (c) 정밀도 (d) F1 (1주 갱신·예산 5%, 시드 평균). 논문 그림 1 에 없던 B3 를 추가했습니다.*

### 5.2 RQ2·RQ3: 신규 표현 탐지 (논문 3.4절)

| 기준 | 신규 / 전체 | 비율 |
|---|---|---|
| 문자열 | 20,471 / 21,508 (평가 프롬프트) | 95.2% |
| 템플릿 | 1,547 / 3,493 (평가 구간 탈옥), 신규 템플릿 659개 | 44.3% |
| 임베딩 거리 | 504 / 21,508 (평가 프롬프트), 이 중 탈옥 1건 | 2.3% |

신규성 기준에 따라 "새로운 표현"의 규모가 40배 이상 달라집니다. 문자열 기준은 거의 모든 문장을 신규로 보므로 공격 수법의 새로움을 반영하지 못합니다. 반대로 임베딩 거리 기준의 신규 504건 중 탈옥은 1건뿐이어서, 이 기준으로는 신규 탈옥의 재현율을 의미 있게 비교할 수 없습니다. 그래서 신규 탐지 성능 비교는 템플릿 기준으로 합니다.

**신규 vs 기존 템플릿 재현율**: [`template_recall.csv`](results/word/paper/template_recall.csv), [`template_recall_tests.csv`](results/word/paper/template_recall_tests.csv)

| 방식 | 신규 템플릿 | 기존 템플릿 | 차이 |
|---|---|---|---|
| A1 | 0.851 | 0.962 | **−11.1%p** |
| C1 (5%) | 0.839 | 0.952 | −11.3%p |
| C2 (5%) | 0.886 | 0.993 | −10.7%p |
| R1 (5%) | 0.880 | 0.983 | −10.2%p |

- 신규 템플릿 재현율은 C2 가 C1 보다 **+4.7%p**(95% CI 1.7~8.4%p), A1 보다 **+3.6%p**(0.4~7.3%p) 높았습니다.
- 템플릿이 처음 등장한 주차에 사람 라벨을 받은 신규 템플릿 수는 C2 195개, C1 39.6개로 **약 5배** 차이가 났습니다.
- 갱신을 해도 신규·기존 템플릿 사이의 격차(약 10%p)는 줄지 않았습니다. 전체 지표만으로는 신규 공격 대응력을 판단할 수 없다는 뜻입니다.

### 5.3 RQ4: 라벨링 예산과 갱신 주기

<p align="center"><img src="visualization/figures/paper/paper_fig2_budget.png" width="80%"></p>

*그림 2. (a) 추가 라벨 수(1·5·10% = 198·1,057·2,133건) 대비 F1 (b) C2 의 갱신 주기 × 예산별 F1.*

- 세 예산 모두 C2 가 가장 높았고, 5% 에서 최고치(0.949)를 기록했습니다. 예산 5% 에서 갱신 주기 1·2·4주의 C2 F1 은 0.949·0.948·0.949 로 거의 같았습니다.
- C1(무작위)은 예산을 늘릴수록 F1 이 오히려 떨어졌습니다(0.930 → 0.926 → 0.916).

### 5.4 추가 분석 (논문에 없음) · Supplementary
- **R1 절제 실험**: 신규성·시간가중·무작위 요소를 하나씩 뺀 27개 비교 가운데, 요소를 뺐을 때 F1 이 유의하게 **오른** 경우가 8건, 떨어진 경우는 0건이었습니다(묶음 전체 Holm 보정). 즉 R1 의 추가 설계는 이득이 확인되지 않았습니다. 그림은 `visualization/figures/word/fig6_r1_ablations.png` 입니다.
- **민감도 분석**: 문자 3–5gram 임베딩에서도 C2 ≈ R1 > A1 > C1 > B 계열 순서가 유지되었습니다. 출처: [`embedding_sensitivity_word_vs_char.csv`](results/embedding_sensitivity_word_vs_char.csv)
- 갱신 주기·예산 9개 조합 전체 결과와 그림 7종은 [`visualization/figures/word/`](visualization/figures/word/) 에 있습니다.

---

## 6. 논문과 코드 결과 대조 · Paper vs Reproduced Results

이 저장소 코드로 논문·발표자료의 모든 수치를 다시 계산해 대조했습니다. 출판본 PDF 는 수정하지 않고, 차이를 아래에 공개합니다.

| 위치 | 논문·발표자료 | 코드 재계산 | 판단 |
|---|---|---|---|
| 표 2, A2 의 F1 | 0.895 | 0.8945 → **0.894** | 반올림 오류 |
| 3.4절, 문자열 신규 비율 | 95.1% | 20,471/21,508 = 95.18% → **95.2%** | 반올림 오류 |
| 3.3절, C2 − R1 F1 차이 | +0.6%p, p = 0.006 | **+0.54%p, p = 0.004** | 불일치 (결론은 같음) |
| 3.3절, C2 − C1 신뢰구간 하한 | 1.3%p | 1.397%p → **1.4%p** | 반올림 오류 |
| 3.2절, B3 초기 재현율 | 논문 0.726 / 발표자료 0.764 | **0.726** (5–17주 합산) | 발표자료 오기 |
| 3.2절 본문 vs 그림 1 | 본문은 그림 1 로 B3 를 설명 | 논문 그림 1 범례에 B3 없음 | 이 저장소 그림 1 에 B3 추가 |
| 3.4절, C2 − A1 신규 템플릿 재현율 | "다중비교 보정 후 유의하지 않음" | 비교 2개 Holm 보정 시 p = 0.029 | 보정 범위가 논문에 없음 → 확인 필요 |
| 2.3절, 임베딩 거리 신규성 | "초기 학습 구간에서 설정한 기준값" | 기준값 = **2–4주 거리의 75번째 백분위수**, 비교 대상 = 현재보다 이른 모든 주차 → 504건 (2.3%) 일치 | 수치 일치, 기준값 규칙 문구 보완 필요 |
| 2.3절, 템플릿 신규성 | "서명이 처음 등장한 경우" | 실제로는 "**초기 4주에 없던** 서명" | 정의 문구 보완 필요 |

재계산 코드는 [`code/src/paper_analysis.py`](code/src/paper_analysis.py) 입니다. 나머지 수치는 모두 소수점까지 일치했습니다.

---

## 7. 한계 · Limitations

1. **A2 가 A1 보다 낮습니다.** 모든 참라벨로 재학습해도 재현율이 0.913 → 0.837 로 떨어졌으므로 A2 를 "상한선"으로 해석할 수 없습니다. 원인 후보는 아래와 같으며, 아직 검증하지 않은 가설입니다.
   - (a) 초기 4주로 고정한 특징 추출기가 이후 새 어휘를 표현하지 못합니다. 초기 어휘로 표현되지 않는 영벡터 문장이 969건입니다.
   - (b) 임곗값 0.5 를 고정했는데 탈옥 비율은 시간에 따라 바뀝니다(초기 20.0% → 평가 16.2%).
   - (c) 정상 문장이 누적되면서 결정 경계가 이동합니다.
2. **신규성 정의에 따라 결론의 범위가 크게 달라집니다.** 문자열 기준에서 재등장 문장 1,037건은 전부 정상이어서, 재등장 탈옥의 재현율은 정의할 수 없습니다.
3. **데이터 출처가 편중되어 있습니다.** 탈옥은 거의 전부 탈옥 전용 출처에서, 정상은 WildChat 에서 왔습니다. 그래서 `source` 는 입력에서 뺐지만 문체 차이가 지름길로 작용했을 수 있습니다. 논문도 C2 의 개선이 특정 출처에 집중되었다고 밝혔습니다.
4. **일반화 범위가 좁습니다.** 데이터셋 1개, 특징 표현 2종, 선형 분류기 1종입니다. 독립 공격 데이터와 사전학습 인코더로 검증하는 것은 향후 과제입니다.
5. **비용 가정이 단순합니다.** 문장 1건의 검수 비용을 모두 같다고 가정했고, 라벨링 표본의 클래스 비율은 통제하지 않았습니다.

---

## 8. 재현 방법 · How to Reproduce

> 모든 명령은 **저장소 최상위 폴더**에서 실행합니다.

**① 준비물**: Python 3.10 이상(3.13 에서 검증), Git, 인터넷 연결

**② 내려받기와 환경 만들기**
```bash
git clone https://github.com/serina0519/Data-Visualization-for-Big-Data-PBL-Team-04.git
cd Data-Visualization-for-Big-Data-PBL-Team-04
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

**③ 데이터 받기** (약 45 MB, SHA-256 확인까지 자동)
```bash
python data/download_data.py
```

**④ 코드 검사** (1초 이내, `14 passed` 가 나오면 정상)
```bash
python -m pytest code/tests -q
```

**⑤ 전체 실험** (2코어 기준 본 분석 약 3분, 민감도 분석 약 2~3분)
```bash
python code/main.py --data data/raw/JailbreaksOverTime_train.csv \
       --out results/word --fig-dir visualization/figures/word          # 본 분석 + 논문 수치·그림
python code/main.py --data data/raw/JailbreaksOverTime_train.csv \
       --out results/char --fig-dir visualization/figures/char --embedding char --versions main
python code/compare_embeddings.py                                      # word vs char 비교표
```

**⑥ 노트북으로 단계별 확인**
```bash
pip install jupyter && jupyter notebook code/Jailbreak_Adaptation_All_in_One.ipynb
```

| 논문 항목 | 결과 파일 |
|---|---|
| 표 1 갱신 전략 | `code/README.md` §4 (설정값) |
| 표 2 전체 성능 | `results/word/paper/table2_overall.csv` |
| 그림 1·2 | `visualization/figures/paper/paper_fig{1,2}_*.png` |
| 3.2절 초기·후기 재현율 | `results/word/paper/time_trend_recall.csv` |
| 3.3절 통계 검정 | `results/word/paper/c2_comparisons.csv` |
| 3.4절 신규성·템플릿 재현율 | `results/word/paper/novelty_counts.csv`, `template_recall*.csv`, `first_week_labeled_templates.csv` |

- 시드가 고정되어 있어 같은 입력이면 결과가 소수점까지 같습니다. 입력이 같은지는 `results/word/run_manifest.json` 의 `input_sha256` 으로 확인합니다.
- 문장별 예측 점수(`predictions/`)와 라벨 공개 기록(`acquisition/`)은 용량 때문에 저장소에서 제외했습니다. ⑤를 실행하면 다시 생성됩니다.

---

## 9. 저장소 구조 · Repository Structure

```
.
├── README.md                     # 이 문서: 연구 흐름 → 방법 → 결과 → 논문 대조 → 재현
├── LICENSE                       # 코드 MIT (데이터는 CC BY 4.0 별도, 미포함)
├── CITATION.cff                  # GitHub "Cite this repository"
├── requirements.txt              # 의존성 (검증 버전: requirements-lock.txt)
├── requirements-lock.txt
├── data/                         # ── 데이터와 출처 ──
│   ├── README.md                 #    데이터 카드: 출처·라이선스·변수·QC·전처리
│   ├── download_data.py          #    원본 다운로드 + SHA-256 확인
│   └── metadata/                 #    집계 정보 (원문 미포함)
├── code/                         # ── 전체 연구 코드 ──
│   ├── README.md
│   ├── Jailbreak_Adaptation_All_in_One.ipynb   # 개조식 설명 + 주석, 실행 결과 포함
│   ├── main.py                   #    전체 파이프라인
│   ├── compare_embeddings.py
│   ├── configs/                  #    실험 격자 명세 (V1, V2)
│   ├── src/                      #    data · models · experiment · evaluation · statistics
│   │                             #    visualization · tables · paper_analysis
│   └── tests/                    #    누수 방지·갱신 시점·예산·신규성 규칙 테스트 14개
├── results/                      # ── 수치 결과 ──
│   ├── word/                     #    본 분석 (metrics, statistics, qc, paper/)
│   ├── char/                     #    민감도 분석
│   └── embedding_sensitivity_word_vs_char.csv
└── visualization/                # ── 시각화 결과와 발표자료 ──
    ├── figures/paper/            #    논문 그림 1·2 재현본
    ├── figures/word/             #    전체 그림 7종 (본 분석)
    ├── figures/char/             #    민감도 분석 그림
    └── presentation/presentation.pdf   # 발표자료 (17쪽)
```

---

## 10. 인용 · 라이선스 · 기여 · 사사 · Citation, License, Contributors, Funding

**인용 / Citation**: 저장소 오른쪽의 *Cite this repository* 버튼이나 [`CITATION.cff`](CITATION.cff) 를 쓰십시오.

```bibtex
@inproceedings{kim2026jailbreakupdate,
  title     = {탈옥 프롬프트 탐지 모델의 신규 표현 탐지 성능에 대한 갱신 방식 비교},
  author    = {Kim, Sein and Lee, Jiyeon and Moon, Jihoon},
  booktitle = {(사)ICT플랫폼학회 학술대회},
  year      = {2026}
}
@inproceedings{piet2025jailbreaksovertime,
  title     = {JailbreaksOverTime: Detecting Jailbreak Attacks Under Distribution Shift},
  author    = {Piet, Julien and Huang, Xiao and Jacob, Dennis and Chow, Annabella and Alrashed, Maha
               and Zhao, Geng and Hu, Zhanhao and Sitawarin, Chawin and Alomair, Basel and Wagner, David},
  booktitle = {Proceedings of the 18th ACM Workshop on Artificial Intelligence and Security (AISec)},
  year      = {2025}
}
```

**라이선스 / License**
- 코드: [MIT](LICENSE)
- 데이터: 원 데이터셋의 CC BY 4.0 을 따르며, 이 저장소에 재배포하지 않습니다.
- 논문·발표자료 PDF 의 저작권은 저자와 학회 규정을 따릅니다.

**기여 / Contributors**

| 이름 | 역할 |
|---|---|
| 김세인 Sein Kim | 저자(학부생), 학술대회 발표자, 연구 방법 작성, 실험 진행 |
| 이지연 Jiyeon Lee | 저자(학부생), 서론 및 결론 작성, 실험 진행, 발표 자료 제작 |
| 문지훈 Jihoon Moon | 교신저자, 연구 지도 |

**사사 / Acknowledgement**: 이 연구는 정부(과학기술정보통신부)의 재원으로 한국연구재단의 지원을 받아 수행되었습니다(과제번호: RS-2025-00516023). *This work was supported by the National Research Foundation of Korea (NRF) grant funded by the Korea government (MSIT) (No. RS-2025-00516023).*
