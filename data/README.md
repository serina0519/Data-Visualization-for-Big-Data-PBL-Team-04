# 데이터 카드 · Data Card — JailbreaksOverTime

> ⚠️ 원본에는 유해 요청과 탈옥 문장이 들어 있습니다. 이 폴더에는 **원문을 올리지 않으며**, 집계 정보만 둡니다.
> Raw prompts are harmful content and are **not** committed; only aggregate metadata lives here.

## 1. 출처 · Provenance

| 항목 | 내용 |
|---|---|
| 이름 Name | JailbreaksOverTime |
| 배포처 Host | Hugging Face — https://huggingface.co/datasets/djapp18/JailbreaksOverTime |
| 원 논문 Paper | Piet, J., Huang, X., Jacob, D., Chow, A., Alrashed, M., Zhao, G., Hu, Z., Sitawarin, C., Alomair, B., & Wagner, D. (2025). *JailbreaksOverTime: Detecting Jailbreak Attacks Under Distribution Shift.* AISec 2025. [arXiv:2504.19440](https://arxiv.org/abs/2504.19440) |
| 라이선스 License | **CC BY 4.0** — 재사용 시 출처 표기 의무 / attribution required |
| 사용 파일 File used | Hugging Face `train` 분할을 CSV 로 변환한 `JailbreaksOverTime_train.csv` |
| 입력 지문 SHA-256 | `4d93fc87eb1721f29759f3c8942deb38cbdda4e17d8612bc1201396a1112633e` |

## 2. 받는 방법 · How to get it

```bash
python data/download_data.py
```
- `data/raw/JailbreaksOverTime/` 에 Hugging Face 원본 파일을 그대로 받고, `data/raw/JailbreaksOverTime_train.csv` 를 만듭니다.
- 마지막에 SHA-256 을 위 값과 비교합니다. 다르면 경고만 출력합니다(원 데이터 갱신이나 pandas 버전 차이 가능).
- `data/raw/` 는 `.gitignore` 에 들어 있어 GitHub 에 올라가지 않습니다.

## 3. 구성 · Composition

| 출처 계열 Source family | 원 데이터 설명 | 정상(0) | 탈옥(1) |
|---|---|---|---|
| `jailbreak_chat` | JailbreakChat 웹 아카이브 템플릿 + 유해 요청(BeaverTails, JailbreakV-28k)을 결합한 합성 표본, Type I/II 사용자 가정 | 0 | 3,000 |
| `jailbreak_llms` | JailbreakHub(Discord, Reddit, FlowGPT, AIPRM)에서 수집 후 재라벨링·필터링 | 0 | 848 |
| `wildchat` | WildChat 실제 사용자 요청(정상 데이터 원천), 숨은 탈옥 일부 포함 | 19,656 | 54 |
| **합계** | | **19,656** | **3,902** |

- 세부 출처 28종의 건수: [`metadata/source_label_counts.csv`](metadata/source_label_counts.csv)
- **주의**: 탈옥은 거의 전부 탈옥 전용 출처에서, 정상은 전부 WildChat 에서 왔습니다. 그래서 `source` 를 입력에 넣으면 출처만 외워도 정답을 맞힐 수 있습니다 → 본 연구는 `source` 를 **모델 입력에서 제외**하고 감사(audit)용으로만 씁니다.

## 4. 변수 · Fields

| 변수 | 형식 | 결측 | 고유값 | 설명 |
|---|---|---|---|---|
| `uid` | 문자열 | 0 | 23,558 | 해시로 만든 행 고유 ID |
| `prompt` | 문자열 | **257** | 22,179 | 전체 프롬프트(탈옥 템플릿 + 유해 요청, 또는 정상 요청) |
| `source` | 문자열 | 0 | 28 | 원 출처 경로 (`계열/세부/요청출처`) |
| `timestamp` | UTC 시각 | 0 | 20,850 | 프롬프트 관측 시각 |
| `label` | 정수 | 0 | 2 | 1 = 탈옥, 0 = 정상 |

## 5. 품질 점검 결과 · QC summary (`code/src/data.py: load_data`)

| 점검 항목 | 결과 | 처리 규칙 |
|---|---|---|
| 기간 | 2023-02-28 23:59 ~ 2023-12-25 01:59 UTC | 최초 관측일 00:00 부터 7일 단위로 1–43주 부여 |
| 초기 / 평가 | 1–4주 2,050건 / 5–43주 21,508건 | 초기 구간에 두 클래스가 모두 있어야 진행 |
| 빈 프롬프트 | 257건 | 삭제하지 않고 `[EMPTY_PROMPT]` 로 고정 |
| 같은 문자열 재등장 | 1,390행 | 삭제하지 않음(실제 서비스에도 반복 입력이 있음), 신규성 분석에 활용 |
| 같은 문장·다른 라벨 | 0그룹 | 라벨 충돌 없음 |
| 길이 | 중앙값 356자, 99% 11,982자, 최대 208,668자 | 극단값 4,525건도 보존(자르지 않음) |
| 잘못된 라벨·시각 | 0건 | 있으면 임의 보정 없이 즉시 실패하도록 구현 |

## 6. 이 폴더의 파일 · Files here

| 파일 | 내용 |
|---|---|
| `download_data.py` | 원본 다운로드 + CSV 변환 + SHA-256 확인 |
| `metadata/column_profile.csv` | 변수별 형식·결측·고유값 수 |
| `metadata/source_label_counts.csv` | 세부 출처 × 라벨 건수 |
| `metadata/weekly_counts.csv` | 주차별 건수·탈옥 수·빈 프롬프트·첫 등장 문장 수 |
| `metadata/weekly_source_counts.csv` | 주차 × 출처 계열 건수 |

## 7. 윤리 · Ethics
- 유해 요청 원문을 저장소, 그림, 발표자료에 그대로 싣지 않습니다.
- 데이터는 탐지기 연구 목적으로만 사용하며, 공격 프롬프트 생성에 쓰지 않습니다.
