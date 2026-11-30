"""
JailbreaksOverTime 데이터셋 다운로드 스크립트 / Dataset download script

사용 방법 / Usage (저장소 최상위 폴더에서 / from the repository root)
    python data/download_data.py

수행 내용 / What it does
1. 필요한 패키지(pandas) 확인 및 자동 설치
2. 데이터셋 파일 목록 조회 후 data/raw/JailbreaksOverTime/ 에 다운로드
   - 압축 전송을 사용하지 않는 표준 라이브러리(urllib)로 받으므로
     huggingface_hub / httpx 의 압축 해제 오류(output_buffer_limit)의 영향을 받지 않습니다.
3. 받은 파일을 pandas 로 읽어 data/raw/JailbreaksOverTime_train.csv 로 저장하고 기본 정보를 출력
4. 저장한 CSV 의 SHA-256 을 논문 실험에 쓴 값과 비교(다르면 경고만 출력)

data/raw/ 는 .gitignore 로 GitHub 에 올라가지 않습니다. 원본은 항상 이 스크립트로 받습니다.
data/raw/ is git-ignored; always fetch the raw data with this script.

라이선스 / License: CC BY 4.0 (원 데이터셋 기준). 출처 표기 의무가 있습니다.

데이터셋: https://huggingface.co/datasets/djapp18/JailbreaksOverTime
"""

import importlib
import json
import subprocess
import sys
import urllib.parse
import urllib.request
from pathlib import Path

REPO_ID = "djapp18/JailbreaksOverTime"
REVISION = "main"
BASE_DIR = Path(__file__).resolve().parent          # .../data
RAW_DIR = BASE_DIR / "raw" / "JailbreaksOverTime"   # Hugging Face 원본 파일 그대로
CSV_PATH = BASE_DIR / "raw" / "JailbreaksOverTime_train.csv"  # 실험 입력 CSV
# 논문 결과를 만든 CSV 의 SHA-256 (code/main.py 가 results/*/run_manifest.json 에 기록한 값)
# pandas 버전에 따라 CSV 바이트가 달라질 수 있으므로 불일치는 "경고"로만 처리합니다.
EXPECTED_SHA256 = "4d93fc87eb1721f29759f3c8942deb38cbdda4e17d8612bc1201396a1112633e"
HF = "https://huggingface.co"
HEADERS = {"User-Agent": "Mozilla/5.0", "Accept-Encoding": "identity"}


def ensure_packages() -> None:
    try:
        importlib.import_module("pandas")
        print("[1/3] 필요한 패키지가 이미 설치되어 있습니다.")
    except ImportError:
        print("[1/3] pandas 설치 중")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "--quiet", "pandas"])


def _open(url: str):
    return urllib.request.urlopen(urllib.request.Request(url, headers=HEADERS), timeout=60)


def list_files() -> list[str]:
    url = f"{HF}/api/datasets/{REPO_ID}/tree/{REVISION}?recursive=true"
    with _open(url) as r:
        items = json.loads(r.read().decode("utf-8"))
    return [it["path"] for it in items if it.get("type") == "file"]


def download_raw() -> None:
    print(f"[2/3] 원본 파일 다운로드 중 -> {RAW_DIR}")
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    for rel in list_files():
        dest = RAW_DIR / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        url = f"{HF}/datasets/{REPO_ID}/resolve/{REVISION}/{urllib.parse.quote(rel)}"
        with _open(url) as r, open(dest, "wb") as f:
            while chunk := r.read(1024 * 1024):
                f.write(chunk)
        print(f"    - {rel} ({dest.stat().st_size / 1024 / 1024:.2f} MB)")


def load_dataframe():
    import pandas as pd

    readers = {
        ".parquet": pd.read_parquet,
        ".csv": pd.read_csv,
    }
    candidates = [
        p for p in RAW_DIR.rglob("*")
        if p.is_file() and p.suffix.lower() in {".json", ".jsonl", ".parquet", ".csv"}
    ]
    if not candidates:
        raise FileNotFoundError("데이터 파일(json/jsonl/parquet/csv)을 찾지 못했습니다.")
    # 가장 큰 파일을 본 데이터로 간주
    target = max(candidates, key=lambda p: p.stat().st_size)
    print(f"    읽는 파일: {target.relative_to(RAW_DIR)}")
    suffix = target.suffix.lower()
    if suffix in readers:
        return readers[suffix](target)
    try:
        return pd.read_json(target, lines=True)
    except ValueError:
        return pd.read_json(target)


def export_csv() -> None:
    print("[3/3] 데이터 로드 및 CSV 저장 중")
    df = load_dataframe()
    CSV_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(CSV_PATH, index=False, encoding="utf-8-sig")
    print(f"    CSV 저장 완료: {CSV_PATH}")
    print(f"    행 수: {len(df):,}")
    print(f"    컬럼: {list(df.columns)}")
    if "label" in df.columns:
        print("    라벨 분포 (1=탈옥, 0=정상):")
        print(df["label"].value_counts().to_string())
    if "timestamp" in df.columns:
        print(f"    기간: {df['timestamp'].min()} ~ {df['timestamp'].max()}")
    check_hash()


def check_hash() -> None:
    """논문 실험과 같은 입력 파일인지 SHA-256 으로 확인합니다."""
    import hashlib
    h = hashlib.sha256(CSV_PATH.read_bytes()).hexdigest()
    if h == EXPECTED_SHA256:
        print("    SHA-256 일치: 논문 실험과 동일한 입력 파일입니다.")
    else:
        print(f"    [경고] SHA-256 불일치: {h}")
        print("    원 데이터셋이 갱신되었거나 pandas 버전 차이로 CSV 형식이 달라졌을 수 있습니다.")


def main() -> None:
    try:
        ensure_packages()
        download_raw()
        export_csv()
        print("\n모든 작업이 완료되었습니다.")
    except Exception as exc:  # noqa: BLE001
        print(f"\n[오류] {type(exc).__name__}: {exc}")
        print("인터넷 연결 및 파이썬 환경(VSCode 우측 하단 인터프리터)을 확인해 주십시오.")
        raise


if __name__ == "__main__":
    main()
