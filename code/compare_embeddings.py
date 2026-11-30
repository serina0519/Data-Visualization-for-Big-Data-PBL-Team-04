#!/usr/bin/env python3
"""단어(word) 임베딩 vs 문자(char) 임베딩 민감도 비교표 생성
Build the word-vs-char embedding sensitivity table.

두 번의 main.py 실행(results/word, results/char)이 끝난 뒤 실행합니다.
Run after both `main.py` runs have finished.

    python code/compare_embeddings.py
"""
import sys
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parent
REPO_ROOT = CODE_DIR.parent
sys.path.insert(0, str(CODE_DIR))
from src import tables

if __name__ == '__main__':
    dest = REPO_ROOT/'results'/'embedding_sensitivity_word_vs_char.csv'
    df = tables.embedding_sensitivity(REPO_ROOT/'results'/'word', REPO_ROOT/'results'/'char', dest)
    print(df.to_string(index=False))
    print(f'\n저장 위치 / saved to: {dest.relative_to(REPO_ROOT)}')
