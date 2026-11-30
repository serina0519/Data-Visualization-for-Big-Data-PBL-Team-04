#!/usr/bin/env python3
"""JailbreaksOverTime 지속 적응 실험 — 전체 파이프라인 실행기
JailbreaksOverTime continual-adaptation study — end-to-end orchestrator.

실행 단계 / Stages
  1. 데이터 검증 + 품질 점검(QC)            data validation + QC
  2. 초기 4주로만 적합한 고정 임베딩        frozen, initial-only embedding
  3. 시간순 test-then-train 실험            prequential runs
       V1: 34개 설정 / 70회, V2(R1): 9개 설정 / 45회, R1 절제: 27개 설정 / 135회
  4. 지표 계산                               evaluation
  5. 짝지은 블록 부트스트랩 검정             paired block-bootstrap statistics
  6. 그림 6종 + 논문 표 + 신규성 그림        figures, paper tables, novelty figure

사용 예 / Usage (저장소 최상위 폴더에서 실행 / run from the repository root)
  python code/main.py --data data/raw/JailbreaksOverTime_train.csv --out results/word \
                      --fig-dir visualization/figures/word
  python code/main.py --data data/raw/JailbreaksOverTime_train.csv --out results/char \
                      --fig-dir visualization/figures/char --embedding char --versions main
"""
import argparse, json, os, sys, time
from pathlib import Path
import pandas as pd
from joblib import Parallel, delayed

CODE_DIR = Path(__file__).resolve().parent          # .../code
REPO_ROOT = CODE_DIR.parent                          # 저장소 최상위 / repository root
sys.path.insert(0, str(CODE_DIR))                    # `from src import ...` 가 동작하도록 경로 추가
from src import data as data_mod, experiment, evaluation, statistics, visualization, tables, paper_analysis


def _run(d, X, setting, seed, out):
    """설정 1개 × 시드 1개를 실행하고 지표까지 계산합니다. (병렬 작업 단위)
    One (setting, seed) run followed by its evaluation; the unit of parallel work."""
    pred, result, audits = experiment.run_one(d, X, setting, seed, out)
    weekly, summary, strata = evaluation.evaluate_run(pred, d, audits, result)
    return weekly, summary, strata, audits


def _rel(path):
    """다른 컴퓨터의 절대경로가 결과 파일에 남지 않도록 저장소 기준 상대경로로 바꿉니다.
    Store paths relative to the repo so no machine-specific absolute path leaks into outputs."""
    try:
        return os.path.relpath(Path(path).resolve(), REPO_ROOT)
    except ValueError:                                # 다른 드라이브(Windows) 등 상대경로 불가
        return Path(path).name


def main():
    # ── 1) 명령행 인자 / command-line arguments ─────────────────────────────
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--data', required=True, help='JailbreaksOverTime_train.csv 경로 (또는 *_train.csv 를 담은 zip)')
    ap.add_argument('--out', default=str(REPO_ROOT/'results'/'word'), help='수치 결과 저장 폴더')
    ap.add_argument('--fig-dir', default=None, help='그림 저장 폴더 (기본: <out>/figures)')
    ap.add_argument('--workers', type=int, default=2, help='병렬 프로세스 수')
    ap.add_argument('--embedding', choices=['word', 'char'], default='word',
                    help='word = 단어 1-2gram(본 분석), char = 문자 3-5gram(민감도 분석)')
    ap.add_argument('--versions', choices=['all', 'main', 'V1', 'V2'], default='all',
                    help='all = V1+V2+절제, main = V1+V2, V1 / V2 단독')
    ap.add_argument('--n-boot', type=int, default=2000, help='부트스트랩 반복 횟수')
    ap.add_argument('--skip-runs', action='store_true', help='디스크의 지표를 재사용하고 통계·그림만 다시 생성')
    a = ap.parse_args()

    out = Path(a.out)
    fig_dir = Path(a.fig_dir) if a.fig_dir else out/'figures'
    for sub in ['qc', 'predictions', 'acquisition', 'metrics', 'statistics']:
        (out/sub).mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    # ── 2) 데이터 검증 + 고정 임베딩 / validation + frozen embedding ─────────
    t0 = time.time()
    d, qc = data_mod.load_data(a.data, out/'qc')
    X = data_mod.embed(d, out/'qc', kind=a.embedding)
    print(f'[data] rows={qc["rows"]} weeks={qc["calendar_weeks"]} initial={qc["initial_rows"]} '
          f'embed={X.shape} ({time.time()-t0:.1f}s)')

    # ── 3) 실험 설정 격자 / experiment grid ─────────────────────────────────
    v1 = experiment.grid('V1') if a.versions in ('all', 'main', 'V1') else []
    v2 = experiment.grid('V2') if a.versions in ('all', 'main', 'V2') else []
    abl = experiment.ablation_grid() if a.versions == 'all' else []
    runs = experiment.runs_for(v1 + v2 + abl)      # 확률적 방법(C1, R1)은 시드 5개로 확장
    print(f'[grid] V1={len(v1)} V2={len(v2)} ablation={len(abl)} settings -> {len(runs)} runs')

    # ── 4) 실험 실행 + 지표 계산 / run + evaluate ──────────────────────────
    if not a.skip_runs:
        t1 = time.time()
        # B4(kNN)가 가장 느리므로 먼저 시작해 가벼운 로지스틱 회귀 실행들과 겹치게 합니다.
        runs.sort(key=lambda r: 0 if r[0].method == 'B4' else 1)
        res = Parallel(n_jobs=a.workers, verbose=5)(delayed(_run)(d, X, s, seed, out) for s, seed in runs)
        weekly_all = [r[0] for r in res]; summary_all = [r[1] for r in res]
        strata_all = [r[2] for r in res]; audits_all = [x for r in res for x in r[3]]
        evaluation.write_outputs(out, weekly_all, summary_all, strata_all, audits_all)
        print(f'[runs] {len(runs)} runs in {time.time()-t1:.1f}s')

    weekly = pd.read_csv(out/'metrics'/'weekly_metrics.csv')
    summary = pd.read_csv(out/'metrics'/'run_summary.csv')
    strata = pd.read_csv(out/'metrics'/'stratified_metrics.csv')
    summary['variant'] = summary['variant'].fillna('full')

    # ── 5) 통계 검정 / statistics ───────────────────────────────────────────
    names = lambda ss: [s.name for s in ss]
    stats = statistics.run_all(weekly, names(v1), names(v2), names(abl), out, n_boot=a.n_boot)
    print(f'[stats] {len(stats)} comparisons written')

    # ── 6) 그림·표 / figures and tables ─────────────────────────────────────
    visualization.make_all(out, weekly, summary, strata, stats, fig_dir=fig_dir)
    tables.main_table(out)
    tables.family_holm(out)                        # 비교 묶음 전체 Holm 보정(보충 표)
    tables.novelty_figure(out, fig_dir)
    print(f'[figures] written to {_rel(fig_dir)}')

    # 논문·발표자료 수치와 그림 (본 분석 설정일 때만: 단어 임베딩 + 전체 격자)
    if a.embedding == 'word' and a.versions == 'all':
        paper_analysis.run_all(d, out, REPO_ROOT/'visualization'/'figures'/'paper')
        print(f'[paper] tables -> {_rel(out/"paper")}, figures -> visualization/figures/paper')

    # 실행 기록: 입력 파일 해시로 "같은 데이터로 돌렸는지"를 확인할 수 있습니다.
    # Run manifest: the input SHA-256 lets readers confirm they used identical data.
    if a.skip_runs:   # 그림·통계만 다시 만든 경우 원래 실행 기록(소요 시간 등)을 덮어쓰지 않습니다.
        return
    manifest = dict(data=_rel(a.data), embedding=a.embedding, versions=a.versions, runs=len(runs),
                    input_sha256=qc['input_sha256'], wall_seconds=round(time.time()-t0, 1),
                    workers=a.workers, n_boot=a.n_boot, settings=[s.name for s in v1+v2+abl])
    (out/'run_manifest.json').write_text(json.dumps(manifest, indent=2))


if __name__ == '__main__':
    main()
