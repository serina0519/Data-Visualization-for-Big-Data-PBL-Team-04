"""논문·발표자료 수치 재현 모듈 / Reproduces the numbers and figures in the paper & slides.

논문: 「탈옥 프롬프트 탐지 모델의 신규 표현 탐지 성능에 대한 갱신 방식 비교」
       (사)ICT플랫폼학회 학술대회, 김세인·이지연·문지훈

이 모듈이 만드는 것 (모두 results/word/paper/ 와 visualization/figures/paper/ 에 저장)
  - 표 2 (1주 갱신, 예산 5%)                       -> table2_overall.csv
  - 3.2절 평가 초기·후기 재현율                    -> time_trend_recall.csv
  - 3.3절 C2 vs C1·A1·R1 블록 부트스트랩           -> c2_comparisons.csv
  - 3.4절 문자열·템플릿·임베딩 거리 신규성 규모      -> novelty_counts.csv, embedding_distance_cutoff.csv
  - 3.4절 신규/기존 템플릿 재현율과 차이 검정       -> template_recall.csv, template_recall_tests.csv
  - 3.4절 최초 등장 주차에 라벨된 신규 템플릿 수     -> first_week_labeled_templates.csv
  - 그림 1 (주차별 4개 지표), 그림 2 (예산·주기별 F1) -> paper_fig1_weekly.*, paper_fig2_budget.*

임베딩 거리 기준(3.4절 504건)은 원 분석 코드의 make_cohorts() 규칙을 그대로 옮긴
embedding_distance_novelty() 로 재현합니다. 기준값 규칙은 논문에 적혀 있지 않으므로
아래 함수 설명을 참고하십시오.

주의: 문장별 예측 점수(results/word/predictions/)와 라벨 공개 기록(acquisition/)이 필요합니다.
      이 파일들은 용량 때문에 GitHub 에 올리지 않으므로, 먼저 code/main.py 를 실행해야 합니다.
"""
from pathlib import Path
import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from .statistics import weekly_counts, block_bootstrap_diff, holm

# 논문 본문 설정: 갱신 주기 1주, 라벨링 예산 5%
PAPER = {'A1': 'A1_p0_b00', 'A2': 'A2_p1_b00', 'B1': 'B1_p1_b00', 'B2': 'B2_p1_b00',
         'B3': 'B3_p1_b00', 'B4': 'B4_p1_b00', 'C1': 'C1_p1_b05', 'C2': 'C2_p1_b05', 'R1': 'R1_p1_b05'}
SEEDS = {'C1': range(5), 'R1': range(5)}          # 확률적 방법만 시드 5개
EARLY, LATE = (5, 17), (31, 43)                    # 평가 39주를 3등분한 첫 13주·마지막 13주
COLORS = {'A1': '#444444', 'B2': '#c76b8f', 'B3': '#8c6bb1', 'B4': '#b8860b',
          'C1': '#3274a1', 'C2': '#1b7f6e', 'R1': '#d0573a'}


def template_signature(text):
    """템플릿 서명: 소문자로 바꾼 뒤 정규식 \\w+ 로 뽑은 앞 20개 단어.
    Template signature: first 20 lower-cased \\w+ tokens.
    (논문 수치 1,547건·659개와 정확히 일치하는 정의)"""
    return ' '.join(re.findall(r'\w+', str(text).lower())[:20])


def embedding_distance_novelty(week, X, q=0.75, batch=128):
    """임베딩 거리 기준 신규성 / Embedding-distance novelty (원 분석 코드 make_cohorts 와 동일).

    - X: 초기 4주로만 적합해 고정한 임베딩(L2 정규화, results/word/qc/embeddings.npy)
    - 거리: 각 프롬프트와 '현재 주보다 이른 모든 주차' 프롬프트 사이의 최소 코사인 거리
            1 - max(cos), [0, 2] 로 자름. 1주차는 비교 대상이 없어 거리 없음(NaN).
    - 영벡터(어휘가 하나도 없어 임베딩이 0 인 문장)는 비교 풀과 계산 대상에서 모두 제외 -> NaN.
    - 기준값: 2–4주(초기 학습 구간 중 거리가 있는 주차) 거리의 75번째 백분위수.
    - 신규(distant): 거리가 계산되고 기준값을 '초과'하는 프롬프트.
    반환: (distance 배열, cutoff, distant 불리언 배열)"""
    week = np.asarray(week); X = np.asarray(X)
    zero = np.linalg.norm(X, axis=1) < 1e-12
    distance = np.full(len(X), np.nan)
    for w in range(2, int(week.max()) + 1):
        before = X[(week < w) & ~zero]                 # 현재 주보다 이른 주차만 참조 (미래 정보 없음)
        ids = np.flatnonzero((week == w) & ~zero)
        if not len(before):
            continue
        for start in range(0, len(ids), batch):         # 메모리 절약을 위해 128개씩 계산
            ix = ids[start:start + batch]
            distance[ix] = np.clip(1 - (X[ix] @ before.T).max(axis=1), 0, 2)
    ref = distance[(week <= 4) & np.isfinite(distance)]
    if not len(ref):
        raise ValueError('초기 신규성 기준을 계산할 수 없습니다.')
    cutoff = float(np.quantile(ref, q))
    distant = np.isfinite(distance) & (distance > cutoff)
    return distance, cutoff, distant


def _seeds(method):
    return list(SEEDS.get(method, [0]))


def _pred(out, setting, seed):
    path = Path(out)/'predictions'/f'{setting}_s{seed}.csv.gz'
    if not path.exists():
        raise FileNotFoundError(f'{path} 가 없습니다. 먼저 code/main.py 로 전체 실험을 실행하세요.')
    return pd.read_csv(path).set_index('row_id').score


def run_all(d, out, fig_dir):
    """논문 수치·그림을 모두 생성합니다. d 는 data.load_data() 가 반환한 데이터프레임."""
    out, fig_dir = Path(out), Path(fig_dir)
    res = out/'paper'; res.mkdir(parents=True, exist_ok=True); fig_dir.mkdir(parents=True, exist_ok=True)
    weekly = pd.read_csv(out/'metrics'/'weekly_metrics.csv')
    summary = pd.read_csv(out/'metrics'/'setting_summary.csv').set_index('setting')

    # ── 표 2: 1주 갱신·예산 5% 의 전체 성능 ────────────────────────────────
    t2 = pd.DataFrame([{'방식': m, '설정': s,
                        'Recall': summary.at[s, 'recall_mean'], 'FPR': summary.at[s, 'fpr_mean'],
                        'Precision': summary.at[s, 'precision_mean'], 'F1': summary.at[s, 'f1_mean'],
                        'F1 sd': summary.at[s, 'f1_std'], '추가 라벨': summary.at[s, 'post_initial_labels_mean']}
                       for m, s in PAPER.items()])
    t2.round(4).to_csv(res/'table2_overall.csv', index=False)

    # ── 3.2절: 평가 초기(5–17주) vs 후기(31–43주) 합산 재현율 ─────────────
    rows = []
    for m, s in PAPER.items():
        g = weekly[weekly.setting == s].groupby('week')[['TP', 'FN']].mean()   # 시드 평균
        rec = lambda a, b: g.loc[a:b].TP.sum()/(g.loc[a:b].TP.sum()+g.loc[a:b].FN.sum())
        rows.append({'방식': m, 'early_recall_wk5-17': rec(*EARLY), 'late_recall_wk31-43': rec(*LATE)})
    pd.DataFrame(rows).round(4).to_csv(res/'time_trend_recall.csv', index=False)

    # ── 3.3절: C2 와 C1·A1·R1 의 F1·FPR 차이 (4주 블록 부트스트랩, 비교 3개 Holm) ──
    _, c2 = weekly_counts(weekly, PAPER['C2'])
    rows = []
    for ref in ['C1', 'A1', 'R1']:
        _, r = weekly_counts(weekly, PAPER[ref])
        bb = block_bootstrap_diff(c2, r, block=4)
        for metric in ['f1', 'fpr']:
            rows.append({'비교': f'C2 - {ref}', 'metric': metric, **bb[metric]})
    cmp_ = pd.DataFrame(rows)
    for _, g in cmp_.groupby('metric'):
        cmp_.loc[g.index, 'p_holm'] = holm(g.p.values)
    cmp_.drop(columns=['a', 'b']).round(4).to_csv(res/'c2_comparisons.csv', index=False)

    # ── 3.4절: 신규성 규모 ────────────────────────────────────────────────
    ev = d.week.gt(4).values; jb = ev & d.label.eq(1).values
    X = np.load(out/'qc'/'embeddings.npy')
    dist, cutoff, distant = embedding_distance_novelty(d.week.values, X)
    pd.DataFrame([{'quantile': 0.75, 'reference_weeks': '2-4', 'cutoff': round(cutoff, 6),
                   'no_distance_eval': int((~np.isfinite(dist))[ev].sum())}]).to_csv(
        res/'embedding_distance_cutoff.csv', index=False)
    sig = d.text.map(template_signature)
    new_tpl = (~sig.isin(set(sig[d.week.le(4)]))).values   # 초기 4주에 없던 서명 = 신규 템플릿
    nov = pd.DataFrame([
        {'기준': '문자열 (이전 주차에 같은 문장 없음)', '대상': '평가 프롬프트 전체',
         '신규': int(d.novel_week.values[ev].sum()), '전체': int(ev.sum())},
        {'기준': '템플릿 (앞 20단어 서명이 1–4주에 없음)', '대상': '평가 구간 탈옥',
         '신규': int((new_tpl & jb).sum()), '전체': int(jb.sum()),
         '신규 템플릿 수': int(sig[new_tpl & jb].nunique())},
        {'기준': '임베딩 거리 (이전 주차와의 최소 코사인 거리 > 2–4주 75백분위수)', '대상': '평가 프롬프트 전체',
         '신규': int(distant[ev].sum()), '전체': int(ev.sum()),
         '비고': f'기준값 {cutoff:.4f}; 이 중 탈옥 {int(distant[jb].sum())}건'},
    ])
    nov['비율'] = (nov['신규']/nov['전체']).round(4)
    nov.to_csv(res/'novelty_counts.csv', index=False)

    # ── 3.4절: 신규 vs 기존 템플릿 재현율 (시드 평균) ──────────────────────
    weeks = d.week.values; rows = []; weekly_tpl = {}
    for m, s in PAPER.items():
        rn, ro, wk = [], [], []
        for seed in _seeds(m):
            p = (_pred(out, s, seed).reindex(d.index).values >= .5)
            rn.append(p[jb & new_tpl].mean()); ro.append(p[jb & ~new_tpl].mean())
            # 주차별 신규 템플릿 탈옥의 TP·FN (차이 검정용)
            mask = jb & new_tpl
            wk.append(pd.DataFrame({'week': weeks[mask], 'TP': p[mask]}).groupby('week').TP
                      .agg(['sum', 'size']).reindex(range(5, weeks.max()+1), fill_value=0))
        rows.append({'방식': m, 'recall_new_template': np.mean(rn), 'recall_existing_template': np.mean(ro),
                     'gap_existing_minus_new': np.mean(ro)-np.mean(rn)})
        w = sum(wk)/len(wk)
        # weekly_counts 와 같은 (TP, FP, TN, FN) 배열 형식으로 맞춤 (FP·TN 은 0)
        weekly_tpl[m] = np.c_[w['sum'], np.zeros(len(w)), np.zeros(len(w)), w['size']-w['sum']]
    pd.DataFrame(rows).round(4).to_csv(res/'template_recall.csv', index=False)

    rows = []
    for ref in ['C1', 'A1']:
        bb = block_bootstrap_diff(weekly_tpl['C2'], weekly_tpl[ref], block=4)['recall']
        rows.append({'비교': f'C2 - {ref}', 'metric': 'recall_new_template', **bb})
    tt = pd.DataFrame(rows); tt['p_holm'] = holm(tt.p.values)
    tt.drop(columns=['a', 'b']).round(4).to_csv(res/'template_recall_tests.csv', index=False)

    # ── 3.4절: 템플릿이 처음 나온 주차에 사람 라벨을 받은 신규 템플릿 수 ────
    first_week = pd.Series(weeks[new_tpl], index=sig[new_tpl].values).groupby(level=0).min()
    rows = []
    for m in ['C1', 'C2', 'R1']:
        counts = []
        for seed in _seeds(m):
            a = pd.read_csv(out/'acquisition'/f'{PAPER[m]}_s{seed}.csv.gz')
            a = a[a.reason.ne('initial')]
            r = a.row_id.values; keep = new_tpl[r] & (d.label.values[r] == 1)
            r = r[keep]; s_ = sig.values[r]
            counts.append(len(set(s_[weeks[r] == first_week.reindex(s_).values])))
        rows.append({'방식': m, 'new_templates_labeled_in_first_week': np.mean(counts)})
    pd.DataFrame(rows).to_csv(res/'first_week_labeled_templates.csv', index=False)

    _paper_fig1(weekly, fig_dir)
    _paper_fig2(summary, fig_dir)


def _save(fig, fig_dir, name):
    fig.savefig(fig_dir/f'{name}.png', dpi=300, bbox_inches='tight')
    fig.savefig(fig_dir/f'{name}.pdf', bbox_inches='tight', metadata={'CreationDate': None})
    plt.close(fig)


def _paper_fig1(weekly, fig_dir):
    """논문 그림 1: 주차별 (a) 재현율 (b) 오탐률 (c) 정밀도 (d) F1, 1주 갱신·예산 5%.
    논문 그림에는 없던 B3 를 추가했습니다(본문 3.2절이 B3 를 언급하기 때문)."""
    methods = ['A1', 'B2', 'B3', 'B4', 'C1', 'C2', 'R1']
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.5), sharex=True)
    for ax, (m, title) in zip(axes.flat, [('recall', '(a) Recall'), ('fpr', '(b) FPR'),
                                          ('precision', '(c) Precision'), ('f1', '(d) F1')]):
        for k in methods:
            g = weekly[weekly.setting == PAPER[k]].groupby('week')[m].mean()   # 시드 평균
            ax.plot(g.index, g.values, color=COLORS[k], lw=1.1, ls='--' if k == 'A1' else '-', label=k)
        ax.set_title(title, fontsize=10); ax.spines[['top', 'right']].set_visible(False)
    for ax in axes[1]: ax.set_xlabel('Evaluation week')
    axes[0, 0].legend(ncol=4, fontsize=7, frameon=False, loc='lower left')
    fig.tight_layout(); _save(fig, fig_dir, 'paper_fig1_weekly')


def _paper_fig2(summary, fig_dir):
    """논문 그림 2: (a) 추가 라벨 수 대비 F1 (1주 갱신) (b) C2 의 갱신 주기 × 예산 F1."""
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 3.8), gridspec_kw=dict(width_ratios=[1.2, 1]))
    for m in ['C1', 'C2', 'R1']:
        ss = [f'{m}_p1_b{k:02d}' for k in (1, 5, 10)]
        a.errorbar(summary.loc[ss, 'post_initial_labels_mean'], summary.loc[ss, 'f1_mean'],
                   yerr=summary.loc[ss, 'f1_std'].fillna(0), marker='o', capsize=3, color=COLORS[m], label=m)
    a.axhline(summary.at['A1_p0_b00', 'f1_mean'], ls='--', color=COLORS['A1'], lw=1, label='A1')
    a.set_xlabel('Additional labels'); a.set_ylabel('Pooled F1 (seed mean)'); a.legend(fontsize=8, frameon=False)
    a.set_title('(a) Label budget', fontsize=10); a.spines[['top', 'right']].set_visible(False)
    grid = np.array([[summary.at[f'C2_p{p}_b{k:02d}', 'f1_mean'] for k in (1, 5, 10)] for p in (1, 2, 4)])
    im = b.imshow(grid, cmap='GnBu', vmin=grid.min()-.005, vmax=grid.max()+.002)
    for i in range(3):
        for j in range(3):
            b.text(j, i, f'{grid[i, j]:.3f}', ha='center', va='center', fontsize=9)
    b.set_xticks(range(3)); b.set_xticklabels(['1%', '5%', '10%']); b.set_yticks(range(3)); b.set_yticklabels([1, 2, 4])
    b.set_xlabel('Label budget'); b.set_ylabel('Update interval (weeks)'); b.set_title('(b) C2 by schedule', fontsize=10)
    fig.tight_layout(); _save(fig, fig_dir, 'paper_fig2_budget')
