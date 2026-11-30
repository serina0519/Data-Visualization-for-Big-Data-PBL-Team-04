"""논문용 요약 표와 신규성(novelty) 그림 생성 / Paper tables and the novelty figure.

기존 저장소에는 `main_table.csv`, `embedding_sensitivity_word_vs_char.csv`,
`fig5_novel_vs_repeated_recall` 이 결과물로만 있고, 이를 만드는 코드가 없었습니다.
이 모듈은 그 세 가지를 `setting_summary.csv`, `stratified_metrics.csv` 로부터
다시 계산해, 저장소의 모든 결과가 코드로 재현되도록 합니다.

The original repository shipped these three outputs without the code that produced them.
This module regenerates them from files written by `evaluation.py`.
"""
from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd

# 논문 표 1의 열 이름(한국어)과 setting_summary.csv 의 원본 열 이름 대응표
# Column mapping: paper Table 1 header -> setting_summary.csv column
MAIN_COLUMNS = {
    'Recall': 'recall_mean',
    'Recall sd': 'recall_std',           # 시드 간 표준편차(C1·R1만 값이 있음) / seed sd, C1 & R1 only
    'FPR': 'fpr_mean',
    'Precision': 'precision_mean',
    'F1': 'f1_mean',
    'F1 sd': 'f1_std',
    'AUROC': 'auroc_mean',               # 임계값과 무관한 보조 지표 / threshold-free
    'Recall@FPR1%': 'recall_at_fpr01_mean',
    '추가 라벨 수': 'post_initial_labels_mean',  # 초기 4주 이후 새로 공개된 참라벨 수
}

# 단어 임베딩 vs 문자 임베딩 민감도 비교에 쓰는 대표 설정(갱신 주기 1주)
# Representative settings (period = 1 week) for the word-vs-char sensitivity check
SENSITIVITY_SETTINGS = [
    'A1_p0_b00', 'A2_p1_b00', 'B1_p1_b00', 'B2_p1_b00', 'B3_p1_b00', 'B4_p1_b00',
    'C1_p1_b05', 'C2_p1_b05', 'R1_p1_b05', 'C1_p1_b10', 'C2_p1_b10', 'R1_p1_b10',
]


def main_table(out):
    """V1·V2 본 실험(절제 제외) 43개 설정의 요약 표를 저장합니다.
    Writes Table 1 (43 main settings, ablations excluded)."""
    out = Path(out)
    s = pd.read_csv(out/'metrics'/'setting_summary.csv')
    s = s[s.variant.fillna('full').eq('full')]                 # 절제(ablation) 행 제외
    table = pd.DataFrame({'설정': s.setting})
    for name, col in MAIN_COLUMNS.items():
        table[name] = s[col].round(4)
    # 결정적(deterministic) 방법은 시드가 1개라 표준편차가 정의되지 않으므로 빈칸으로 둡니다.
    table = table.sort_values('설정', kind='stable')
    table.to_csv(out/'metrics'/'main_table.csv', index=False)
    return table


def embedding_sensitivity(word_out, char_out, dest):
    """같은 설정을 단어(word)·문자(char) 임베딩으로 돌린 결과를 나란히 비교합니다.
    Side-by-side Recall/FPR/F1 for the word and char embeddings."""
    rows = []
    w = pd.read_csv(Path(word_out)/'metrics'/'setting_summary.csv').set_index('setting')
    c = pd.read_csv(Path(char_out)/'metrics'/'setting_summary.csv').set_index('setting')
    for name in SENSITIVITY_SETTINGS:
        if name not in w.index or name not in c.index:
            continue                                           # 한쪽에 없는 설정은 건너뜀
        rows.append({'setting': name,
                     'word_recall': round(w.at[name, 'recall_mean'], 4), 'char_recall': round(c.at[name, 'recall_mean'], 4),
                     'word_fpr': round(w.at[name, 'fpr_mean'], 4), 'char_fpr': round(c.at[name, 'fpr_mean'], 4),
                     'word_f1': round(w.at[name, 'f1_mean'], 4), 'char_f1': round(c.at[name, 'f1_mean'], 4)})
    df = pd.DataFrame(rows)
    Path(dest).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(dest, index=False)
    return df


def novelty_figure(out, fig_dir, budget='b10', period=1):
    """처음 등장한 문장(novel) vs 재등장 문장(repeated)의 성능 비교 그림.
    Novel (first-seen) vs repeated prompts.

    - novel_week=True : 해당 주에 "정확히 같은 문자열"이 처음 등장 / exact text first seen that week
    - novel_week=False: 이전 주에 나온 문자열의 재등장 / exact repeat of an earlier text

    주의 / Caveat
    - 평가 구간(5–43주)의 재등장 문장 1,037건은 전부 정상(label=0)이고 탈옥은 0건입니다.
      따라서 재등장 문장의 Recall 은 정의되지 않으며, 비교 가능한 지표는 FPR 뿐입니다.
      All 1,037 repeated texts in weeks 5–43 are benign, so Recall on repeats is undefined.
    - "정확한 문자열" 기준의 신규성은 템플릿 단위 신규성(새로운 탈옥 수법)과 다릅니다.
    """
    strata = pd.read_csv(Path(out)/'metrics'/'stratified_metrics.csv')
    strata = strata[strata.stratum.eq('novel_week')]
    sel = ['A1_p0_b00', f'A2_p{period}_b00', f'B1_p{period}_b00', f'B4_p{period}_b00',
           f'C1_p{period}_{budget}', f'C2_p{period}_{budget}', f'R1_p{period}_{budget}']
    sub = strata[strata.setting.isin(sel)]
    recall = sub[sub.value.eq('True')].groupby('setting').recall.mean().reindex(sel)       # 시드 평균
    fpr = sub.groupby(['setting', 'value']).fpr.mean().unstack('value').reindex(sel)
    counts = sub[sub.setting.eq('A1_p0_b00')].set_index('value')[['n', 'positives']]

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.6))
    x = list(range(len(sel))); labels = [s.split('_')[0] for s in sel]
    # (a) 신규 문장에서의 Recall — 평가 구간의 모든 탈옥이 여기에 속합니다.
    a1.bar(x, recall.values, .6, color='#c0504d')
    a1.set_ylim(0, 1); a1.set_xticks(x); a1.set_xticklabels(labels); a1.set_ylabel('Recall')
    a1.set_title(f'(a) Recall on novel texts (n_jailbreak={int(counts.at["True", "positives"])})', fontsize=9)
    # (b) 정상 문장의 오탐률 — 신규 vs 재등장
    a2.bar([i-.2 for i in x], fpr['True'], .4, color='#c0504d', label='novel')
    a2.bar([i+.2 for i in x], fpr['False'], .4, color='#7f7f7f', label='repeated')
    a2.set_xticks(x); a2.set_xticklabels(labels); a2.set_ylabel('FPR')
    a2.set_title(f'(b) FPR, novel vs repeated (n_repeated={int(counts.at["False", "n"])}, all benign)', fontsize=9)
    a2.legend(frameon=False)
    for ax in (a1, a2):
        ax.spines[['top', 'right']].set_visible(False)
    # 그림 번호는 논문 캡션에서 붙이므로 그림 안에는 조건만 적습니다.
    fig.suptitle(f'Exact-string novelty, period={period} wk, budget={budget[1:]}%', fontsize=9)
    fig.tight_layout()
    fig_dir = Path(fig_dir); fig_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_dir/'fig7_novel_vs_repeated.png', dpi=300, bbox_inches='tight')
    fig.savefig(fig_dir/'fig7_novel_vs_repeated.pdf', bbox_inches='tight', metadata={'CreationDate': None})
    plt.close(fig)
    return recall, fpr


def family_holm(out):
    """비교 묶음(family) 전체에 Holm 보정을 다시 적용한 보충 표를 저장합니다.
    Re-apply Holm across each whole comparison family (supplementary).

    배경 / Why
    - `statistics.compare()` 는 한 번 호출된 비교 대상들 안에서만 Holm 보정을 합니다.
    - `vs_A1`, `vs_A2_*` 는 한 번에 여러 설정을 넣어 호출하므로 보정이 제대로 됩니다.
    - 그러나 `R1_vs_C1`, `R1_vs_C2`, `ablation_vs_R1` 은 설정 1개씩 따로 호출되어,
      원래 표의 `p_holm` 이 사실상 보정 전 p 값과 같습니다.
    - 원래 표는 제출한 논문과 맞추기 위해 그대로 두고, 이 함수가
      (family, block, metric) 단위로 다시 보정한 `p_holm_family` 열을 추가한 표를 따로 만듭니다.
    """
    from .statistics import holm
    import numpy as np
    path = Path(out)/'statistics'/'paired_block_bootstrap.csv'
    s = pd.read_csv(path)
    s['p_holm_family'] = np.nan
    for _, g in s.groupby(['family', 'block', 'metric']):
        s.loc[g.index, 'p_holm_family'] = holm(g.p.values)
    s.to_csv(Path(out)/'statistics'/'paired_block_bootstrap_family_holm.csv', index=False)
    return s
