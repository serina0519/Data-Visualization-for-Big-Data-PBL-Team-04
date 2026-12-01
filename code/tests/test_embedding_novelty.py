"""임베딩 거리 신규성 규칙 검사 / Embedding-distance novelty rule."""
import numpy as np
from src.paper_analysis import embedding_distance_novelty


def test_only_earlier_weeks_and_cutoff_rule():
    week = np.array([1, 2, 2, 3, 4, 5, 5])
    X = np.array([[1, 0], [1, 0], [0, 1], [1, 0], [1, 0], [0, 1], [0, 0]], float)
    dist, cutoff, distant = embedding_distance_novelty(week, X)
    assert np.isnan(dist[0])                    # 1주차: 비교 대상 없음
    assert np.isnan(dist[6])                    # 영벡터: 거리 없음, 신규 아님
    assert dist[2] == 1.0                       # 같은 주(2주차) 문장은 참조하지 않음
    assert dist[5] == 0.0                       # 5주차 [0,1] 은 2주차의 [0,1] 과 같음
    assert cutoff == np.quantile([0.0, 1.0, 0.0, 0.0], .75)
    assert distant.tolist() == [False, False, True, False, False, False, False]
