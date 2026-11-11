"""Метрики поиска на ручных примерах и правило NA."""

import math

import pytest

from code.eval.metrics_retrieval import hit_at_k, mrr, ndcg_at_k, recall_at_k

RANKED = [5, 3, 3, 9, 1]  # фрагменты документа 3 схлопываются: [5, 3, 9, 1]


def test_hit_and_recall():
    assert hit_at_k(RANKED, {9}, 2) == 0.0
    assert hit_at_k(RANKED, {9}, 3) == 1.0
    assert recall_at_k(RANKED, {9, 7}, 5) == 0.5


def test_mrr_and_ndcg():
    assert mrr(RANKED, {9}) == pytest.approx(1 / 3)
    assert mrr(RANKED, {42}) == 0.0
    idcg = 1 + 1 / math.log2(3)
    assert ndcg_at_k(RANKED, {3, 9}, 2) == pytest.approx((1 / math.log2(3)) / idcg)


def test_na_rules():
    assert hit_at_k(None, {1}, 3) is None      # система без поиска
    assert mrr(RANKED, set()) is None          # запись G⊥
    assert hit_at_k([], {1}, 3) == 0.0         # пустая выдача при непустом S* — ноль, а не NA
