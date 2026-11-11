r"""Метрики компонента $\rho_{\mathrm{prod}}$ (поиск) относительно $S^*_i$.

Вход — ранжированный список идентификаторов ``ranked_ids`` $= (\iota_1, \iota_2, \dots)$,
выданный ретривером (для $f_{\mathrm{prod}}$ — из ответа API, для $f_\rho^{(\ell)}$ — из кэша,
совпадает с $f_{\mathrm{prod}}$), и эталон $S^*_i \subset \mathcal{I}$, $|S^*_i| \ge 1$.
Релевантность бинарная: $\mathrm{rel}_j = \mathbb{I}[\iota_j \in S^*_i]$.

Правило NA: для систем без поиска ($f_0^{(\ell)}$, ``ranked_ids`` пуст по конструкции)
и для записей $G^{\bot}$ ($S^*_i = \varnothing$) метрики равны ``None``.
Пустая выдача ретривера при $S^*_i \ne \varnothing$ — 0, а не NA.
Идентификаторы в списке — на уровне документа (``webpage_id``); фрагменты одного документа
схлопываются с сохранением лучшей позиции.
"""

from __future__ import annotations

from math import log2
from typing import Sequence


def _dedup(ranked_ids: Sequence[int]) -> list[int]:
    """Фрагменты одного документа схлопываются: остаётся первая (лучшая) позиция документа."""
    seen: set[int] = set()
    out = []
    for i in ranked_ids:
        if i not in seen:
            seen.add(i)
            out.append(i)
    return out


def _na(ranked_ids: Sequence[int] | None, relevant_ids: set[int]) -> bool:
    """NA: система без поиска (``ranked_ids is None``) или запись $G^{\\bot}$ ($S^*_i = \\varnothing$)."""
    return ranked_ids is None or not relevant_ids


def hit_at_k(ranked_ids: Sequence[int] | None, relevant_ids: set[int], k: int) -> float | None:
    r"""$\mathrm{Hit@}k = \mathbb{I}\left[\exists\, j \le k : \iota_j \in S^*_i\right]$."""
    if _na(ranked_ids, relevant_ids):
        return None
    return float(any(i in relevant_ids for i in _dedup(ranked_ids)[:k]))


def recall_at_k(ranked_ids: Sequence[int] | None, relevant_ids: set[int], k: int) -> float | None:
    r"""$\mathrm{Recall@}k = |\{\iota_1, \dots, \iota_k\} \cap S^*_i| / |S^*_i|$."""
    if _na(ranked_ids, relevant_ids):
        return None
    return len(set(_dedup(ranked_ids)[:k]) & relevant_ids) / len(relevant_ids)


def mrr(ranked_ids: Sequence[int] | None, relevant_ids: set[int]) -> float | None:
    r"""$\mathrm{MRR} = 1 / \min\{j : \iota_j \in S^*_i\}$; 0, если релевантных документов в выдаче нет."""
    if _na(ranked_ids, relevant_ids):
        return None
    for j, i in enumerate(_dedup(ranked_ids), 1):
        if i in relevant_ids:
            return 1.0 / j
    return 0.0


def ndcg_at_k(ranked_ids: Sequence[int] | None, relevant_ids: set[int], k: int) -> float | None:
    r"""$\mathrm{nDCG@}k = \mathrm{DCG@}k / \mathrm{IDCG@}k$,
    $\mathrm{DCG@}k = \sum_{j=1}^{k} \frac{\mathrm{rel}_j}{\log_2(j + 1)}$,
    $\mathrm{IDCG@}k = \sum_{j=1}^{\min(k, |S^*_i|)} \frac{1}{\log_2(j + 1)}$."""
    if _na(ranked_ids, relevant_ids):
        return None
    dcg = sum(1.0 / log2(j + 1) for j, i in enumerate(_dedup(ranked_ids)[:k], 1) if i in relevant_ids)
    idcg = sum(1.0 / log2(j + 1) for j in range(1, min(k, len(relevant_ids)) + 1))
    return dcg / idcg
