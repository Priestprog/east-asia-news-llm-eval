r"""Валидация метрик по человеческим оценкам: отбор $M'$ по eq. 8, гипотезы $H_4$ и $H_5$.

Пары $(i, f) \in G_h \times \mathcal{H}_h$. Исполнитель $r$ ставит ответу метку «верно», «частично», «неверно» или
«отказ»; балл $h^{(r)}_{i,f} \in \{1, 0.5, 0, 0\}$ (``data/human_validation/ratings.csv``). Пары, которые
исполнителям не показывались (строгий отказ, сбой генерации), получают автоматическую метку
(``auto_labels.csv``). $\bar h_{i,f}$ — среднее баллов пары; у автоматической пары — балл её метки.

Два множества пар:

* **все пары** с $\bar h$ и значением метрики;
* **вызовы судьи** — пары без детерминированного решения судьи (сбой, точное совпадение, строгий отказ) и без
  автоматической метки, у которых строгое большинство исполнителей не выбрало «отказ»: на них согласие метрики
  с людьми не получается по построению.

Описательно, вне отбора $M'$, $H_4$ и $H_5$: $r_S$ на парах вопросов, ответ которых — имя или название
(``names_answer_types``: человек, организация, место, объект; тип ответа — из эталонной выборки). Русская
передача китайских имён неоднозначна, и на этих вопросах видно, ломает ли транслитерация EM и F1 и согласуется
ли с людьми судья (строки ``subset = names`` в ``validation_spearman.csv``).

Интервалы — перцентильные, кластерный бутстреп по вопросам: вопрос ресемплируется вместе со всеми своими парами
($B = 10^4$, seed 20260917; одни и те же повторы для всех метрик одного множества).

1. $r_S(m_k, \bar h)$ — коэффициент Спирмена (средние ранги при связях; пары с $m_k = \mathrm{NA}$ исключаются)
   на обоих множествах; eq. 8: $m_k \in M'$, если $r_S \ge r_{\min} = 0.5$ на обоих множествах;
   $M' = \{m_k : \dots\} \cup M_{\mathrm{det}}$ ($M_{\mathrm{det}}$ — метрики ``human_analog: false`` в ``eval.yaml``).
2. Потолок «человек — человек» с исключением одной метки: у пары откладывается случайная метка $h^{(r)}$,
   остальные усредняются в $\bar h^{(-r)}$; потолок $r_S(h^{(r)}, \bar h^{(-r)})$ сравнивается с
   $r_S(m_k, \bar h^{(-r)})$ на тех же парах и тех же средних; точечная оценка — среднее по ``ceiling_draws``
   случайным выборам, в бутстрепе выбор повторяется в каждом повторе.
3. $\alpha_h$ Криппендорфа по меткам исполнителей (строки — исполнители, единицы — пары): порядковая на трёх
   уровнях (верно 2, частично 1, неверно и отказ 0) и номинальная на четырёх метках; наблюдаемое согласие
   (доля совпавших пар меток внутри единицы) и распределение меток.
4. Устойчивость по половинам $G_h$ (разбиение вопросов, стратифицированное по типу вопроса): $r_S$ на половинах
   зафиксированного разбиения и доля из ``split_half_splits`` случайных разбиений, в которых метрика, прошедшая
   порог на одной половине, проходит его и на другой.
5. Согласованность внутри вопроса: доля пар систем одного вопроса, которые метрика упорядочивает так же, как
   $\bar h$ (среди пар, различимых и метрикой, и людьми), и $\gamma = (C - D) / (C + D)$.
6. Детектор отказа (строгий или мягкий, ``refusal_strict``/``refusal_soft`` в ``per_item``) против метки
   большинства «отказ» по системам: TP, FP, FN, TN, точность и полнота.
7. $\kappa$ Коэна (и с линейными весами) между меткой жюри на трёх уровнях и меткой большинства на трёх уровнях;
   метка судьи отображается в $v \in \{1, 0.5, 0\}$ (correct, partial, incorrect и not_attempted), жюри — среднее
   $\bar v$ по судьям, уровень: $\bar v \ge 0.75$ — верно, $\bar v \le 0.25$ — неверно, иначе частично.
8. $H_4$: $r_S(m_J^{\mathrm{corr}}, \bar h) \ge 0.5$ на обоих множествах и порядковая $\alpha_h \ge 0.67$.
9. $H_5$ (нет смещения судьи в пользу или против системы): $b_f = \overline{(\bar v - \bar h)}$ по парам системы $f$,
   $d_f = b_f - \frac{1}{|\mathcal{H}_h| - 1} \sum_{f' \ne f} b_{f'}$; $H_5$ выполняется, если для каждой системы
   90 %-й интервал $d_f$ лежит в $[-0.10;\ 0.10]$ (эквивалентность), на каждом множестве из ``h5.sets``.

Каждый вывод даётся для жюри и для каждого судьи отдельно (``judge_corr_j1``, ``judge_corr_j2``; J1, J2).
Выход: ``results/tables/validation_{spearman,selection,ceiling,agreement,labels,split_half,concordance,refusal,
kappa,h5}.csv`` и ``validation_summary.json`` (без отметок времени: повторный запуск даёт те же файлы).
Запуск: ``python -m code.eval.validate_metrics`` (цель ``make validate``); ``--waves 1`` — только первая волна.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from itertools import combinations
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np

from code import REPO_ROOT, load_config

SEED = 20260917
B_DEFAULT = 10_000
HV_CONFIG = "code/configs/human_validation.yaml"
SUBSETS = ("all", "called")

LABELS = ("верно", "частично", "неверно", "отказ")
SCORE = {"верно": 1.0, "частично": 0.5, "неверно": 0.0, "отказ": 0.0}
LEVEL = {"верно": 2, "частично": 1, "неверно": 0, "отказ": 0}
JUDGE_VALUE = {"correct": 1.0, "partial": 0.5, "incorrect": 0.0, "not_attempted": 0.0}

_CHUNK = 2000          # строк бутстрепа за один проход векторного Спирмена
_TIE = 1e-12


# --- числовое ядро ------------------------------------------------------------------------------

def _finite(value: object) -> bool:
    return isinstance(value, (int, float, np.floating, np.integer)) and not isinstance(value, bool) \
        and math.isfinite(float(value))


def _codes(values: np.ndarray) -> tuple[np.ndarray, int]:
    """Значения → номера различных значений по возрастанию (округление до 1e-12 склеивает равные средние)."""
    v = np.round(np.asarray(values, dtype=float), 12)
    uniq, inverse = np.unique(v, return_inverse=True)
    return inverse.reshape(v.shape), int(uniq.size)


def _midranks(codes: np.ndarray, w: np.ndarray, n_codes: int) -> np.ndarray:
    r"""Средние ранги с кратностями: значение кода $c$ с суммарным весом $n_c$ получает ранг
    $\sum_{c' \le c} n_{c'} - (n_c - 1)/2$ — как у элемента, повторённого $w_j$ раз."""
    rows = w.shape[0]
    codes = np.broadcast_to(codes, w.shape)
    flat = (np.arange(rows)[:, None] * n_codes + codes).ravel()
    counts = np.bincount(flat, weights=w.ravel(), minlength=rows * n_codes).reshape(rows, n_codes)
    mid = np.cumsum(counts, axis=1) - (counts - 1.0) / 2.0
    return np.take_along_axis(mid, codes, axis=1)


def _weighted_pearson(x: np.ndarray, y: np.ndarray, w: np.ndarray) -> np.ndarray:
    sw = w.sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        dx = x - ((w * x).sum(axis=1) / sw)[:, None]
        dy = y - ((w * y).sum(axis=1) / sw)[:, None]
        sxx, syy, sxy = (w * dx * dx).sum(axis=1), (w * dy * dy).sum(axis=1), (w * dx * dy).sum(axis=1)
        r = sxy / np.sqrt(sxx * syy)
    constant = (sxx <= 1e-12 * (w * x * x).sum(axis=1)) | (syy <= 1e-12 * (w * y * y).sum(axis=1)) | (sw <= 0)
    return np.where(constant, np.nan, np.clip(r, -1.0, 1.0))


def weighted_spearman(x: np.ndarray, y: np.ndarray, w: np.ndarray) -> np.ndarray:
    r"""$r_S$ для каждой строки весов ``w`` ($R \times n$): Пирсон средних рангов, посчитанных с кратностями $w_j$.

    Совпадает с ``scipy.stats.spearmanr`` на выборке, где пара $j$ повторена $w_j$ раз (кластерный бутстреп —
    веса вопросов, разбиение пополам — веса 0/1). ``x``, ``y`` — вектор $(n,)$ или матрица $R \times n$ (своё
    значение в каждой строке). Строка, где одна из величин постоянна, даёт ``nan``."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    w = np.atleast_2d(np.asarray(w, dtype=float))
    out = np.empty(w.shape[0])
    for start in range(0, w.shape[0], _CHUNK):
        rows = slice(start, start + _CHUNK)
        ww = w[rows]
        xs, ys = (x[rows] if x.ndim == 2 else x), (y[rows] if y.ndim == 2 else y)
        (cx, nx), (cy, ny) = _codes(xs), _codes(ys)
        out[rows] = _weighted_pearson(_midranks(cx, ww, nx), _midranks(cy, ww, ny), ww)
    return out


def spearman(x: Sequence[float], y: Sequence[float]) -> float:
    """Коэффициент Спирмена со средними рангами при связях (``nan``, если одна из величин постоянна)."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if x.size < 2:
        return math.nan
    return float(weighted_spearman(x, y, np.ones((1, x.size)))[0])


def cluster_index(groups: Sequence) -> tuple[np.ndarray, list]:
    """Номер кластера (вопроса) каждой пары; кластеры — в порядке сортировки."""
    keys = sorted(set(groups))
    pos = {k: i for i, k in enumerate(keys)}
    return np.array([pos[g] for g in groups], dtype=int), keys


def question_weights(n_clusters: int, B: int = B_DEFAULT, seed: int = SEED) -> np.ndarray:
    """Кратности вопросов в $B$ бутстреп-выборках ($B \\times Q$), как ``golden_report._weights``."""
    rng = np.random.default_rng(seed)
    return rng.multinomial(n_clusters, np.full(n_clusters, 1.0 / n_clusters), size=B).astype(float)


def cluster_weights(groups: Sequence, B: int = B_DEFAULT, seed: int = SEED) -> np.ndarray:
    """Веса пар в кластерном бутстрепе по вопросам ($B \\times n$): пара наследует кратность своего вопроса."""
    idx, keys = cluster_index(groups)
    return question_weights(len(keys), B, seed)[:, idx]


def percentile_ci(samples: np.ndarray, level: float = 0.95) -> tuple[float, float]:
    """Перцентильный интервал уровня ``level`` по конечным значениям выборки."""
    s = np.asarray(samples, dtype=float)
    s = s[np.isfinite(s)]
    if s.size == 0:
        return math.nan, math.nan
    tail = (1.0 - level) / 2.0 * 100.0
    lo, hi = np.percentile(s, [tail, 100.0 - tail])
    return float(lo), float(hi)


def _nanmean(values: np.ndarray) -> float:
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    return float(v.mean()) if v.size else math.nan


# --- корреляция с людьми -----------------------------------------------------------------------

@dataclass(frozen=True)
class SpearmanResult:
    r"""$r_S$ с кластерным бутстреп-интервалом; ``n`` — пары $(i, f)$ без NA, ``n_questions`` — вопросы."""

    metric: str
    subset: str
    r_s: float
    ci_low: float
    ci_high: float
    n: int
    n_questions: int
    n_boot: int      # повторы с определённым r_S (в остальных одна из величин постоянна)
    passed: bool     # r_s >= r_s_min


def spearman_with_ci(
    metric_values: Sequence[float | None],
    human_means: Sequence[float | None],
    clusters: Sequence | None = None,
    B: int = B_DEFAULT,
    ci_level: float = 0.95,
    seed: int = SEED,
    r_s_min: float = 0.5,
    metric: str = "",
    subset: str = "all",
) -> SpearmanResult:
    r"""$r_S(m_k, \bar h)$ по парам $(i, f)$ с перцентильным интервалом уровня ``ci_level`` из $B$ повторов
    кластерного бутстрепа по ``clusters`` (вопросам; ``None`` — каждая пара — свой кластер).

    Пары с $m_k = \mathrm{NA}$ или $\bar h = \mathrm{NA}$ исключаются. ``passed`` — $r_S \ge r_{\min}$ по точечной
    оценке; нижняя граница интервала приводится в таблице как консервативная проверка (docs/metrics.md, §11)."""
    keep = [j for j, (m, h) in enumerate(zip(metric_values, human_means)) if _finite(m) and _finite(h)]
    groups = [clusters[j] for j in keep] if clusters is not None else keep
    n, q = len(keep), len(set(groups))
    if n < 3:
        return SpearmanResult(metric, subset, math.nan, math.nan, math.nan, n, q, 0, False)
    x = np.array([metric_values[j] for j in keep], dtype=float)
    y = np.array([human_means[j] for j in keep], dtype=float)
    r = spearman(x, y)
    boots = weighted_spearman(x, y, cluster_weights(groups, B, seed))
    lo, hi = percentile_ci(boots, ci_level)
    return SpearmanResult(metric, subset, r, lo, hi, n, q, int(np.isfinite(boots).sum()),
                          bool(math.isfinite(r) and r >= r_s_min))


@dataclass(frozen=True)
class CeilingResult:
    r"""Потолок $r_S(h^{(r)}, \bar h^{(-r)})$ и $r_S(m_k, \bar h^{(-r)})$ на тех же парах;
    ``gap`` — второе минус первое."""

    metric: str
    subset: str
    ceiling: float
    ceiling_ci_low: float
    ceiling_ci_high: float
    metric_r_s: float
    metric_ci_low: float
    metric_ci_high: float
    gap: float
    gap_ci_low: float
    gap_ci_high: float
    n: int
    n_questions: int


def human_ceiling(
    label_scores: Sequence[Sequence[float]],
    metric_values: Sequence[float | None],
    clusters: Sequence,
    B: int = B_DEFAULT,
    ci_level: float = 0.95,
    seed: int = SEED,
    draws: int = 200,
    metric: str = "",
    subset: str = "all",
) -> CeilingResult:
    r"""Потолок с исключением одной метки (пул исполнителей, а не три постоянных аннотатора).

    Для пары с $k \ge 2$ метками случайно (равновероятно) выбирается отложенная метка $h^{(r)}$,
    $\bar h^{(-r)} = (\sum h - h^{(r)}) / (k - 1)$. Точечные оценки — средние по ``draws`` выборам
    $r_S(h^{(r)}, \bar h^{(-r)})$ и $r_S(m_k, \bar h^{(-r)})$; интервалы — кластерный бутстреп, в каждом повторе
    отложенная метка выбирается заново. Пары с одной меткой и с $m_k = \mathrm{NA}$ не участвуют."""
    keep = [j for j, (ls, m) in enumerate(zip(label_scores, metric_values)) if len(ls) >= 2 and _finite(m)]
    groups = [clusters[j] for j in keep]
    n, q = len(keep), len(set(groups))
    if n < 3:
        return CeilingResult(metric, subset, *([math.nan] * 9), n, q)
    k = np.array([len(label_scores[j]) for j in keep])
    labels = np.full((n, int(k.max())), np.nan)
    for row, j in enumerate(keep):
        labels[row, :k[row]] = label_scores[j]
    total = np.nansum(labels, axis=1)
    m = np.array([metric_values[j] for j in keep], dtype=float)
    rng = np.random.default_rng([seed, 1])

    def held_out(rows: int) -> tuple[np.ndarray, np.ndarray]:
        idx = np.minimum((rng.random((rows, n)) * k).astype(int), k - 1)
        x = labels[np.arange(n)[None, :], idx]
        return x, (total[None, :] - x) / (k - 1)[None, :]

    x, y = held_out(draws)
    ones = np.ones((draws, n))
    ceiling, met = _nanmean(weighted_spearman(x, y, ones)), _nanmean(weighted_spearman(m, y, ones))
    xb, yb = held_out(B)
    w = cluster_weights(groups, B, seed)
    cb, mb = weighted_spearman(xb, yb, w), weighted_spearman(m, yb, w)
    return CeilingResult(metric, subset, ceiling, *percentile_ci(cb, ci_level), met, *percentile_ci(mb, ci_level),
                         met - ceiling, *percentile_ci(mb - cb, ci_level), n, q)


# --- согласие людей ----------------------------------------------------------------------------

def unit_counts(units: Sequence[Sequence], categories: Sequence) -> np.ndarray:
    """Таблица «единица × категория» (число меток)."""
    pos = {c: i for i, c in enumerate(categories)}
    c = np.zeros((len(units), len(categories)))
    for u, labels in enumerate(units):
        for label in labels:
            c[u, pos[label]] += 1
    return c


def alpha_from_counts(counts: np.ndarray, weights: np.ndarray | None = None, level: str = "nominal",
                      values: Sequence[float] | None = None) -> np.ndarray:
    r"""$\alpha = 1 - (n - 1) \sum_{c,k} o_{ck}\,\delta^2_{ck} / \sum_{c,k} n_c n_k\,\delta^2_{ck}$ по таблице
    «единица × категория» (категории упорядочены для ``ordinal`` и ``interval``).

    $o_{ck} = \sum_u (n_{uc} n_{uk} - [c = k]\, n_{uc}) / (m_u - 1)$ — матрица совпадений, $n_c = \sum_k o_{ck}$;
    $\delta^2$: ``nominal`` — $[c \ne k]$; ``interval`` — $(v_c - v_k)^2$; ``ordinal`` —
    $(\sum_{g=c}^{k} n_g - (n_c + n_k)/2)^2$ (Krippendorff, 2011). ``weights`` — веса единиц (строки — повторы
    бутстрепа); единицы с менее чем двумя метками не участвуют."""
    c = np.asarray(counts, dtype=float)
    m = c.sum(axis=1)
    keep = m >= 2
    c, m = c[keep], m[keep]
    w = np.ones((1, c.shape[0])) if weights is None else np.atleast_2d(np.asarray(weights, dtype=float))[:, keep]
    if c.shape[0] == 0:
        return np.full(w.shape[0], np.nan)
    n_cat = c.shape[1]
    eye = np.eye(n_cat)
    pair = (c[:, :, None] * c[:, None, :] - c[:, :, None] * eye[None]) / (m - 1.0)[:, None, None]
    o = (w @ pair.reshape(c.shape[0], -1)).reshape(-1, n_cat, n_cat)
    nc = o.sum(axis=2)
    n = nc.sum(axis=1)
    if level == "nominal":
        d2 = np.broadcast_to(1.0 - eye, o.shape)
    elif level == "interval":
        v = np.arange(n_cat, dtype=float) if values is None else np.asarray(values, dtype=float)
        d2 = np.broadcast_to((v[:, None] - v[None, :]) ** 2, o.shape)
    elif level == "ordinal":
        idx = np.arange(n_cat)
        lo, hi = np.minimum.outer(idx, idx), np.maximum.outer(idx, idx)
        cs = np.cumsum(nc, axis=1)
        between = cs[:, hi] - cs[:, lo] + nc[:, lo]
        d2 = (between - (nc[:, lo] + nc[:, hi]) / 2.0) ** 2
    else:
        raise ValueError(f"шкала {level!r} не поддерживается")
    do = (o * d2).sum(axis=(1, 2))
    de = (nc[:, :, None] * nc[:, None, :] * d2).sum(axis=(1, 2))
    with np.errstate(invalid="ignore", divide="ignore"):
        return 1.0 - (n - 1.0) * do / de


def observed_agreement(counts: np.ndarray, weights: np.ndarray | None = None) -> np.ndarray:
    r"""Доля совпавших упорядоченных пар меток внутри единиц:
    $\sum_u \sum_c n_{uc}(n_{uc} - 1) / \sum_u m_u(m_u - 1)$."""
    c = np.asarray(counts, dtype=float)
    m = c.sum(axis=1)
    keep = m >= 2
    agree, pairs = (c * (c - 1.0)).sum(axis=1)[keep], (m * (m - 1.0))[keep]
    w = np.ones((1, int(keep.sum()))) if weights is None else np.atleast_2d(weights)[:, keep]
    with np.errstate(invalid="ignore", divide="ignore"):
        return (w @ agree) / (w @ pairs)


def cohen_kappa(a: Sequence[int], b: Sequence[int], n_categories: int, weights: np.ndarray | None = None,
                weighting: str | None = None) -> np.ndarray:
    r"""$\kappa$ Коэна $= 1 - \sum_{ij} d_{ij} p_{ij} / \sum_{ij} d_{ij} p_{i\cdot} p_{\cdot j}$ для двух разметок
    ``a``, ``b`` с категориями $0, \dots, C - 1$; $d_{ij} = [i \ne j]$ (без весов), $|i - j| / (C - 1)$ (``linear``)
    или $((i - j) / (C - 1))^2$ (``quadratic``). ``weights`` — веса пар (строки — повторы бутстрепа)."""
    a, b = np.asarray(a, dtype=int), np.asarray(b, dtype=int)
    w = np.ones((1, a.size)) if weights is None else np.atleast_2d(np.asarray(weights, dtype=float))
    rows, size = w.shape[0], n_categories * n_categories
    flat = (np.arange(rows)[:, None] * size + (a * n_categories + b)[None, :]).ravel()
    o = np.bincount(flat, weights=w.ravel(), minlength=rows * size).reshape(rows, n_categories, n_categories)
    with np.errstate(invalid="ignore", divide="ignore"):
        o = o / o.sum(axis=(1, 2))[:, None, None]
    e = o.sum(axis=2)[:, :, None] * o.sum(axis=1)[:, None, :]
    i = np.arange(n_categories)
    if weighting is None:
        d = (i[:, None] != i[None, :]).astype(float)
    elif weighting == "linear":
        d = np.abs(i[:, None] - i[None, :]) / (n_categories - 1)
    elif weighting == "quadratic":
        d = ((i[:, None] - i[None, :]) / (n_categories - 1)) ** 2
    else:
        raise ValueError(f"веса {weighting!r} не поддерживаются")
    with np.errstate(invalid="ignore", divide="ignore"):
        return 1.0 - (o * d).sum(axis=(1, 2)) / (e * d).sum(axis=(1, 2))


# --- устойчивость и согласованность ------------------------------------------------------------

def concordance_table(metric: Sequence[float], human: Sequence[float], clusters: Sequence) -> tuple[np.ndarray, list]:
    """По вопросам: число пар систем [согласованных, несогласованных, связь только у метрики, связь только у людей,
    связь у обоих]."""
    idx, keys = cluster_index(clusters)
    table = np.zeros((len(keys), 5))
    members: dict[int, list[int]] = defaultdict(list)
    for j, q in enumerate(idx):
        members[q].append(j)
    for q, js in members.items():
        for a, b in combinations(js, 2):
            dm, dh = metric[a] - metric[b], human[a] - human[b]
            sm, sh = (0 if abs(dm) <= _TIE else int(np.sign(dm))), (0 if abs(dh) <= _TIE else int(np.sign(dh)))
            table[q, (0 if sm == sh else 1) if sm and sh else 2 if sh else 3 if sm else 4] += 1
    return table, keys


def within_question_concordance(metric_values: Sequence[float | None], human_means: Sequence[float | None],
                                clusters: Sequence, B: int = B_DEFAULT, ci_level: float = 0.95, seed: int = SEED,
                                metric: str = "", subset: str = "all") -> dict:
    r"""Согласованность внутри вопроса: $C / (C + D)$ и $\gamma = (C - D)/(C + D)$ по парам систем одного вопроса,
    где $C$ ($D$) — пары, упорядоченные метрикой так же (наоборот), как $\bar h$; связи считаются отдельно.
    Интервалы — кластерный бутстреп по вопросам."""
    keep = [j for j, (m, h) in enumerate(zip(metric_values, human_means)) if _finite(m) and _finite(h)]
    x = [float(metric_values[j]) for j in keep]
    y = [float(human_means[j]) for j in keep]
    table, keys = concordance_table(x, y, [clusters[j] for j in keep])
    row = {"metric": metric, "subset": subset, "n_questions": len(keys)}
    if not keys:
        return {**row, "system_pairs": 0}
    w = np.vstack([np.ones((1, len(keys))), question_weights(len(keys), B, seed)])
    agg = w @ table
    with np.errstate(invalid="ignore", divide="ignore"):
        conc = agg[:, 0] / (agg[:, 0] + agg[:, 1])
        gamma = (agg[:, 0] - agg[:, 1]) / (agg[:, 0] + agg[:, 1])
    total = table.sum(axis=0)
    return {**row, "system_pairs": int(total.sum()), "concordant": int(total[0]), "discordant": int(total[1]),
            "tied_metric_only": int(total[2]), "tied_human_only": int(total[3]), "tied_both": int(total[4]),
            "concordance": float(conc[0]), **_ci_fields("concordance", conc[1:], ci_level),
            "gamma": float(gamma[0]), **_ci_fields("gamma", gamma[1:], ci_level)}


def split_half(metric_values: Sequence[float | None], human_means: Sequence[float | None], clusters: Sequence,
               strata: Mapping | None = None, r_s_min: float = 0.5, n_splits: int = 1000, seed: int = SEED,
               metric: str = "", subset: str = "all") -> dict:
    r"""Проверка по половинам $G_h$: вопросы делятся пополам внутри страт (``strata``: вопрос → тип вопроса),
    $r_S$ считается на каждой половине. Первое разбиение (seed) — зафиксированное; ``replication_rate`` — доля
    случаев «прошла порог на одной половине → прошла и на другой» по ``n_splits`` разбиениям (обе стороны)."""
    keep = [j for j, (m, h) in enumerate(zip(metric_values, human_means)) if _finite(m) and _finite(h)]
    groups = [clusters[j] for j in keep]
    idx, keys = cluster_index(groups)
    row = {"metric": metric, "subset": subset, "n": len(keep), "n_questions": len(keys), "n_splits": n_splits}
    if len(keys) < 4:
        return row
    x = np.array([metric_values[j] for j in keep], dtype=float)
    y = np.array([human_means[j] for j in keep], dtype=float)
    by_stratum: dict[str, list[int]] = defaultdict(list)
    for i, key in enumerate(keys):
        by_stratum[str((strata or {}).get(key, ""))].append(i)
    rng = np.random.default_rng([seed, 2])
    half = np.zeros((n_splits, len(keys)), dtype=int)
    for s in range(n_splits):
        order = np.concatenate([rng.permutation(by_stratum[st]) for st in sorted(by_stratum)])
        half[s, order] = np.arange(order.size) % 2
    w1 = (half[:, idx] == 0).astype(float)
    r1, r2 = weighted_spearman(x, y, w1), weighted_spearman(x, y, 1.0 - w1)
    p1, p2 = np.nan_to_num(r1, nan=-2.0) >= r_s_min, np.nan_to_num(r2, nan=-2.0) >= r_s_min
    passed_once = int(p1.sum() + p2.sum())
    return {**row, "r_s_half1": float(r1[0]), "r_s_half2": float(r2[0]), "both_pass": bool(p1[0] and p2[0]),
            "both_pass_share": float((p1 & p2).mean()),
            "replication_rate": (2.0 * float((p1 & p2).sum()) / passed_once) if passed_once else math.nan,
            "median_abs_diff": float(np.nanmedian(np.abs(r1 - r2))) if np.isfinite(r1 - r2).any() else math.nan}


# --- судья против людей ------------------------------------------------------------------------

def jury_level(value: float | None) -> int | None:
    r"""$\bar v$ жюри → уровень: $\ge 0.75$ — 2 (верно), $\le 0.25$ — 0 (неверно/отказ), иначе 1 (частично)."""
    if value is None:
        return None
    return 2 if value >= 0.75 - _TIE else 0 if value <= 0.25 + _TIE else 1


def system_bias_equivalence(judge_values: Sequence[float | None], human_means: Sequence[float | None],
                            systems: Sequence[str], clusters: Sequence, margin: float = 0.10,
                            ci_level: float = 0.90, B: int = B_DEFAULT, seed: int = SEED, judge: str = "jury",
                            subset: str = "all") -> tuple[list[dict], bool]:
    r"""$H_5$: смещение судьи по системам и проверка эквивалентности.

    $b_f$ — среднее $v_{i,f} - \bar h_{i,f}$ по парам системы $f$ ($v$ — метка судьи, отображённая в 1/0.5/0);
    $d_f = b_f - \operatorname{mean}_{f' \ne f} b_{f'}$. Интервалы уровня ``ci_level`` — кластерный бутстреп по
    вопросам (в повторе средние пересчитываются с кратностями). Система в пределах границы, если интервал $d_f$
    лежит в $[-\mathrm{margin}, \mathrm{margin}]$; второе значение — все системы в пределах (и их не меньше двух)."""
    keep = [j for j, (v, h) in enumerate(zip(judge_values, human_means)) if _finite(v) and _finite(h)]
    if not keep:
        return [], False
    names = sorted({systems[j] for j in keep})
    d = np.array([float(judge_values[j]) - float(human_means[j]) for j in keep])
    onehot = np.zeros((len(keep), len(names)))
    for row, j in enumerate(keep):
        onehot[row, names.index(systems[j])] = 1.0
    w = np.vstack([np.ones((1, len(keep))), cluster_weights([clusters[j] for j in keep], B, seed)])
    with np.errstate(invalid="ignore", divide="ignore"):
        bias = (w @ (onehot * d[:, None])) / (w @ onehot)
        valid = np.isfinite(bias)
        filled = np.where(valid, bias, 0.0)
        others = (filled.sum(axis=1, keepdims=True) - filled) / (valid.sum(axis=1, keepdims=True) - valid)
        diff = np.where(valid, bias - others, np.nan)
    rows, holds = [], len(names) >= 2
    for f, name in enumerate(names):
        lo, hi = percentile_ci(diff[1:, f], ci_level)
        within = bool(math.isfinite(lo) and lo >= -margin and hi <= margin)
        holds = holds and within
        rows.append({"judge": judge, "subset": subset, "system_id": name, "n": int(onehot[:, f].sum()),
                     "bias": float(bias[0, f]), **_ci_fields("bias", bias[1:, f], ci_level),
                     "diff_vs_others": float(diff[0, f]), "diff_ci_low": lo, "diff_ci_high": hi,
                     "margin": margin, "within_margin": within})
    return rows, holds


# --- отбор M' и решения -------------------------------------------------------------------------

def _covers(result: SpearmanResult | None, r_s_min: float) -> bool:
    r"""Интервал $r_S$ накрывает порог $r_{\min}$ — метрика «пограничная» (docs/metrics.md, §11, п. 6): её вклад
    в $Q(f)$ проверяется в анализе чувствительности."""
    return bool(result is not None and math.isfinite(result.ci_low) and math.isfinite(result.ci_high)
                and result.ci_low <= r_s_min <= result.ci_high)


def select_validated_metrics(
    results_all: Mapping[str, SpearmanResult],
    results_called: Mapping[str, SpearmanResult],
    direct_include: Sequence[str] = (),
    order: Sequence[str] = (),
) -> list[str]:
    r"""$M' = \{m_k : r_S(m_k, \bar h) \ge r_{\min}$ на всех парах и на вызовах судьи$\} \cup M_{\mathrm{det}}$.

    ``direct_include`` — метрики $M_{\mathrm{det}}$ (``human_analog: false`` в ``eval.yaml``); ``order`` — порядок
    ``eval.yaml`` (если задан, в $M'$ попадают только метрики из него)."""
    validated = {m for m, r in results_all.items()
                 if r.passed and m in results_called and results_called[m].passed}
    universe = list(order) if order else sorted(set(results_all) | set(direct_include))
    return [m for m in universe if m in validated or m in direct_include]


def primary_metric_decision(m_prime: Sequence[str], primary: str = "judge_corr", fallback: str = "f1") -> dict:
    """Правило ADR-034: первичная метрика — ``primary``, если она в $M'$; иначе ``fallback`` только для $H_3$
    (один промпт внутри модели), а $H_1$/$H_2$ не проверяются валидированной метрикой; если обе не прошли —
    детерминированные метрики только описательно."""
    if primary in m_prime:
        return {"branch": primary, "primary": primary, "h3_metric": primary, "h1_h2_testable": True}
    if fallback in m_prime:
        return {"branch": fallback, "primary": fallback, "h3_metric": fallback, "h1_h2_testable": False}
    return {"branch": "none", "primary": None, "h3_metric": None, "h1_h2_testable": False}


# --- данные ------------------------------------------------------------------------------------

def _majority(values: Sequence) -> object | None:
    """Значение строгого большинства (больше половины меток) или ``None``."""
    if not values:
        return None
    value, count = Counter(values).most_common(1)[0]
    return value if count * 2 > len(values) else None


@dataclass
class Pair:
    """Пара (вопрос, система): метки исполнителей или автоматическая метка, метрики, метки судей, флаги."""

    position_id: str
    system_id: str
    raters: list[str] = field(default_factory=list)
    labels: list[str] = field(default_factory=list)
    auto_label: str | None = None
    auto_rule: str | None = None
    metrics: dict[str, float | None] = field(default_factory=dict)
    judge_labels: dict[str, str | None] = field(default_factory=dict)
    deterministic: bool | None = None
    failed: bool = False
    refusal_strict: bool | None = None
    refusal_soft: bool | None = None
    question_type: str | None = None
    answer_type: str | None = None
    wave: int | None = None

    @property
    def rated(self) -> bool:
        return bool(self.labels)

    @property
    def auto(self) -> bool:
        return not self.labels and self.auto_label is not None

    @property
    def scores(self) -> list[float]:
        return [SCORE[label] for label in self.labels]

    @property
    def all_labels(self) -> list[str]:
        return list(self.labels) if self.labels else ([self.auto_label] if self.auto_label else [])

    @property
    def h_mean(self) -> float | None:
        labels = self.all_labels
        return sum(SCORE[label] for label in labels) / len(labels) if labels else None

    @property
    def majority4(self) -> str | None:
        return _majority(self.all_labels)

    @property
    def majority3(self) -> int | None:
        return _majority([LEVEL[label] for label in self.all_labels])

    @property
    def called(self) -> bool:
        """Пара входит в множество вызовов судьи."""
        return self.rated and self.deterministic is False and self.majority4 != "отказ"

    def judge_value(self, judges: Sequence[str], values: Mapping[str, float] = JUDGE_VALUE) -> float | None:
        """$\\bar v$ по судьям ``judges`` с известной меткой."""
        v = [values[label] for j in judges if (label := self.judge_labels.get(j)) in values]
        return sum(v) / len(v) if v else None


def _num(value: object) -> float | None:
    if value is None or isinstance(value, bool):
        return None if value is None else float(value)
    if isinstance(value, (int, float)):
        return float(value) if math.isfinite(value) else None
    text = str(value).strip()
    if text.lower() in {"", "na", "nan", "none", "null"}:
        return None
    try:
        x = float(text)
    except ValueError:
        return None
    return x if math.isfinite(x) else None


def _flag(value: object) -> bool | None:
    x = _num(value)
    if x is not None:
        return bool(x)
    text = str(value or "").strip().lower()
    return True if text in {"true", "yes"} else False if text in {"false", "no"} else None


def read_csv(path: Path) -> list[dict]:
    with open(path, encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def read_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def build_pairs(
    ratings: Sequence[Mapping],
    auto: Sequence[Mapping] = (),
    per_item: Sequence[Mapping] = (),
    judge_rows: Sequence[Mapping] = (),
    gh: Sequence[Mapping] = (),
    systems: Sequence[str] | None = None,
    candidates: Mapping[str, str] | None = None,
    judges: Mapping[str, str] | None = None,
    waves: Sequence[int] | None = None,
) -> list[Pair]:
    r"""Пары $(i, f)$ из меток исполнителей и автоматических меток с присоединёнными метриками и метками судей.

    ``candidates`` — метрика → столбец ``per_item``; ``judges`` — судья → столбец с его меткой. Флаг
    ``deterministic`` берётся из ``judge.jsonl`` (``judge_rows``; действует последняя строка на пару и судью —
    дозапуск дописывает оценку нового ответа в конец), а без них выводится из ``per_item``: сбой, EM = 1
    или строгий отказ. Пары ограничены системами ``systems``, вопросами ``gh`` и волнами ``waves``."""
    candidates = dict(candidates or {})
    judges = dict(judges or {})
    gh_info = {r["position_id"]: r for r in gh}
    allowed_waves = {int(w) for w in waves} if waves else None
    pairs: dict[tuple[str, str], Pair] = {}

    def wanted(pid: str, sid: str) -> bool:
        if systems is not None and sid not in systems:
            return False
        if gh_info:
            info = gh_info.get(pid)
            if info is None:
                return False
            if allowed_waves is not None and int(info.get("gh_wave") or 0) not in allowed_waves:
                return False
        return True

    for r in ratings:
        key = (r["position_id"], r["system_id"])
        if r["label"] not in SCORE:
            raise ValueError(f"{key}: неизвестная метка {r['label']!r}")
        if wanted(*key):
            pair = pairs.setdefault(key, Pair(*key))
            if r["rater"] in pair.raters:
                raise ValueError(f"{key}: у исполнителя {r['rater']} две метки")
            pair.raters.append(r["rater"])
            pair.labels.append(r["label"])
    for r in auto:
        key = (r["position_id"], r["system_id"])
        if r["label"] not in SCORE:
            raise ValueError(f"{key}: неизвестная автоматическая метка {r['label']!r}")
        if wanted(*key):
            pair = pairs.setdefault(key, Pair(*key))
            pair.auto_label, pair.auto_rule = r["label"], r.get("rule")

    rows: dict[tuple[str, str], Mapping] = {}
    for r in per_item:
        key = (r.get("position_id"), r.get("system_id"))
        if key in pairs:
            if key in rows:
                raise ValueError(f"{key}: пара встречается в per_item дважды")
            rows[key] = r
    latest: dict[tuple, Mapping] = {}            # действующая строка — последняя на (пара, судья), как в run_judge
    for r in judge_rows:
        key = (r.get("position_id"), r.get("system_id"))
        if key in pairs and (r.get("task") in (None, "correctness")):
            latest[(*key, r.get("judge_id"))] = r
    determined: dict[tuple[str, str], list[bool]] = defaultdict(list)
    judged: dict[tuple[str, str], dict[str, str]] = defaultdict(dict)
    for (pid, sid, jid), r in latest.items():
        determined[(pid, sid)].append(bool(r.get("deterministic")))
        judged[(pid, sid)][jid] = r.get("label")
    for key, pair in pairs.items():
        info = gh_info.get(key[0]) or {}
        pair.question_type = info.get("question_type")
        pair.answer_type = info.get("answer_type")
        pair.wave =int(info["gh_wave"]) if info.get("gh_wave") not in (None, "") else None
        row = rows.get(key)
        if row is not None:
            pair.metrics = {name: _num(row.get(col)) for name, col in candidates.items() if col in row}
            pair.judge_labels = {j: (row.get(col) or None) for j, col in judges.items() if col in row}
            pair.failed = bool(_flag(row.get("failed")))
            pair.refusal_strict = _flag(row.get("refusal_strict"))
            pair.refusal_soft = _flag(row.get("refusal_soft"))
            pair.deterministic = bool(pair.failed or _num(row.get("em")) == 1.0 or pair.refusal_strict)
        if key in determined:
            pair.deterministic = all(determined[key])
            for j in judges:
                if pair.judge_labels.get(j) is None:
                    pair.judge_labels[j] = judged[key].get(j)
    return [pairs[k] for k in sorted(pairs)]


# --- расчёт -------------------------------------------------------------------------------------

def _ci_fields(name: str, samples: np.ndarray, level: float) -> dict:
    lo, hi = percentile_ci(samples, level)
    return {f"{name}_ci_low": lo, f"{name}_ci_high": hi}


def agreement_rows(pairs: Sequence[Pair], subset: str, B: int, ci_level: float, seed: int) -> list[dict]:
    r"""$\alpha_h$ (порядковая, три уровня; номинальная, четыре метки) и наблюдаемое согласие по меткам исполнителей.

    Точечная $\alpha$ сверяется с ``code.annotation.agreement.krippendorff_alpha`` (строки — исполнители)."""
    from code.annotation.agreement import krippendorff_alpha

    rated = [p for p in pairs if p.rated]
    if not rated:
        return []
    raters = sorted({r for p in rated for r in p.raters}, key=lambda r: (len(r), r))
    position = {r: i for i, r in enumerate(raters)}
    w = cluster_weights([p.position_id for p in rated], B, seed)
    out = []
    for scale, level, categories, convert in (("ordinal3", "ordinal", [0, 1, 2], LEVEL.get),
                                              ("nominal4", "nominal", list(LABELS), lambda x: x)):
        units = [[convert(label) for label in p.labels] for p in rated]
        counts = unit_counts(units, categories)
        matrix: list[list] = [[None] * len(rated) for _ in raters]
        for u, p in enumerate(rated):
            for rater, label in zip(p.raters, p.labels):
                matrix[position[rater]][u] = convert(label)
        reference = krippendorff_alpha(matrix, level=level)
        alpha = float(alpha_from_counts(counts, level=level)[0])
        if math.isfinite(reference) and abs(alpha - reference) > 1e-6:
            raise AssertionError(f"alpha {scale}: {alpha} против {reference} (krippendorff)")
        agree = observed_agreement(counts, np.vstack([np.ones((1, len(rated))), w]))
        out.append({"scale": scale, "subset": subset, "units": int((counts.sum(axis=1) >= 2).sum()),
                    "questions": len({p.position_id for p in rated}), "raters": len(raters),
                    "labels": int(counts.sum()), "alpha": alpha,
                    **_ci_fields("alpha", alpha_from_counts(counts, w, level=level), ci_level),
                    "observed_agreement": float(agree[0]), **_ci_fields("observed_agreement", agree[1:], ci_level)})
    return out


def label_rows(pairs: Sequence[Pair]) -> list[dict]:
    """Распределение меток исполнителей и автоматических меток по системам и в целом."""
    counts: dict[tuple[str, str], Counter] = defaultdict(Counter)
    for p in pairs:
        for system in (p.system_id, "all"):
            if p.rated:
                counts[(system, "raters")].update(p.labels)
            elif p.auto_label:
                counts[(system, "auto")][p.auto_label] += 1
    out = []
    for (system, source), c in sorted(counts.items(), key=lambda kv: (kv[0][0] == "all", kv[0])):
        total = sum(c.values())
        for label in LABELS:
            out.append({"system_id": system, "source": source, "label": label, "n": c[label],
                        "share": c[label] / total if total else math.nan})
    return out


def refusal_rows(pairs: Sequence[Pair]) -> list[dict]:
    """Детектор отказа (строгий или мягкий; отдельно только строгий) против метки большинства «отказ»."""
    table: dict[str, Counter] = defaultdict(Counter)
    for p in pairs:
        for system in (p.system_id, "all"):
            if p.auto:
                table[system]["auto_" + (p.auto_rule or "label").split(":")[0]] += 1
                continue
            if not p.rated or p.failed or p.refusal_strict is None:
                continue
            majority = p.majority4
            if majority is None:
                table[system]["no_majority"] += 1
                continue
            human = majority == "отказ"
            for name, detected in (("any", bool(p.refusal_strict or p.refusal_soft)),
                                   ("strict", bool(p.refusal_strict))):
                cell = ("tp" if human else "fp") if detected else ("fn" if human else "tn")
                table[system][f"{name}_{cell}"] += 1
    out = []
    for system in sorted(table, key=lambda s: (s == "all", s)):
        c = table[system]
        row = {"system_id": system, "auto_strict_refusal": c["auto_strict_refusal"], "auto_failure": c["auto_failure"],
               "no_majority": c["no_majority"]}
        for name in ("any", "strict"):
            tp, fp, fn, tn = (c[f"{name}_{k}"] for k in ("tp", "fp", "fn", "tn"))
            row.update({f"{name}_tp": tp, f"{name}_fp": fp, f"{name}_fn": fn, f"{name}_tn": tn,
                        f"{name}_precision": tp / (tp + fp) if tp + fp else math.nan,
                        f"{name}_recall": tp / (tp + fn) if tp + fn else math.nan,
                        f"{name}_accuracy": (tp + tn) / (tp + fp + fn + tn) if tp + fp + fn + tn else math.nan})
        out.append(row)
    return out


def kappa_row(pairs: Sequence[Pair], judges: Sequence[str], name: str, subset: str, B: int, ci_level: float,
              seed: int, values: Mapping[str, float] = JUDGE_VALUE) -> dict:
    """$\\kappa$ Коэна (без весов и с линейными весами) между уровнем жюри и уровнем большинства."""
    data = [(jury_level(p.judge_value(judges, values)), p.majority3, p.position_id) for p in pairs]
    data = [(a, b, q) for a, b, q in data if a is not None and b is not None]
    row = {"judge": name, "subset": subset, "n": len(data), "n_questions": len({q for *_, q in data})}
    if len(data) < 2:
        return row
    a, b = [d[0] for d in data], [d[1] for d in data]
    w = np.vstack([np.ones((1, len(data))), cluster_weights([d[2] for d in data], B, seed)])
    kappa, linear = cohen_kappa(a, b, 3, w), cohen_kappa(a, b, 3, w, weighting="linear")
    return {**row, "agreement": float(np.mean(np.array(a) == np.array(b))), "kappa": float(kappa[0]),
            **_ci_fields("kappa", kappa[1:], ci_level), "kappa_linear": float(linear[0]),
            **_ci_fields("kappa_linear", linear[1:], ci_level)}


def run_validation(pairs: Sequence[Pair], settings: Mapping, *, metrics_order: Sequence[str] = (),
                   direct_include: Sequence[str] = ()) -> dict:
    """Все таблицы и сводка по парам ``pairs``; ``settings`` — блок ``validation`` конфигурации."""
    B = int(settings.get("B", B_DEFAULT))
    seed = int(settings.get("seed", SEED))
    ci = float(settings.get("ci_level", 0.95))
    r_min = float(settings.get("r_s_min", 0.5))
    alpha_min = float(settings.get("alpha_min", 0.67))
    judges = dict(settings.get("judges") or {"J1": "judge_label_j1", "J2": "judge_label_j2"})
    values = dict(settings.get("judge_label_value") or JUDGE_VALUE)
    h5 = dict(settings.get("h5") or {})
    sets = {"all": [p for p in pairs if p.h_mean is not None], "called": [p for p in pairs if p.called]}
    candidates = [m for m in (settings.get("candidates") or {}) if any(m in p.metrics for p in pairs)]
    judge_variants = {"jury": list(judges), **{j: [j] for j in judges}}

    tables: dict[str, list[dict]] = defaultdict(list)
    results: dict[str, dict[str, SpearmanResult]] = {s: {} for s in SUBSETS}
    for subset, ps in sets.items():
        clusters = [p.position_id for p in ps]
        human = [p.h_mean for p in ps]
        strata = {p.position_id: p.question_type for p in ps}
        for m in candidates:
            vals = [p.metrics.get(m) for p in ps]
            res = spearman_with_ci(vals, human, clusters, B, ci, seed, r_min, m, subset)
            results[subset][m] = res
            tables["spearman"].append(asdict(res))
            tables["ceiling"].append(asdict(human_ceiling([p.scores for p in ps], vals, clusters, B, ci, seed,
                                                          int(settings.get("ceiling_draws", 200)), m, subset)))
            tables["concordance"].append(within_question_concordance(vals, human, clusters, B, ci, seed, m, subset))
            tables["split_half"].append(split_half(vals, human, clusters, strata, r_min,
                                                   int(settings.get("split_half_splits", 1000)), seed, m, subset))
        tables["agreement"].extend(agreement_rows(ps, subset, B, ci, seed))
        for name, js in judge_variants.items():
            tables["kappa"].append(kappa_row(ps, js, name, subset, B, ci, seed, values))
    name_types = [str(t) for t in (settings.get("names_answer_types") or [])]
    names = [p for p in sets["all"] if p.answer_type in name_types]
    if names:                       # описательно: в отбор M', H4 и H5 не входит
        clusters, human = [p.position_id for p in names], [p.h_mean for p in names]
        for m in candidates:
            tables["spearman"].append(asdict(spearman_with_ci([p.metrics.get(m) for p in names], human, clusters,
                                                               B, ci, seed, r_min, m, "names")))
    tables["labels"] = label_rows(sets["all"])
    tables["refusal"] = refusal_rows(sets["all"])

    h5_summary = {}
    for name, js in judge_variants.items():
        verdicts = {}
        for subset in h5.get("sets") or list(SUBSETS):
            ps = sets[subset]
            rows, holds = system_bias_equivalence([p.judge_value(js, values) for p in ps], [p.h_mean for p in ps],
                                                  [p.system_id for p in ps], [p.position_id for p in ps],
                                                  float(h5.get("margin", 0.10)), float(h5.get("ci_level", 0.90)),
                                                  B, seed, name, subset)
            tables["h5"].extend(rows)
            verdicts[subset] = holds
        h5_summary[name] = {"holds": bool(verdicts) and all(verdicts.values()), "sets": verdicts}

    alpha = {r["scale"]: r["alpha"] for r in tables["agreement"] if r["subset"] == "all"}
    m_prime = select_validated_metrics(results["all"], results["called"], direct_include, metrics_order)
    borderline: dict[str, bool] = {}
    for m in list(metrics_order) + [c for c in candidates if c not in metrics_order]:
        ra, rc = results["all"].get(m), results["called"].get(m)
        passes = bool(ra is not None and ra.passed and rc is not None and rc.passed)
        status = ("M_det" if m in direct_include else "нет данных" if ra is None
                  else "прошла" if passes else "не прошла")
        cover_all, cover_called = _covers(ra, r_min), _covers(rc, r_min)
        borderline[m] = cover_all or cover_called
        tables["selection"].append({
            "metric": m, "in_eval_yaml": m in metrics_order, "status": status, "passes_eq8": passes,
            "in_m_prime": m in m_prime, "borderline_all": cover_all, "borderline_called": cover_called,
            "r_s_all": ra.r_s if ra else math.nan, "ci_low_all": ra.ci_low if ra else math.nan,
            "ci_high_all": ra.ci_high if ra else math.nan, "r_s_called": rc.r_s if rc else math.nan,
            "ci_low_called": rc.ci_low if rc else math.nan, "ci_high_called": rc.ci_high if rc else math.nan})
    ordinal = alpha.get("ordinal3", math.nan)
    h4 = {}
    for m in [c for c in candidates if c.startswith(str(settings.get("primary", "judge_corr")))]:
        ra, rc = results["all"][m], results["called"].get(m)
        h4[m] = {"r_s_all": ra.r_s, "ci_all": [ra.ci_low, ra.ci_high],
                 "r_s_called": rc.r_s if rc else math.nan, "ci_called": [rc.ci_low, rc.ci_high] if rc else None,
                 "alpha_ordinal": ordinal,
                 "holds": bool(ra.passed and rc is not None and rc.passed and math.isfinite(ordinal)
                               and ordinal >= alpha_min)}
    by_construction = sum(p.auto or bool(p.deterministic) for p in sets["all"])
    summary = {
        "n": {"pairs_all": len(sets["all"]), "pairs_called": len(sets["called"]),
              "pairs_rated": sum(p.rated for p in sets["all"]), "pairs_auto": sum(p.auto for p in sets["all"]),
              "questions": len({p.position_id for p in sets["all"]}),
              "raters": len({r for p in sets["all"] for r in p.raters}),
              "labels": sum(len(p.labels) for p in sets["all"]),
              "share_by_construction": by_construction / len(sets["all"]) if sets["all"] else math.nan,
              **({"pairs_names": len(names), "questions_names": len({p.position_id for p in names})}
                 if name_types else {})},
        "alpha_h": alpha,
        "h4": h4,
        "h5": h5_summary,
        "m_prime": m_prime,
        "m_prime_borderline": [m for m in m_prime if borderline.get(m)],
        "primary": primary_metric_decision(m_prime, str(settings.get("primary", "judge_corr")),
                                           str(settings.get("fallback", "f1"))),
        "settings": {"B": B, "seed": seed, "ci_level": ci, "r_s_min": r_min, "alpha_min": alpha_min,
                     "h5_margin": float(h5.get("margin", 0.10)), "h5_ci_level": float(h5.get("ci_level", 0.90))},
    }
    return {"tables": dict(tables), "summary": summary}


# --- файлы --------------------------------------------------------------------------------------

def _cell(value: object) -> object:
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return "" if not math.isfinite(float(value)) else round(float(value), 6)   # таблицы округляют до 2–3 знаков
    return "" if value is None else value


def write_tables(tables: Mapping[str, Sequence[Mapping]], out_dir: Path) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for name, rows in sorted(tables.items()):
        fields: list[str] = []
        for row in rows:
            fields.extend(k for k in row if k not in fields)
        path = out_dir / f"validation_{name}.csv"
        with open(path, "w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=fields, lineterminator="\n")
            writer.writeheader()
            writer.writerows({k: _cell(row.get(k)) for k in fields} for row in rows)
        written.append(path)
    return written


def _json_safe(value: object) -> object:
    if isinstance(value, dict):
        return {k: _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, (float, np.floating)):
        return None if not math.isfinite(float(value)) else round(float(value), 6)
    if isinstance(value, np.integer):
        return int(value)
    return value


def sha256_of(path: Path) -> str | None:
    if not path.exists():
        return None
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default="code/configs/eval.yaml", help="пороги и состав M (eval.yaml)")
    parser.add_argument("--hv-config", default=HV_CONFIG, help="пути и параметры человеческой валидации")
    parser.add_argument("--out-dir", default=None, help="каталог таблиц (по умолчанию paths.tables_dir)")
    parser.add_argument("--waves", nargs="*", type=int, default=None, help="только эти волны G_h (например 1)")
    parser.add_argument("--B", type=int, default=None, help="число повторов бутстрепа (по умолчанию из конфигурации)")
    return parser


def _rel(path: Path) -> str:
    return str(path.relative_to(REPO_ROOT)) if path.is_relative_to(REPO_ROOT) else str(path)


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    eval_cfg = load_config(REPO_ROOT / args.config)
    cfg = load_config(REPO_ROOT / args.hv_config)
    paths = cfg["paths"]
    labels_cfg = cfg.get("labels") or SCORE
    if {k: float(v) for k, v in labels_cfg.items()} != SCORE:
        raise ValueError(f"шкала меток в конфигурации {labels_cfg} отличается от {SCORE}")
    public = REPO_ROOT / paths["public_dir"]
    ratings_path, auto_path = public / "ratings.csv", public / "auto_labels.csv"
    per_item_paths = [REPO_ROOT / p for p in paths.get("per_item") or []]
    judge_paths = [REPO_ROOT / p for p in paths.get("judge") or []]
    gh_path = REPO_ROOT / paths["gh"]
    if not ratings_path.exists():
        print(f"{_rel(ratings_path)}: нет оценок исполнителей (сначала python -m code.eval.human_validation import)")
        return 1
    missing = [p for p in per_item_paths + judge_paths if not p.exists()]
    if missing or not per_item_paths:
        print(f"нет файлов со значениями метрик: {[_rel(p) for p in missing] or 'paths.per_item пуст'}")
        return 1
    settings = dict(cfg.get("validation") or {})
    for key, eval_key in (("r_s_min", "r_s_min"), ("alpha_min", "krippendorff_alpha_min")):
        if key in settings and eval_key in eval_cfg and float(settings[key]) != float(eval_cfg[eval_key]):
            raise ValueError(f"порог {key} = {settings[key]} расходится с {eval_key} = {eval_cfg[eval_key]} "
                             "в eval.yaml")
        settings.setdefault(key, eval_cfg.get(eval_key, 0.5 if key == "r_s_min" else 0.67))
    settings.setdefault("seed", eval_cfg.get("seed", SEED))
    if args.B is not None:
        settings["B"] = args.B
    systems = list(cfg.get("systems") or []) + list((cfg.get("fallback_systems") or {}).values())
    golden_path = REPO_ROOT / paths["golden_set"] if paths.get("golden_set") else None
    answer_types = ({r["id"]: (r.get("answer") or {}).get("type") for r in read_jsonl(golden_path)}
                    if golden_path is not None and golden_path.exists() else {})
    gh_rows = [{**r, "answer_type": r.get("answer_type") or answer_types.get(r.get("id"))}
               for r in (read_jsonl(gh_path) if gh_path.exists() else [])]
    pairs = build_pairs(read_csv(ratings_path), read_csv(auto_path) if auto_path.exists() else [],
                        [r for p in per_item_paths for r in read_csv(p)],
                        [r for p in judge_paths for r in read_jsonl(p)],
                        gh_rows, systems or None,
                        settings.get("candidates"), settings.get("judges"), args.waves)
    metrics = eval_cfg.get("metrics") or []
    order = [m["id"] for m in metrics]
    direct = [m["id"] for m in metrics if not m.get("human_analog", True)]
    result = run_validation(pairs, settings, metrics_order=order, direct_include=direct)
    out_dir = REPO_ROOT / (args.out_dir or paths.get("tables_dir", "results/tables"))
    written = write_tables(result["tables"], out_dir)
    summary = {**result["summary"], "waves": args.waves or "all", "systems": cfg.get("systems"),
               "inputs": {_rel(p): sha256_of(p) for p in [ratings_path, auto_path, gh_path, *per_item_paths,
                                                          *judge_paths, REPO_ROOT / args.config,
                                                          REPO_ROOT / args.hv_config,
                                                          *([golden_path] if answer_types else [])]}}
    summary_path = out_dir / "validation_summary.json"
    summary_path.write_text(json.dumps(_json_safe(summary), ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    for path in [*written, summary_path]:
        print(f"  {_rel(path)}")
    s = result["summary"]
    print(f"пар: всего {s['n']['pairs_all']}, вызовов судьи {s['n']['pairs_called']}, вопросов {s['n']['questions']}, "
          f"исполнителей {s['n']['raters']}; alpha_h: {s['alpha_h']}")
    for m, h in s["h4"].items():
        verdict = "выполняется" if h["holds"] else "не выполняется"
        print(f"H4 [{m}]: r_S все = {h['r_s_all']:.3f}, вызовы = {h['r_s_called']:.3f} → {verdict}")
    h5 = ", ".join(f"{k} — {'да' if v['holds'] else 'нет'}" for k, v in s["h5"].items())
    print(f"H5: {h5}; M' = {s['m_prime']}; первичная: {s['primary']}")
    if "pairs_names" in s["n"]:
        print(f"имена и названия (описательно): пар {s['n']['pairs_names']}, вопросов {s['n']['questions_names']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
