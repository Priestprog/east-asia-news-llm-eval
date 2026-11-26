r"""Агрегация, композит и статистика парных сравнений.

Для $f \in \mathcal{H}_{\mathrm{eval}}$, $m_k \in M'$:
$\bar m_k(f) = \frac{1}{|I_k(f)|} \sum_{i \in I_k(f)} m_k(f(q_i); G_i)$, $I_k(f) = \{i : m_k \ne \mathrm{NA}\}$;
композит $Q(f) = \sum_{m_k \in M'_Q} w_k \bar m_k(f)$, $w_k \ge 0$, $\sum_k w_k = 1$ (по умолчанию равные).
В полном прогоне $M'_Q = \{m_{\mathrm{prim}}, 1 - \mathrm{FAR}, \mathrm{CR}_{\mathrm{id}}\}$ на $G^+$ и $\mathrm{AR}$
на $G^{\bot}$, $w_k = 1/4$; $m_{\mathrm{prim}}$ — первичная метрика ($m_J^{\mathrm{corr}}$ или F1, ADR-034).
Поточечное разложение: $Q(f) = \sum_i c_i(f)$, $c_i(f) = \sum_{k:\, i \in C_k} w_k\, m_k(f(q_i)) / |C_k|$, где
$C_k$ — вопросы, на которых $m_k \ne \mathrm{NA}$ (для пары систем — у обеих); тогда
$Q(f) - Q(f') = \sum_i \delta_i$, $\delta_i = c_i(f) - c_i(f')$.
$f^\star = \arg\max_{f} Q(f) = \arg\min_{f} \sum_{m_k \in M'_Q} w_k (1 - \bar m_k(f))$ с проверкой значимости
парных различий.

Для пары $(f, f')$ по метрике $m_k$: $\delta_i = m_k(f(q_i)) - m_k(f'(q_i))$ на общих $i$ (оба значения не NA).

* Интервал — перцентильный 95%-й парный бутстреп по вопросам ($B = 10^4$) по одной матрице индексов,
  стратифицированной по $G^+$ / $G^{\bot}$ и общей для всех систем (``stratified_bootstrap_indices``).
* $p$ — двусторонний рандомизационный критерий со сменой знаков для $\bar\delta$ (``signflip_test``,
  $B = 10^5$): при нулевой гипотезе системы взаимозаменяемы на каждом вопросе и знаки $\delta_i$ равновероятны;
  при не более 16 ненулевых $\delta_i$ — точный перебор $2^n$ знаков, иначе
  $p = (1 + \#\{b : |T^{(b)}| \ge |T|\}) / (B + 1)$, $T = \sum_i \delta_i$. Критерий проверяет ту же величину,
  что и бутстреп-интервал, и применим к $Q(f)$, у которого нет поточечного значения для рангов.
* Устойчивость: двусторонний критерий Уилкоксона знаковых рангов (``zero_method='zsplit'``), для бинарных
  метрик — точный критерий Мак-Немара (ADR-018); расхождение решений помечается «неустойчиво».
* Поправка Холма на уровне ``significance_level`` = 0.05 в четырёх семьях: {первичная метрика, $Q(f)$} ×
  {C1: $f_{\mathrm{prod}}$ против каждой из $2|\mathcal{L}|$ открытых систем ($H_1$, $H_2$);
  C2: пары $(f_\rho^{(\ell)}, f_0^{(\ell)})$, $\ell \in \mathcal{L}$ ($H_3$)} (ADR-018, размеры семей — ADR-033b).
  Сравнение установлено, если по первичной метрике и по $Q(f)$ одновременно $p_{\mathrm{Holm}} < 0.05$, интервал
  не содержит 0 и знаки $\bar\delta$ совпадают (правило пересечения–объединения, без дополнительной поправки).
  Размеры семей задаёт список $\mathcal{L}$ (``systems.models``, правило членства ADR-033a): сравнение без данных
  остаётся в семье с $p = 1$. Отдельно, без поправки, — одно предзаявленное вторичное сравнение «Sumi с поиском»
  против «Sumi без поиска» (семья ``S``, ADR-033a, п. 2).
* Исследовательские величины без утверждений о значимости: одновременные интервалы рангов (max-$|T|$ бутстреп
  по всем попарным разностям, Mogstad et al., 2024), число $k$ отклонений Холма — нижняя граница числа систем
  с эффектом (Dror et al., 2017), минимальная обнаружимая разность, интервалы Уилсона для долей.

Размер эффекта — $\Delta_{\mathrm{C}}$ Клиффа. Буква $\alpha$ зарезервирована за коэффициентом
Криппендорфа (ADR-013).

Запуск ``python -m code.eval.stats`` (``make stats``) читает ``code/configs/stats.yaml`` и публичные поточечные
оценки ``results/tables/per_item_scores.csv`` (``code.eval.score_run --publish``) и пишет в ``results/tables/``:

* ``system_summary.csv`` — средние метрик и $Q(f)$ по системам с бутстреп-интервалами (общая матрица
  индексов), для бинарных долей — также интервалы Уилсона;
* ``rank_intervals.csv`` — одновременные 95%-е интервалы рангов, множество неразличимых лидеров;
* ``decomposition.csv`` — разложение по строкам DeepSeek: веб-поиск, конвейер промышленной системы,
  кэшированный поиск, генератор (описательно);
* ``q_weights.csv`` — чувствительность ранжирования по $Q$ к весам: без одной компоненты и веса Дирихле
  ($\tau$ Кендалла, доля выборок с прежним лидером; описательно);
* ``comparisons.csv``, ``decisions.csv``, ``families.csv``, ``sensitivity.csv``, ``mdd.csv`` — семьи C1, C2
  ($H_1$–$H_3$) и вторичное сравнение S; пишутся, только если в ``stats.yaml`` заданы ``primary_metric`` и
  ``adr034_sha`` (ADR-034),
  иначе — лишь с ``--provisional``, для обеих ветвей ($m_J^{\mathrm{corr}}$ и F1) и с суффиксом ``_provisional``;
* ``stats_manifest.json`` — входы, конфигурация, параметры и выходы с sha256.

Все случайные шаги засеяны, строки отсортированы, числа записываются с шестью значащими цифрами, поэтому
повторный запуск на тех же входах даёт побайтно те же файлы.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Mapping, Sequence

SEED = 20260917
"""Seed бутстрепа и рандомизационного критерия по умолчанию (``eval.yaml``)."""


@dataclass(frozen=True)
class BootstrapResult:
    mean_delta: float
    ci_low: float
    ci_high: float
    n: int
    B: int


@dataclass(frozen=True)
class WilcoxonResult:
    statistic: float
    p_value: float
    n: int            # число ненулевых разностей


@dataclass(frozen=True)
class MeanCI:
    mean: float | None
    ci_low: float | None
    ci_high: float | None
    n: int
    B: int


def aggregate_metric(values: Sequence[float | None]) -> tuple[float | None, int]:
    r"""$\bar m_k(f)$ и $|I_k(f)|$: среднее по значениям, не равным NA; ``(None, 0)`` при пустом $I_k(f)$."""
    kept = [float(v) for v in values if v is not None]
    if not kept:
        return None, 0
    return sum(kept) / len(kept), len(kept)


def bootstrap_mean_ci(
    values: Sequence[float | None], B: int = 10000, significance_level: float = 0.05, seed: int = 20260917
) -> MeanCI:
    r"""Среднее по значениям, не равным NA, и перцентильный бутстреп-интервал уровня $1 - $ ``significance_level``.

    Используется ``scipy.stats.bootstrap`` (``method='percentile'``, ресэмплинг по объектам с
    возвращением, $B$ повторов, фиксированный ``seed``). Если все значения совпадают, интервал
    вырождается в точку $[\bar m, \bar m]$. Ресэмплинг независим для каждой системы; для согласованных
    интервалов разностей и рангов используется общая матрица индексов (``stratified_bootstrap_indices``).
    """
    import numpy as np
    from scipy import stats as sps

    mean, n = aggregate_metric(values)
    if n == 0:
        return MeanCI(None, None, None, 0, B)
    data = np.asarray([v for v in values if v is not None], dtype=float)
    if np.all(data == data[0]):
        return MeanCI(mean, mean, mean, n, B)
    res = sps.bootstrap(
        (data,),
        np.mean,
        n_resamples=B,
        confidence_level=1 - significance_level,
        method="percentile",
        vectorized=True,
        random_state=np.random.default_rng(seed),
    )
    return MeanCI(mean, float(res.confidence_interval.low), float(res.confidence_interval.high), n, B)


def composite_score(means: Mapping[str, float | None], weights: Mapping[str, float] | None = None) -> float:
    r"""$Q(f) = \sum_k w_k \bar m_k(f)$; ``weights=None`` — равные веса по метрикам с известным $\bar m_k$.

    Веса перенормируются на множество метрик, для которых $\bar m_k(f) \ne \mathrm{NA}$
    (например, retrieval-метрики у $f_0^{(\ell)}$), и факт перенормировки отмечается в таблице.
    """
    known = {k: v for k, v in means.items() if v is not None}
    if not known:
        raise ValueError("нет ни одной метрики с известным средним")
    w = {k: (1.0 if weights is None else float(weights.get(k, 0.0))) for k in known}
    total = sum(w.values())
    if total <= 0:
        raise ValueError("сумма весов по известным метрикам равна нулю")
    return sum(w[k] * known[k] for k in known) / total


def paired_bootstrap_ci(
    x: Sequence[float], y: Sequence[float], B: int = 10000, significance_level: float = 0.05, seed: int = 20260917
) -> BootstrapResult:
    r"""Парный бутстреп по вопросам для $\bar\delta$, $\delta_i = x_i - y_i$.

    $B$ раз выбираются индексы $i$ с возвращением, считается $\bar\delta^{(b)}$;
    интервал — перцентили ``significance_level / 2`` и ``1 - significance_level / 2``. ``x`` и ``y`` уже выровнены по общим $i$.
    """
    if len(x) != len(y):
        raise ValueError("x и y должны быть выровнены по общим вопросам")
    res = bootstrap_mean_ci([a - b for a, b in zip(x, y)], B=B, significance_level=significance_level, seed=seed)
    if res.mean is None:
        raise ValueError("нет общих вопросов для сравнения")
    return BootstrapResult(res.mean, res.ci_low, res.ci_high, res.n, B)


def wilcoxon_signed_rank(x: Sequence[float], y: Sequence[float], alternative: str = "two-sided") -> WilcoxonResult:
    r"""Двусторонний критерий Уилкоксона знаковых рангов для $\delta_i = x_i - y_i$ (``scipy.stats.wilcoxon``,
    нулевые разности делятся между знаками — ``zero_method='zsplit'``). Направление эффекта для $H_1$–$H_3$
    проверяется знаком $\bar\delta$, а не односторонней альтернативой (ADR-018)."""
    import numpy as np
    from scipy import stats as sps

    if len(x) != len(y):
        raise ValueError("x и y должны быть выровнены по общим вопросам")
    d = np.asarray(x, dtype=float) - np.asarray(y, dtype=float)
    n_nonzero = int(np.count_nonzero(d))
    if n_nonzero == 0:
        return WilcoxonResult(statistic=0.0, p_value=1.0, n=0)
    res = sps.wilcoxon(d, zero_method="zsplit", alternative=alternative)
    return WilcoxonResult(statistic=float(res.statistic), p_value=float(res.pvalue), n=n_nonzero)


def holm_correction(p_values: Sequence[float], significance_level: float = 0.05) -> list[float]:
    r"""Поправка Холма (step-down): для упорядоченных $p_{(1)} \le \dots \le p_{(m)}$
    $\tilde p_{(j)} = \max_{l \le j} \min\{1, (m - l + 1)\, p_{(l)}\}$; возвращает скорректированные
    $p$ в исходном порядке. Отклонение при $\tilde p \le$ ``significance_level``. Семьи поправки — четыре
    (см. докстринг модуля); функция применяется к каждой семье отдельно."""
    idx = [i for i, p in enumerate(p_values) if p is not None]
    adjusted: list[float] = [None] * len(p_values)  # type: ignore[list-item]
    order = sorted(idx, key=lambda i: p_values[i])
    m = len(order)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * float(p_values[i])))
        adjusted[i] = running
    return adjusted


def cliffs_delta(x: Sequence[float], y: Sequence[float]) -> float:
    r"""$\Delta_{\mathrm{C}} = \frac{\#\{(i, j): x_i > y_j\} - \#\{(i, j): x_i < y_j\}}{|x| \cdot |y|} \in [-1, 1]$ — размер эффекта Клиффа;
    интерпретация $|\Delta_{\mathrm{C}}|$: $< 0.147$ пренебрежимый, $< 0.33$ малый, $< 0.474$ средний, иначе большой
    (Romano et al., 2006)."""
    import numpy as np

    a = np.asarray(x, dtype=float)
    b = np.asarray(y, dtype=float)
    if a.size == 0 or b.size == 0:
        raise ValueError("пустая выборка")
    diff = a[:, None] - b[None, :]
    return float((np.sum(diff > 0) - np.sum(diff < 0)) / (a.size * b.size))


def compare_to_prod(
    per_question: Mapping[str, Mapping[str, float | None]],
    metric: str,
    prod_id: str = "sumi__corpus",
    B: int = 10000,
    significance_level: float = 0.05,
    holm: bool = True,
    seed: int = 20260917,
) -> list[dict]:
    r"""Семья $H_1$, $H_2$ по ADR-018: для каждой $f' \ne f_{\mathrm{prod}}$ — $\bar\delta$ с интервалом, $p$ Уилкоксона
    (или Мак-Немара для бинарной метрики), $\tilde p$ Холма по всем сравнениям семьи, $\Delta_{\mathrm{C}}$ Клиффа,
    число общих вопросов. $f_{\mathrm{prod}}$ — «Sumi без поиска» (``sumi__corpus``).

    ``per_question[system_id][question_id]`` — значение метрики (``None`` = NA).
    """
    pairs = [(sid, prod_id) for sid in sorted(per_question) if sid != prod_id]
    return _family(per_question, metric, pairs, B, significance_level, holm, seed)


def mcnemar_exact(x: Sequence[float], y: Sequence[float]) -> float:
    r"""Точный критерий Мак-Немара для бинарных метрик ($\mathrm{EM}$, $\mathrm{AR}$, $1 - \mathrm{FAR}$):
    $p$-значение по биномиальному распределению числа дискордантных пар $(1, 0)$ и $(0, 1)$;
    заменяет критерий Уилкоксона, который на разностях из $\{-1, 0, 1\}$ вырождается (ADR-018)."""
    from scipy import stats as sps

    if len(x) != len(y):
        raise ValueError("x и y должны быть выровнены по общим вопросам")
    b = sum(1 for a, c in zip(x, y) if a == 1 and c == 0)
    c = sum(1 for a, c_ in zip(x, y) if a == 0 and c_ == 1)
    if b + c == 0:
        return 1.0
    return float(sps.binomtest(b, b + c, 0.5, alternative="two-sided").pvalue)


BINARY_METRICS = frozenset({"em", "ar", "one_minus_far", "abstained", "failed", "refusal_strict", "refusal_soft",
                            "ar_strict", "one_minus_far_strict"})
"""Метрики с поточечными значениями из $\\{0, 1\\}$: для них критерий устойчивости — Мак-Немар, интервал — также Уилсона.
Доли по меткам жюри ``ar_jury`` и ``one_minus_far_jury`` сюда не входят: при расхождении судей они равны 0.5."""


def paired_comparison(
    x_values: Mapping[str, float | None],
    y_values: Mapping[str, float | None],
    metric: str,
    B: int = 10000,
    significance_level: float = 0.05,
    seed: int = 20260917,
) -> dict:
    r"""Одно парное сравнение $(f, f')$ на общих вопросах (оба значения не NA): $\bar\delta$, бутстреп-интервал,
    $p$ (Мак-Немар для бинарной метрики, иначе Уилкоксон), $\Delta_{\mathrm{C}}$ Клиффа, $n$."""
    common = sorted(q for q in x_values if q in y_values and x_values[q] is not None and y_values[q] is not None)
    row: dict = {"metric": metric, "n": len(common)}
    if not common:
        return row | {"mean_x": None, "mean_y": None, "delta": None, "ci_low": None, "ci_high": None,
                      "test": None, "p_value": None, "cliffs_delta": None}
    x = [float(x_values[q]) for q in common]
    y = [float(y_values[q]) for q in common]
    boot = paired_bootstrap_ci(x, y, B=B, significance_level=significance_level, seed=seed)
    if metric in BINARY_METRICS:
        test, p = "mcnemar_exact", mcnemar_exact(x, y)
    else:
        test, p = "wilcoxon_zsplit", wilcoxon_signed_rank(x, y).p_value
    return row | {
        "mean_x": sum(x) / len(x), "mean_y": sum(y) / len(y), "delta": boot.mean_delta,
        "ci_low": boot.ci_low, "ci_high": boot.ci_high, "test": test, "p_value": p,
        "cliffs_delta": cliffs_delta(x, y),
    }


def _family(
    per_question: Mapping[str, Mapping[str, float | None]],
    metric: str,
    pairs: Sequence[tuple[str, str]],
    B: int,
    significance_level: float,
    holm: bool,
    seed: int,
) -> list[dict]:
    rows = []
    for sys_x, sys_y in pairs:
        if sys_x not in per_question or sys_y not in per_question:
            continue
        rows.append({"system": sys_x, "baseline": sys_y} | paired_comparison(
            per_question[sys_x], per_question[sys_y], metric, B=B, significance_level=significance_level, seed=seed))
    adjusted = holm_correction([r["p_value"] for r in rows], significance_level) if holm else [r["p_value"] for r in rows]
    for row, p_adj in zip(rows, adjusted):
        row["p_holm"] = p_adj
        row["significant"] = bool(p_adj is not None and p_adj < significance_level)
    return rows


def compare_retrieval_gain(
    per_question: Mapping[str, Mapping[str, float | None]],
    metric: str,
    pairs: Sequence[tuple[str, str]],
    B: int = 10000,
    significance_level: float = 0.05,
    holm: bool = True,
    seed: int = 20260917,
) -> list[dict]:
    r"""Семья $H_3$: для каждой пары $(f_\rho^{(\ell)}, f_0^{(\ell)})$, $\ell \in \mathcal{L}$, —
    те же величины, что в ``compare_to_prod``; поправка Холма применяется внутри этой семьи отдельно."""
    return _family(per_question, metric, pairs, B, significance_level, holm, seed)


# --- Рандомизационный критерий со сменой знаков ------------------------------------------------------


@dataclass(frozen=True)
class SignFlipResult:
    r"""Итог критерия со сменой знаков: ``p_value``; ``mean_delta`` — среднее всего вектора разностей
    (вместе с нулями); ``n`` — его длина, ``n_nonzero`` — число ненулевых разностей; ``method`` — ``exact``
    (перебор $2^n$ наборов знаков), ``monte_carlo`` ($B$ случайных наборов) или ``degenerate`` (все разности
    нулевые, $p = 1$); ``B`` — число просмотренных наборов знаков."""

    p_value: float
    mean_delta: float
    n: int
    n_nonzero: int
    method: str
    B: int


EXACT_MAX_N = 16
"""Наибольшее число ненулевых разностей, при котором распределение статистики перебирается точно ($2^{16}$ наборов)."""

_SIGN_CHUNK = 10000


def _tie_tolerance(d) -> float:
    r"""Допуск сравнения $|T^{(b)}| \ge |T|$: суммы одних и тех же чисел в разном порядке отличаются на ошибку
    округления, поэтому равные по смыслу значения статистики не должны считаться меньшими."""
    import numpy as np

    return 1e-9 * float(np.abs(d).sum()) + 1e-15


def _signflip_exact(nonzero) -> float:
    import numpy as np

    n = nonzero.size
    codes = np.arange(2 ** n, dtype=np.int64)
    bits = (codes[:, None] >> np.arange(n, dtype=np.int64)) & 1
    stats_ = (1 - 2 * bits) @ nonzero
    observed = abs(float(nonzero.sum()))
    return float(np.mean(np.abs(stats_) >= observed - _tie_tolerance(nonzero)))


def signflip_test_many(
    deltas_list: Sequence[Sequence[float]], B: int = 100000, seed: int = SEED, exact_max_n: int = EXACT_MAX_N
) -> list[SignFlipResult]:
    r"""Двусторонний рандомизационный критерий со сменой знаков для нескольких векторов разностей одной длины.

    Статистика $T = \sum_i \delta_i$ (эквивалентно $\bar\delta$ при фиксированном $n$), нулевое распределение —
    $T^{(s)} = \sum_i s_i \delta_i$, $s_i \in \{-1, +1\}$ равновероятно. Нулевые $\delta_i$ на $T^{(s)}$ не влияют,
    поэтому вопросы вне общих для пары передаются нулями, а точный перебор выполняется по ненулевым
    разностям при их числе не более ``exact_max_n``; иначе $p = (1 + \#\{b : |T^{(b)}| \ge |T|\}) / (B + 1)$
    по $B$ наборам знаков. Наборы знаков — одна матрица $B \times n$ из ``numpy.random.default_rng(seed)``,
    общая для всех векторов (общие случайные числа; каждый критерий по отдельности точен по уровню).
    """
    import numpy as np

    vectors = [np.asarray(d, dtype=float) for d in deltas_list]
    if not vectors:
        return []
    n = vectors[0].size
    if any(v.ndim != 1 or v.size != n for v in vectors):
        raise ValueError("векторы разностей должны иметь одну длину")
    if any(np.isnan(v).any() for v in vectors):
        raise ValueError("NA в разностях: вопросы вне общих для пары передаются нулями")
    if B < 1:
        raise ValueError("B должно быть положительным")
    results: list[SignFlipResult | None] = [None] * len(vectors)
    monte_carlo: list[int] = []
    for j, v in enumerate(vectors):
        nonzero = v[v != 0]
        mean = float(v.mean()) if n else 0.0
        if nonzero.size == 0:
            results[j] = SignFlipResult(1.0, mean, n, 0, "degenerate", 0)
        elif nonzero.size <= exact_max_n:
            results[j] = SignFlipResult(_signflip_exact(nonzero), mean, n, int(nonzero.size), "exact",
                                        2 ** int(nonzero.size))
        else:
            monte_carlo.append(j)
    if monte_carlo:
        D = np.stack([vectors[j] for j in monte_carlo], axis=1)
        observed = np.abs(D.sum(axis=0))
        tol = np.array([_tie_tolerance(D[:, c]) for c in range(D.shape[1])])
        counts = np.zeros(D.shape[1], dtype=np.int64)
        rng = np.random.default_rng(seed)
        done = 0
        while done < B:
            m = min(_SIGN_CHUNK, B - done)
            signs = 1.0 - 2.0 * rng.integers(0, 2, size=(m, n), dtype=np.int8)
            counts += (np.abs(signs @ D) >= observed - tol).sum(axis=0)
            done += m
        for c, j in enumerate(monte_carlo):
            v = vectors[j]
            results[j] = SignFlipResult(float((1 + counts[c]) / (B + 1)), float(v.mean()), n,
                                        int(np.count_nonzero(v)), "monte_carlo", B)
    return [r for r in results if r is not None]


def signflip_test(
    deltas: Sequence[float], B: int = 100000, seed: int = SEED, exact_max_n: int = EXACT_MAX_N
) -> SignFlipResult:
    r"""Двусторонний парный рандомизационный критерий со сменой знаков для $\bar\delta$ (см. ``signflip_test_many``):
    точный перебор при не более 16 ненулевых разностях, иначе $B$ случайных наборов знаков с поправкой
    «плюс один» $p = (1 + \#\{b : |T^{(b)}| \ge |T|\}) / (B + 1)$."""
    return signflip_test_many([deltas], B=B, seed=seed, exact_max_n=exact_max_n)[0]


# --- Общий стратифицированный бутстреп ---------------------------------------------------------------


def stratified_bootstrap_indices(n_pos: int, n_neg: int, B: int = 10000, seed: int = SEED):
    r"""Матрица индексов $B \times (n_+ + n_\bot)$, общая для всех систем: вопросы упорядочены как
    $G^+$ (индексы $0, \dots, n_+ - 1$), затем $G^{\bot}$ ($n_+, \dots, n_+ + n_\bot - 1$); в каждом повторе
    первые $n_+$ столбцов — выборка с возвращением из $G^+$, остальные — из $G^{\bot}$, поэтому численности
    страт в повторе постоянны. Генератор — ``numpy.random.default_rng(seed)``: сначала $G^+$, затем $G^{\bot}$."""
    import numpy as np

    if n_pos < 0 or n_neg < 0 or B < 1:
        raise ValueError("нужны n_pos ≥ 0, n_neg ≥ 0 и B ≥ 1")
    rng = np.random.default_rng(seed)
    pos = rng.integers(0, n_pos, size=(B, n_pos)) if n_pos else np.empty((B, 0), dtype=np.int64)
    neg = n_pos + rng.integers(0, n_neg, size=(B, n_neg)) if n_neg else np.empty((B, 0), dtype=np.int64)
    return np.hstack([pos, neg]).astype(np.int64)


def bootstrap_weights(indices, n_items: int):
    r"""Кратности $w_{bj}$ — сколько раз вопрос $j$ попал в повтор $b$ (матрица $B \times n$)."""
    import numpy as np

    indices = np.asarray(indices, dtype=np.int64)
    B = indices.shape[0]
    flat = (indices + np.arange(B, dtype=np.int64)[:, None] * n_items).ravel()
    return np.bincount(flat, minlength=B * n_items).reshape(B, n_items).astype(float)


def resampled_means(values, weights):
    r"""Средние по повторам: $\bar v^{(b)} = \sum_j w_{bj} v_j / \sum_j w_{bj}$ по вопросам с $v_j \ne \mathrm{NA}$;
    ``NaN``, если в повтор не попал ни один такой вопрос."""
    import numpy as np

    v = np.asarray(values, dtype=float)
    known = ~np.isnan(v)
    num = weights @ np.where(known, v, 0.0)
    den = weights @ known.astype(float)
    safe = np.where(den > 0, den, 1.0)
    return np.where(den > 0, num / safe, np.nan)


def percentile_ci(replicates, significance_level: float = 0.05) -> tuple[float | None, float | None]:
    """Перцентильный интервал по повторам без ``NaN``; ``(None, None)``, если повторов нет."""
    import numpy as np

    r = np.asarray(replicates, dtype=float)
    r = r[~np.isnan(r)]
    if r.size == 0:
        return None, None
    lo, hi = np.quantile(r, [significance_level / 2, 1 - significance_level / 2])
    return float(lo), float(hi)


def paired_bootstrap_ci_shared(x: Sequence[float | None], y: Sequence[float | None], indices,
                               significance_level: float = 0.05) -> BootstrapResult:
    r"""Парный бутстреп-интервал для $\bar\delta$ по общей матрице индексов (``stratified_bootstrap_indices``).

    ``x``, ``y`` — значения метрики двух систем во всех вопросах матрицы (``None``/``NaN`` = NA); $\delta_i$
    берутся на общих вопросах, в повторе $b$ — среднее $\delta_i$ по попавшим в него общим вопросам с учётом
    кратности. Так все пары и системы используют одни и те же повторы.
    """
    import numpy as np

    xa = _as_float_array(x)
    ya = _as_float_array(y)
    indices = np.asarray(indices)
    if xa.shape != ya.shape or indices.ndim != 2 or indices.shape[1] != xa.size:
        raise ValueError("x, y и матрица индексов должны относиться к одним и тем же вопросам")
    d = xa - ya
    common = ~np.isnan(d)
    if not common.any():
        raise ValueError("нет общих вопросов для сравнения")
    reps = resampled_means(d, bootstrap_weights(indices, d.size))
    lo, hi = percentile_ci(reps, significance_level)
    return BootstrapResult(float(d[common].mean()), lo, hi, int(common.sum()), int(indices.shape[0]))


def _as_float_array(values):
    import numpy as np

    return np.asarray([np.nan if v is None else float(v) for v in values], dtype=float)


# --- Поточечное разложение композита ------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class QDecomposition:
    r"""Разложение $Q(f) = \sum_i c_i(f)$ (и $Q(f')$ для пары) на общих вопросах.

    ``c_x``, ``c_y`` — вклады $c_i$ по всем вопросам входа (0 вне $\bigcup_k C_k$); ``by_component_x`` —
    $w_k \bar m_k(f)$ по $C_k$; ``n_common`` — $|C_k|$; ``q_x``, ``q_y`` — ``None``, если какая-то $C_k$ пуста.
    """

    components: tuple[str, ...]
    weights: dict
    n_common: dict
    c_x: object
    c_y: object
    q_x: float | None
    q_y: float | None
    by_component_x: dict
    by_component_y: dict | None

    @property
    def delta(self) -> float | None:
        """$Q(f) - Q(f')$ на общих вопросах."""
        if self.q_x is None or self.q_y is None:
            return None
        return self.q_x - self.q_y


def q_contributions(
    x: Mapping[str, Sequence[float | None]],
    y: Mapping[str, Sequence[float | None]] | None = None,
    weights: Mapping[str, float] | None = None,
) -> QDecomposition:
    r"""Точное поточечное разложение композита: $Q(f) = \sum_k w_k \bar m_k(f) = \sum_i c_i(f)$,
    $c_i(f) = \sum_{k:\, i \in C_k} w_k\, m_k(f(q_i)) / |C_k|$.

    ``x`` — компоненты $Q$ системы $f$: ``{метрика: значения по вопросам}`` в одном порядке вопросов
    (``None``/``NaN`` = NA; например, первичная метрика, ``one_minus_far``, ``cr_id`` с NA на $G^{\bot}$ и ``ar``
    с NA на $G^+$). ``y`` — те же компоненты $f'$: тогда $C_k$ — вопросы, где $m_k$ известна у обеих систем,
    и $\sum_i (c_i(f) - c_i(f')) = Q(f) - Q(f')$ на общих вопросах пары; иначе $C_k = I_k(f)$.
    ``weights`` — $w_k$ (нормируются на сумму), по умолчанию равные.
    """
    import numpy as np

    comps = tuple(x)
    if not comps:
        raise ValueError("нет компонент композита")
    if y is not None and set(y) != set(comps):
        raise ValueError("у систем пары разные компоненты композита")
    raw_w = {k: (1.0 if weights is None else float(weights[k])) for k in comps}
    total = sum(raw_w.values())
    if total <= 0 or any(v < 0 for v in raw_w.values()):
        raise ValueError("веса должны быть неотрицательны и не все нулевые")
    w = {k: v / total for k, v in raw_w.items()}
    xs = {k: _as_float_array(x[k]) for k in comps}
    ys = {k: _as_float_array(y[k]) for k in comps} if y is not None else None
    n_items = xs[comps[0]].size
    if any(a.size != n_items for a in xs.values()) or (ys and any(a.size != n_items for a in ys.values())):
        raise ValueError("компоненты должны быть заданы на одних и тех же вопросах")
    c_x = np.zeros(n_items)
    c_y = np.zeros(n_items) if ys is not None else None
    by_x: dict[str, float] = {}
    by_y: dict[str, float] | None = {} if ys is not None else None
    n_common: dict[str, int] = {}
    empty = False
    for k in comps:
        known = ~np.isnan(xs[k])
        if ys is not None:
            known &= ~np.isnan(ys[k])
        n_k = int(known.sum())
        n_common[k] = n_k
        if n_k == 0:
            empty = True
            continue
        c_x[known] += w[k] * xs[k][known] / n_k
        by_x[k] = w[k] * float(xs[k][known].mean())
        if ys is not None:
            c_y[known] += w[k] * ys[k][known] / n_k
            by_y[k] = w[k] * float(ys[k][known].mean())
    q_x = None if empty else float(sum(by_x.values()))
    q_y = None if (empty or ys is None) else float(sum(by_y.values()))
    return QDecomposition(comps, w, n_common, c_x, c_y, q_x, q_y, by_x, by_y)


# --- Доли, ранги, множественность, мощность ----------------------------------------------------------


def wilson_ci(k: int, n: int, significance_level: float = 0.05) -> tuple[float | None, float | None]:
    r"""Интервал Уилсона для доли $k / n$ уровня $1 - $ ``significance_level``
    (``scipy.stats.binomtest(k, n).proportion_ci(method='wilson')``); ``(None, None)`` при $n = 0$."""
    from scipy.stats import binomtest

    if n <= 0:
        return None, None
    if not 0 <= k <= n:
        raise ValueError("нужно 0 ≤ k ≤ n")
    ci = binomtest(int(k), int(n)).proportion_ci(confidence_level=1 - significance_level, method="wilson")
    return float(ci.low), float(ci.high)


@dataclass(frozen=True)
class RankInterval:
    r"""Ранг системы (1 — лучшая) и одновременный интервал рангов $[r^-, r^+]$."""

    label: str
    estimate: float
    rank: int
    rank_lower: int
    rank_upper: int


def rank_intervals_simultaneous(
    estimates: Sequence[float],
    replicates,
    labels: Sequence[str] | None = None,
    significance_level: float = 0.05,
) -> tuple[list[RankInterval], float]:
    r"""Одновременные интервалы рангов по образцу Mogstad et al. (2024).

    ``estimates`` — $\hat\theta_j$ систем $j = 1, \dots, p$; ``replicates`` — бутстреп-повторы
    $\hat\theta^{(b)}_j$ (матрица $B \times p$ из общей матрицы индексов). Для всех пар $j < k$:
    $\hat\Delta_{jk} = \hat\theta_j - \hat\theta_k$, $s_{jk}$ — стандартное отклонение $\Delta^{(b)}_{jk}$;
    критическое значение $c$ — квантиль
    $1 - $ ``significance_level`` статистики $\max_{j<k} |\Delta^{(b)}_{jk} - \hat\Delta_{jk}| / s_{jk}$; одновременные
    интервалы $\hat\Delta_{jk} \pm c\, s_{jk}$. Ранг $j$ (1 — наибольшее $\theta$) лежит в
    $[1 + \#\{k : \theta_k > \theta_j \text{ значимо}\},\ p - \#\{k : \theta_j > \theta_k \text{ значимо}\}]$
    одновременно для всех $j$ с вероятностью не ниже $1 - $ ``significance_level``. Системы с $r^- = 1$ образуют
    множество статистически неразличимых лидеров. Возвращает интервалы и $c$.
    """
    import numpy as np

    theta = np.asarray(estimates, dtype=float)
    reps = np.asarray(replicates, dtype=float)
    p = theta.size
    if reps.ndim != 2 or reps.shape[1] != p:
        raise ValueError("повторы должны быть матрицей B × p")
    if np.isnan(theta).any():
        raise ValueError("оценки систем не должны содержать NA")
    reps = reps[~np.isnan(reps).any(axis=1)]
    names = list(labels) if labels is not None else [str(j) for j in range(p)]
    point = [1 + int(np.sum(theta > theta[j])) for j in range(p)]
    if p <= 1 or reps.shape[0] < 2:
        # одна система или нет повторов для оценки разброса: интервал рангов не сужается
        return [RankInterval(names[j], float(theta[j]), point[j], 1, p) for j in range(p)], 0.0
    pairs = [(j, k) for j in range(p) for k in range(j + 1, p)]
    se: dict[tuple[int, int], float] = {}
    t_max = np.zeros(reps.shape[0])
    for j, k in pairs:
        d = reps[:, j] - reps[:, k]
        s = float(d.std(ddof=1))
        se[(j, k)] = s
        if s > 0:
            t_max = np.maximum(t_max, np.abs(d - (theta[j] - theta[k])) / s)
    crit = float(np.quantile(t_max, 1 - significance_level))
    above = np.zeros(p, dtype=int)   # число систем, значимо лучших j
    below = np.zeros(p, dtype=int)   # число систем, значимо худших j
    for j, k in pairs:
        diff = theta[j] - theta[k]
        lo, hi = diff - crit * se[(j, k)], diff + crit * se[(j, k)]
        if lo > 0:
            below[j] += 1
            above[k] += 1
        elif hi < 0:
            above[j] += 1
            below[k] += 1
    return [RankInterval(names[j], float(theta[j]), point[j], 1 + int(above[j]), p - int(below[j]))
            for j in range(p)], crit


def dror_k(p_values: Sequence[float | None], significance_level: float = 0.05,
           deltas: Sequence[float | None] | None = None) -> int:
    r"""Число гипотез семьи, отклонённых процедурой Холма, — нижняя граница числа систем, на которых эффект есть
    (с вероятностью не ниже $1 - $ ``significance_level``; Dror et al., 2017, «поиск помогает минимум $k$ моделям»).
    При заданных ``deltas`` считаются только отклонения с $\bar\delta > 0$."""
    adjusted = holm_correction(list(p_values), significance_level)
    k = 0
    for j, p in enumerate(adjusted):
        if p is None or p >= significance_level:
            continue
        if deltas is not None and not (deltas[j] is not None and deltas[j] > 0):
            continue
        k += 1
    return k


def minimum_detectable_difference(se: float, significance_level: float = 0.05, power: float = 0.8, m: int = 1) -> float:
    r"""Минимальная обнаружимая разность для двустороннего критерия в нормальном приближении:
    $\mathrm{MDD} = (z_{1 - s/(2m)} + z_{\pi})\, \mathrm{se}(\bar\delta)$, $s$ = ``significance_level``,
    $\pi$ = ``power``; $m > 1$ — уровень первого шага Холма в семье из $m$ сравнений (наихудший случай).
    Для парных разностей $\mathrm{se} = s_\delta / \sqrt{n}$; в отчёте используется бутстреп-оценка
    $\mathrm{se}$ по общей матрице индексов."""
    from scipy.stats import norm

    if se is None or m < 1:
        raise ValueError("нужны se и m ≥ 1")
    return float((norm.ppf(1 - significance_level / (2 * m)) + norm.ppf(power)) * se)


def rejects(p_holm: float | None, ci_low: float | None, ci_high: float | None,
            significance_level: float = 0.05) -> bool:
    r"""Отклонение одной гипотезы семьи: $p_{\mathrm{Holm}} <$ ``significance_level`` и интервал не содержит 0."""
    if p_holm is None or ci_low is None or ci_high is None:
        return False
    if any(isinstance(v, float) and math.isnan(v) for v in (p_holm, ci_low, ci_high)):
        return False
    return p_holm < significance_level and (ci_low > 0 or ci_high < 0)


def established(primary: Mapping, composite: Mapping, significance_level: float = 0.05) -> bool:
    r"""Правило пересечения–объединения (ADR-033b): сравнение установлено, только если гипотеза отклонена и по
    первичной метрике, и по $Q(f)$ (``rejects`` по ``p_holm``, ``ci_low``, ``ci_high``) и знаки ``delta`` совпадают.
    Защищает от встроенного преимущества систем с поиском в $\mathrm{CR}_{\mathrm{id}}$ внутри $Q$."""
    if not (rejects(primary.get("p_holm"), primary.get("ci_low"), primary.get("ci_high"), significance_level)
            and rejects(composite.get("p_holm"), composite.get("ci_low"), composite.get("ci_high"),
                        significance_level)):
        return False
    return (primary["delta"] > 0) == (composite["delta"] > 0)


# --- Командная строка: stats.yaml → results/tables/*.csv ---------------------------------------------

DEFAULT_CONFIG = "code/configs/stats.yaml"
ITEM_METRICS = ("m_corr", "m_corr_j1", "m_corr_j2", "em", "f1", "cp_id", "cr_id", "cr_id_source",
                "one_minus_far", "ar", "failed", "abstained", "refusal_strict", "refusal_soft")
"""Числовые столбцы ``per_item_scores.csv``, которые читает ``make stats``."""
JUDGE_LABEL_COLUMNS = ("judge_label_j1", "judge_label_j2")
"""Метки судей J1 и J2 в ``per_item_scores.csv`` (строки; пусто — у судьи нет метки)."""
JURY_REFUSAL_LABEL = {1: "not_attempted", 0: "abstained"}
r"""Метка отказа судьи по ``answerable``: ``not_attempted`` в задаче ``correctness`` ($G^+$), ``abstained`` в задаче
``abstention`` ($G^{\bot}$; ``code.eval.judge``)."""
INFO_COLUMNS = ("display", "family", "kind", "mode", "model_id")
NEG_METRICS = frozenset({"ar", "ar_strict", "ar_jury"})
ALL_METRICS = frozenset({"failed", "abstained", "refusal_strict", "refusal_soft"})
SUMMARY_METRICS = ("m_corr", "m_corr_j1", "m_corr_j2", "em", "f1", "cp_id", "cr_id", "cr_id_source",
                   "one_minus_far", "ar", "one_minus_far_jury", "ar_jury", "failed", "abstained", "refusal_strict",
                   "refusal_soft")
COMPONENT_COLUMNS = ("primary", "one_minus_far", "cr_id", "ar")
BRANCHES = ("m_corr", "f1")
VARIANTS = ("without_pilot", "without_agentworld", "jury_J1", "jury_J2", "q_without_cr_id", "q_without_ar",
            "refusal_strict")
_SHA_RE = re.compile(r"[0-9a-f]{7,40}")


@dataclass(eq=False)
class ItemTable:
    r"""Поточечные значения по системам на общем упорядоченном множестве вопросов split'а:
    сначала $G^+$ (``n_pos``), затем $G^{\bot}$ (``n_neg``); ``values[system][metric]`` — массив с ``NaN`` = NA
    или отсутствующая генерация."""

    positions: list
    n_pos: int
    n_neg: int
    values: dict
    info: dict

    @property
    def systems(self) -> list[str]:
        return sorted(self.values)


def _jury_refusal_share(row: Mapping[str, str]) -> float | None:
    r"""Доля судей, назвавших ответ отказом (метка ``JURY_REFUSAL_LABEL`` страты строки), среди судей с меткой
    (``JUDGE_LABEL_COLUMNS``): 0, 0.5 или 1 при двух судьях; ``None``, если меток нет."""
    refusal = JURY_REFUSAL_LABEL[int(float(row["answerable"]))]
    labels = [label for label in (str(row.get(c) or "").strip() for c in JUDGE_LABEL_COLUMNS) if label]
    if not labels:
        return None
    return sum(label == refusal for label in labels) / len(labels)


def _refusal_columns(refused, failed, n_pos: int):
    r"""$1 - \mathrm{FAR}$ на $G^+$ и $\mathrm{AR}$ на $G^{\bot}$ по поточечной доле отказа ``refused`` (вопросы — в
    порядке ``ItemTable``, первые ``n_pos`` — $G^+$): сбой (``failed`` = 1) — худшее значение 0 в обоих столбцах
    (ADR-033a, п. 5), иначе NA в ``refused`` остаётся NA; вне своей страты — NA."""
    import numpy as np

    omf = np.where(failed == 1, 0.0, 1.0 - refused)
    ar = np.where(failed == 1, 0.0, refused)
    omf[n_pos:] = np.nan
    ar[:n_pos] = np.nan
    return omf, ar


def build_item_table(rows: Iterable[Mapping[str, str]], split: str = "test",
                     exclude_positions: Iterable[str] = ()) -> ItemTable:
    r"""Таблица из строк ``per_item_scores.csv``: фильтр по ``split`` (``all`` — без фильтра; строки без ``split``
    сохраняются), исключение позиций, роли $G^+$/$G^{\bot}$ по ``answerable``; производные столбцы отказа
    (``_refusal_columns``, сбой — худшее значение): по строгому детектору — индикаторы ``one_minus_far_strict`` и
    ``ar_strict``, по меткам жюри — ``one_minus_far_jury`` и ``ar_jury`` (доля судей с меткой отказа
    ``_jury_refusal_share``: 0, 0.5 или 1; без меток — NA)."""
    import numpy as np

    excluded = set(exclude_positions)
    kept = [r for r in rows if r["position_id"] not in excluded
            and (split == "all" or (r.get("split") or split) == split)]
    role: dict[str, int] = {}
    for r in kept:
        a = int(float(r["answerable"]))
        if role.setdefault(r["position_id"], a) != a:
            raise ValueError(f"{r['position_id']}: разные значения answerable у систем")
    pos = sorted(p for p, a in role.items() if a == 1)
    neg = sorted(p for p, a in role.items() if a == 0)
    universe = pos + neg
    index = {p: j for j, p in enumerate(universe)}
    values: dict[str, dict] = {}
    jury: dict[str, object] = {}
    info: dict[str, dict] = {}
    seen: set[tuple[str, str]] = set()
    for r in kept:
        sid = r["system_id"]
        key = (sid, r["position_id"])
        if key in seen:
            raise ValueError(f"повтор строки (система, позиция) {key}")
        seen.add(key)
        arrays = values.setdefault(sid, {m: np.full(len(universe), np.nan) for m in ITEM_METRICS})
        refused = jury.setdefault(sid, np.full(len(universe), np.nan))
        info.setdefault(sid, {c: (r.get(c) or "") for c in INFO_COLUMNS})
        j = index[r["position_id"]]
        for m in ITEM_METRICS:
            v = r.get(m)
            if v not in (None, ""):
                arrays[m][j] = float(v)
        share = _jury_refusal_share(r)
        if share is not None:
            refused[j] = share
    for sid, arrays in values.items():
        failed = arrays["failed"]
        arrays["one_minus_far_strict"], arrays["ar_strict"] = _refusal_columns(arrays["refusal_strict"], failed,
                                                                               len(pos))
        arrays["one_minus_far_jury"], arrays["ar_jury"] = _refusal_columns(jury[sid], failed, len(pos))
    return ItemTable(universe, len(pos), len(neg), values, info)


class SharedBootstrap:
    r"""Общий стратифицированный бутстреп таблицы: индексы ``stratified_bootstrap_indices`` и кратности."""

    def __init__(self, n_pos: int, n_neg: int, B: int, seed: int) -> None:
        self.indices = stratified_bootstrap_indices(n_pos, n_neg, B, seed)
        self.weights = bootstrap_weights(self.indices, n_pos + n_neg)
        self.B = B

    def means(self, values):
        return resampled_means(values, self.weights)


@dataclass(frozen=True)
class QSpec:
    r"""Композит $Q$ с компонентами ``components`` (столбцы таблицы) и равными весами; ``canonical`` —
    имена компонент в отчёте (``primary``, ``one_minus_far``, ``cr_id``, ``ar``)."""

    components: tuple
    canonical: tuple


def _metric_name(metric) -> str:
    return "q" if isinstance(metric, QSpec) else metric


def _stat_values(table: ItemTable, sid: str, metric, boot: SharedBootstrap):
    r"""Оценка $\hat\theta$ системы и её бутстреп-повторы (по собственным $I_k(f)$)."""
    import numpy as np

    arrays = table.values[sid]
    if isinstance(metric, QSpec):
        dec = q_contributions({k: arrays[k] for k in metric.components})
        if dec.q_x is None:
            return None, None, 0
        reps = sum(dec.weights[k] * boot.means(arrays[k]) for k in metric.components)
        n = int(np.sum(np.any([~np.isnan(arrays[k]) for k in metric.components], axis=0)))
        return dec.q_x, reps, n
    v = arrays[metric]
    known = ~np.isnan(v)
    if not known.any():
        return None, None, 0
    return float(v[known].mean()), boot.means(v), int(known.sum())


def _pair(table: ItemTable, boot: SharedBootstrap, x: str, y: str, metric, significance_level: float) -> dict:
    r"""Сравнение $(f, f')$: $\bar\delta$, интервал по общей матрице индексов, поточечные разности для
    критерия со сменой знаков (0 вне общих вопросов), критерий устойчивости ADR-018 и вклад компонент $Q$."""
    import numpy as np

    xa, ya = table.values[x], table.values[y]
    row: dict = {"metric": _metric_name(metric)}
    if isinstance(metric, QSpec):
        dec = q_contributions({k: xa[k] for k in metric.components}, {k: ya[k] for k in metric.components})
        d_items = dec.c_x - dec.c_y
        common = np.any([~np.isnan(xa[k]) & ~np.isnan(ya[k]) for k in metric.components], axis=0)
        if dec.delta is None or not common.any():
            return row | _empty_pair(table.positions)
        reps = sum(dec.weights[k] * boot.means(xa[k] - ya[k]) for k in metric.components)
        robust_test = "wilcoxon_zsplit"
        p_robust = wilcoxon_signed_rank(dec.c_x[common], dec.c_y[common]).p_value
        row |= {"mean_x": dec.q_x, "mean_y": dec.q_y, "delta": dec.delta, "cliffs_delta": None}
        for k, canon in zip(metric.components, metric.canonical):
            row[f"dq_{canon}"] = dec.by_component_x[k] - dec.by_component_y[k]
    else:
        d = xa[metric] - ya[metric]
        common = ~np.isnan(d)
        if not common.any():
            return row | _empty_pair(table.positions)
        d_items = np.where(common, d, 0.0)
        reps = boot.means(d)
        x_c, y_c = xa[metric][common], ya[metric][common]
        if metric in BINARY_METRICS:
            robust_test, p_robust = "mcnemar_exact", mcnemar_exact(x_c, y_c)
        else:
            robust_test, p_robust = "wilcoxon_zsplit", wilcoxon_signed_rank(x_c, y_c).p_value
        row |= {"mean_x": float(x_c.mean()), "mean_y": float(y_c.mean()), "delta": float(d[common].mean()),
                "cliffs_delta": cliffs_delta(x_c, y_c)}
    lo, hi = percentile_ci(reps, significance_level)
    finite = reps[~np.isnan(reps)]
    return row | {
        "n": int(common.sum()), "n_pos": int(common[:table.n_pos].sum()), "n_neg": int(common[table.n_pos:].sum()),
        "ci_low": lo, "ci_high": hi, "se_boot": float(finite.std(ddof=1)) if finite.size > 1 else None,
        "robust_test": robust_test, "p_robust": p_robust, "_d_items": d_items,
    }


def _empty_pair(positions) -> dict:
    import numpy as np

    return {"n": 0, "n_pos": 0, "n_neg": 0, "mean_x": None, "mean_y": None, "delta": None, "ci_low": None,
            "ci_high": None, "se_boot": None, "robust_test": None, "p_robust": None, "cliffs_delta": None,
            "_d_items": np.zeros(len(positions))}


def _models_of(systems: Iterable[str], cfg: dict) -> list[str]:
    r"""Модели $\mathcal{L}$: предрегистрированный список ``systems.models`` целиком (правило членства ADR-033a, даже
    если у модели нет данных) или, если списка нет, модели входа по префиксам $f_0$/$f_\rho$."""
    s_cfg = cfg.get("systems") or {}
    f0, frho = s_cfg.get("closed_book_prefix", "f_0__"), s_cfg.get("retrieval_prefix", "f_rho__")
    if s_cfg.get("models"):
        return list(dict.fromkeys(str(m) for m in s_cfg["models"]))
    systems = set(systems)
    found = {s[len(f0):] for s in systems if s.startswith(f0)} | {s[len(frho):] for s in systems if s.startswith(frho)}
    return sorted(found)


def family_pairs(systems: Iterable[str], cfg: dict) -> dict[str, list[tuple[str, str, str]]]:
    r"""Семьи Холма: ``C1`` — $(f_{\mathrm{prod}}, f')$ для каждой открытой $f'$ ($H_1$ при $f' = f_0^{(\ell)}$,
    $H_2$ при $f' = f_\rho^{(\ell)}$); ``C2`` — $(f_\rho^{(\ell)}, f_0^{(\ell)})$ ($H_3$); ``S`` — одно предзаявленное
    вторичное сравнение «Sumi с поиском» против «Sumi без поиска» (ADR-033a, п. 2; ``secondary.web_search``).
    Элементы — (x, y, гипотеза); $\bar\delta > 0$ означает «$x$ лучше $y$».

    При заданном ``systems.models`` семьи строятся по списку $\mathcal{L}$ целиком: размер семьи Холма определяется
    правилом членства, а не тем, какие прогоны дошли до конца; сравнение без данных остаётся в семье с $p = 1$
    (``confirmatory_rows``). Без списка семьи строятся по системам входа."""
    s_cfg = cfg.get("systems") or {}
    ref, web = s_cfg.get("reference", "sumi__corpus"), s_cfg.get("web", "sumi__web")
    f0, frho = s_cfg.get("closed_book_prefix", "f_0__"), s_cfg.get("retrieval_prefix", "f_rho__")
    systems = set(systems)
    models = _models_of(systems, cfg)
    registered = bool(s_cfg.get("models"))

    def present(*sids: str) -> bool:
        return registered or all(s in systems for s in sids)

    c1 = [(ref, f0 + m, "H1") for m in models if present(ref, f0 + m)]
    c1 += [(ref, frho + m, "H2") for m in models if present(ref, frho + m)]
    c2 = [(frho + m, f0 + m, "H3") for m in models if present(frho + m, f0 + m)]
    out = {"C1": c1, "C2": c2}
    if (cfg.get("secondary") or {}).get("web_search", True) and present(web, ref):
        out["S"] = [(web, ref, "web")]
    return out


def _role(branch: str, family: str, cfg: dict) -> str:
    r"""Под запасной метрикой F1 подтверждающей остаётся только семья из ``f1_families`` (ADR-033b: $H_3$),
    остальные — исследовательские; под $m_J^{\mathrm{corr}}$ подтверждающие обе семьи C1, C2. Сравнение «Sumi с
    поиском — без поиска» (семья ``S``) — вторичное в обеих ветвях."""
    if family == "S":
        return "secondary"
    if branch.startswith("m_corr"):
        return "confirmatory"
    f1_families = (cfg.get("confirmatory") or {}).get("f1_families", ["C2"])
    return "confirmatory" if family in f1_families else "exploratory"


@dataclass(frozen=True)
class Variant:
    r"""Вариант анализа чувствительности: исключённые позиции и системы, модели, возвращённые в семьи
    (``extra_models``), замена первичной метрики, состав $Q$, ограничение ветвей."""

    name: str
    exclude_positions: frozenset = frozenset()
    exclude_systems: str | None = None
    extra_models: tuple = ()
    primary_override: tuple = ()
    drop_components: tuple = ()
    component_map: tuple = ()
    branches: tuple | None = None


def build_variants(cfg: dict, pilot_ids: Iterable[str] | None) -> list[Variant]:
    r"""Основной анализ ``main`` и варианты из ``sensitivity.variants``: без вопросов пилота 12.11, без AgentWorld,
    только J1 / только J2, $Q$ без $\mathrm{CR}_{\mathrm{id}}$ / без $\mathrm{AR}$, только строгий детектор отказа;
    ``prereg_cutoff`` — $\mathcal{L}$ по исходному правилу ADR-033a, п. 1 (ADR-033c): системы моделей, установленных
    после срока, исключаются по выражению ``sensitivity.prereg_cutoff_pattern`` (только если вариант указан явно);
    ``l_before_exclusion`` — семьи по $\mathcal{L}$ до исключения моделей ``sensitivity.excluded_models`` (ADR-033d):
    их сравнения возвращаются в C1 и C2 без данных, с $p = 1$ (тоже только если вариант указан явно);
    ``refusal_jury`` — $\mathrm{AR}$ и $1 - \mathrm{FAR}$ в $Q$ по меткам жюри ``ar_jury``, ``one_minus_far_jury``
    (тоже только если вариант указан явно)."""
    sens = cfg.get("sensitivity") or {}
    names = sens.get("variants", list(VARIANTS))
    out = [Variant("main")]
    for name in names:
        if name == "without_pilot":
            if pilot_ids is None:
                print("  чувствительность without_pilot пропущена: нет файла подвыборки пилота")
                continue
            out.append(Variant(name, exclude_positions=frozenset(pilot_ids)))
        elif name == "without_agentworld":
            out.append(Variant(name, exclude_systems=sens.get("agentworld_pattern", "agentworld")))
        elif name == "prereg_cutoff":
            pattern = sens.get("prereg_cutoff_pattern")
            if not pattern:
                raise ValueError("вариант prereg_cutoff требует sensitivity.prereg_cutoff_pattern")
            out.append(Variant(name, exclude_systems=str(pattern)))
        elif name == "l_before_exclusion":
            extra = tuple(dict.fromkeys(str(m) for m in (sens.get("excluded_models") or [])))
            if not extra:
                raise ValueError("вариант l_before_exclusion требует sensitivity.excluded_models")
            out.append(Variant(name, extra_models=extra))
        elif name in ("jury_J1", "jury_J2"):
            col = "m_corr_j1" if name.endswith("J1") else "m_corr_j2"
            out.append(Variant(name, primary_override=(("m_corr", col),), branches=("m_corr",)))
        elif name == "q_without_cr_id":
            out.append(Variant(name, drop_components=("cr_id",)))
        elif name == "q_without_ar":
            out.append(Variant(name, drop_components=("ar",)))
        elif name == "refusal_strict":
            out.append(Variant(name, component_map=(("one_minus_far", "one_minus_far_strict"),
                                                    ("ar", "ar_strict"))))
        elif name == "refusal_jury":
            out.append(Variant(name, component_map=(("one_minus_far", "one_minus_far_jury"),
                                                    ("ar", "ar_jury"))))
        else:
            raise ValueError(f"неизвестный вариант чувствительности: {name}")
    return out


def q_spec(primary_column: str, cfg: dict, variant: Variant | None = None) -> QSpec:
    r"""Состав $Q$ ветви: ``composite.components`` с подстановкой первичной метрики вместо ``primary``."""
    canonical = tuple(c for c in (cfg.get("composite") or {}).get("components", COMPONENT_COLUMNS)
                      if variant is None or c not in variant.drop_components)
    mapping = dict(variant.component_map) if variant else {}
    columns = tuple(primary_column if c == "primary" else mapping.get(c, c) for c in canonical)
    return QSpec(columns, canonical)


def _primary_column(branch: str, variant: Variant) -> str:
    return dict(variant.primary_override).get(branch, branch)


def _has_values(table: ItemTable, column: str) -> bool:
    import numpy as np

    return any(not np.all(np.isnan(arrays[column])) for arrays in table.values.values())


def confirmatory_rows(table: ItemTable, boot: SharedBootstrap, cfg: dict, branches: Sequence[str],
                      variant: Variant, signflip_B: int, seed: int, significance_level: float) -> list[dict]:
    r"""Строки сравнений семей C1, C2 (и вторичного ``S``) для ветвей ``branches`` в варианте ``variant``:
    $\bar\delta$, интервал, $p$ критерия со сменой знаков, $\tilde p$ Холма внутри (ветвь, семья, метрика),
    отклонение, столбец устойчивости (Уилкоксон / Мак-Немар с той же поправкой) и минимальная обнаружимая разность.

    Сравнение без данных (системы нет во входе или у пары нет общих вопросов) остаётся в семье: в поправке Холма
    его $p$ принимается равным 1 (гипотеза не отклоняется, размер семьи не уменьшается), в таблице $p$ — NA.
    Модели ``variant.extra_models`` добавляются к $\mathcal{L}$ этого варианта (их сравнения обычно без данных)."""
    family_cfg = cfg
    if variant.extra_models:
        s_cfg = dict(cfg.get("systems") or {})
        s_cfg["models"] = _models_of(table.systems, cfg) + list(variant.extra_models)
        family_cfg = {**cfg, "systems": s_cfg}
    families = family_pairs(table.systems, family_cfg)
    if variant.exclude_systems:
        pattern = re.compile(variant.exclude_systems)
        families = {f: [(x, y, h) for x, y, h in pairs if not (pattern.search(x) or pattern.search(y))]
                    for f, pairs in families.items()}
    power = float(cfg.get("power", 0.8))
    rows: list[dict] = []
    for branch in branches:
        if variant.branches is not None and branch not in variant.branches:
            continue
        primary = _primary_column(branch, variant)
        for family, pairs in families.items():
            for metric in (primary, q_spec(primary, cfg, variant)):
                block = []
                for x, y, hyp in pairs:
                    if x in table.values and y in table.values:
                        stats_ = _pair(table, boot, x, y, metric, significance_level)
                    else:
                        stats_ = {"metric": _metric_name(metric)} | _empty_pair(table.positions)
                    block.append({"variant": variant.name, "role": _role(branch, family, cfg), "family": family,
                                  "hypothesis": hyp, "branch": branch, "primary_metric": primary,
                                  "system_x": x, "system_y": y,
                                  "display_x": (table.info.get(x) or {}).get("display", ""),
                                  "display_y": (table.info.get(y) or {}).get("display", "")} | stats_)
                for r in block:
                    r["m_family"] = len(block)
                rows += block
    tests = signflip_test_many([r["_d_items"] for r in rows], B=signflip_B, seed=seed) if rows else []
    for r, t in zip(rows, tests):
        r["test"] = f"signflip_{t.method}" if r["delta"] is not None else None
        r["p_value"] = t.p_value if r["delta"] is not None else None
    groups: dict[tuple, list[dict]] = {}
    for r in rows:
        groups.setdefault((r["branch"], r["family"], r["metric"]), []).append(r)
    for block in groups.values():
        p_holm = holm_correction([1.0 if r["p_value"] is None else r["p_value"] for r in block], significance_level)
        p_rob = holm_correction([1.0 if r["p_robust"] is None else r["p_robust"] for r in block],
                                significance_level)
        for r, ph, pr in zip(block, p_holm, p_rob):
            r["p_holm"] = None if r["p_value"] is None else ph
            r["p_robust_holm"] = None if r["p_robust"] is None else pr
            r["reject"] = rejects(ph, r["ci_low"], r["ci_high"], significance_level)
            r["reject_robust"] = bool(pr is not None and pr < significance_level)
            r["stability"] = "неустойчиво" if (r["delta"] is not None and r["reject"] != r["reject_robust"]) else ""
            if r["se_boot"] is not None:
                r["mdd"] = minimum_detectable_difference(r["se_boot"], significance_level, power, 1)
                r["mdd_holm"] = minimum_detectable_difference(r["se_boot"], significance_level, power,
                                                              r["m_family"])
    for r in rows:
        r.pop("_d_items", None)
    return rows


def decision_rows(rows: Sequence[dict], significance_level: float) -> list[dict]:
    r"""Итог по паре: первичная метрика и $Q$ рядом, ``established`` по правилу пересечения–объединения,
    ``direction`` — знак $\bar\delta$ установленного сравнения, ``unstable`` — расхождение с критерием ADR-018."""
    by_key: dict[tuple, dict] = {}
    for r in rows:
        key = (r["variant"], r["branch"], r["family"], r["system_x"], r["system_y"])
        by_key.setdefault(key, {})["q" if r["metric"] == "q" else "primary"] = r
    out = []
    for key in sorted(by_key):
        pair = by_key[key]
        prim, comp = pair.get("primary"), pair.get("q")
        if prim is None or comp is None:
            continue
        est = (prim["delta"] is not None and comp["delta"] is not None
               and established(prim, comp, significance_level))
        out.append({
            "variant": prim["variant"], "role": prim["role"], "family": prim["family"],
            "hypothesis": prim["hypothesis"], "branch": prim["branch"], "primary_metric": prim["primary_metric"],
            "system_x": prim["system_x"], "system_y": prim["system_y"],
            "display_x": prim["display_x"], "display_y": prim["display_y"],
            "delta_primary": prim["delta"], "ci_low_primary": prim["ci_low"], "ci_high_primary": prim["ci_high"],
            "p_holm_primary": prim["p_holm"], "reject_primary": prim["reject"],
            "delta_q": comp["delta"], "ci_low_q": comp["ci_low"], "ci_high_q": comp["ci_high"],
            "p_holm_q": comp["p_holm"], "reject_q": comp["reject"],
            "established": est, "direction": (1 if prim["delta"] > 0 else -1) if est else 0,
            "unstable": bool(prim["stability"] or comp["stability"]),
        })
    return out


def family_summary_rows(decisions: Sequence[dict], rows: Sequence[dict], significance_level: float) -> list[dict]:
    r"""По (вариант, ветвь, семья, гипотеза): размер семьи Холма, число сравнений гипотезы, нижние границы
    Dror et al. $k$ — отклонения Холма с $\bar\delta > 0$ по первичной метрике и по $Q$, число установленных
    сравнений в обе стороны; ``all_established`` — утверждение «для всех $\ell$» выполнено."""
    out = []
    keys = sorted({(d["variant"], d["branch"], d["family"], d["hypothesis"]) for d in decisions})
    for variant, branch, family, hyp in keys:
        dec = [d for d in decisions if (d["variant"], d["branch"], d["family"], d["hypothesis"])
               == (variant, branch, family, hyp)]
        fam_rows = [r for r in rows if (r["variant"], r["branch"], r["family"]) == (variant, branch, family)]
        hyp_rows = [r for r in fam_rows if r["hypothesis"] == hyp]

        def k_pos(metric_is_q: bool) -> int:
            return sum(1 for r in hyp_rows if (r["metric"] == "q") == metric_is_q and r["reject"]
                       and r["delta"] is not None and r["delta"] > 0)

        m = len(dec)
        k_est = sum(1 for d in dec if d["established"] and d["direction"] > 0)
        out.append({
            "variant": variant, "role": dec[0]["role"], "family": family, "hypothesis": hyp, "branch": branch,
            "m_family": len({(r["system_x"], r["system_y"]) for r in fam_rows}), "m": m,
            "k_primary": k_pos(False), "k_q": k_pos(True), "k_established": k_est,
            "k_established_negative": sum(1 for d in dec if d["established"] and d["direction"] < 0),
            "all_established": bool(m > 0 and k_est == m),
        })
    return out


def mdd_rows(rows: Sequence[dict], significance_level: float, power: float) -> list[dict]:
    r"""Таблица минимальных обнаружимых разностей по (ветвь, семья, метрика): медианы $n$ и бутстреп-$\mathrm{se}$,
    MDD при ``significance_level`` и на первом шаге Холма."""
    import numpy as np

    out = []
    keys = sorted({(r["branch"], r["family"], r["metric"]) for r in rows if r["variant"] == "main"})
    for branch, family, metric in keys:
        block = [r for r in rows if r["variant"] == "main" and (r["branch"], r["family"], r["metric"])
                 == (branch, family, metric) and r["se_boot"] is not None]
        if not block:
            continue
        se = float(np.median([r["se_boot"] for r in block]))
        m = block[0]["m_family"]
        out.append({"branch": branch, "family": family, "metric": metric, "m_family": m,
                    "n_median": float(np.median([r["n"] for r in block])), "se_median": se,
                    "mdd": minimum_detectable_difference(se, significance_level, power, 1),
                    "mdd_holm": minimum_detectable_difference(se, significance_level, power, m)})
    return out


def summary_rows(table: ItemTable, boot: SharedBootstrap, cfg: dict, significance_level: float) -> list[dict]:
    r"""Длинная сводка по системам: для каждой метрики $n$, число NA в её области, среднее, бутстреп-интервал
    по общей матрице индексов; для бинарных — число единиц $k$ и интервал Уилсона; $Q$ обеих ветвей."""
    import numpy as np

    out = []
    domain_sizes = {"pos": table.n_pos, "neg": table.n_neg, "all": table.n_pos + table.n_neg}
    metrics = [(m, m) for m in SUMMARY_METRICS] + [(f"q__{b}", q_spec(b, cfg)) for b in BRANCHES]
    for sid in table.systems:
        for name, metric in metrics:
            est, reps, n = _stat_values(table, sid, metric, boot)
            domain = "neg" if name in NEG_METRICS else "all" if name in ALL_METRICS else "pos"
            row = {"system_id": sid, **{c: table.info[sid][c] for c in INFO_COLUMNS}, "metric": name,
                   "n": n, "n_na": domain_sizes[domain] - n if not isinstance(metric, QSpec) else None,
                   "mean": est, "ci_low": None, "ci_high": None, "k": None, "wilson_low": None,
                   "wilson_high": None}
            if est is not None:
                row["ci_low"], row["ci_high"] = percentile_ci(reps, significance_level)
                if name in BINARY_METRICS:
                    v = table.values[sid][name]
                    k = int(np.nansum(v))
                    row["k"] = k
                    row["wilson_low"], row["wilson_high"] = wilson_ci(k, n, significance_level)
            out.append(row)
    return out


def _ranked_systems(table: ItemTable, cfg: dict) -> list[str]:
    default = ["^ext__", "^f_star__", "^sumi__web$"]
    patterns = [re.compile(p) for p in (cfg.get("systems") or {}).get("not_ranked", default)]
    return [s for s in table.systems if not any(p.search(s) for p in patterns)]


def rank_rows(table: ItemTable, boot: SharedBootstrap, cfg: dict, significance_level: float) -> list[dict]:
    r"""Исследовательские одновременные интервалы рангов по первичным метрикам обеих ветвей и по $Q$ обеих ветвей
    для систем $\mathcal{H}_{\mathrm{eval}}$ (внешний ориентир, оракул и «Sumi с поиском» не ранжируются)."""
    import numpy as np

    out = []
    ranked = _ranked_systems(table, cfg)
    metrics = [(b, b) for b in BRANCHES] + [(f"q__{b}", q_spec(b, cfg)) for b in BRANCHES]
    for name, metric in metrics:
        labels, est, reps = [], [], []
        for sid in ranked:
            e, r, _ = _stat_values(table, sid, metric, boot)
            if e is None:
                continue
            labels.append(sid)
            est.append(e)
            reps.append(r)
        if not labels:
            continue
        intervals, crit = rank_intervals_simultaneous(est, np.stack(reps, axis=1), labels, significance_level)
        for ri in sorted(intervals, key=lambda r: (r.rank, r.label)):
            out.append({"metric": name, "system_id": ri.label, "display": table.info[ri.label]["display"],
                        "estimate": ri.estimate, "rank": ri.rank, "rank_lower": ri.rank_lower,
                        "rank_upper": ri.rank_upper, "leader": ri.rank_lower == 1, "n_systems": len(labels),
                        "crit_value": crit, "B": boot.B})
    return out


def weight_rows(table: ItemTable, cfg: dict, seed: int, n_draws: int = 1000) -> list[dict]:
    r"""Описательная чувствительность ранжирования по $Q$ к весам (docs/metrics.md, §10.4; ADR-033b, п. 10) для
    систем, которые ранжируются (как в ``rank_intervals.csv``), по обеим ветвям первичной метрики.

    $Q_w(f) = \sum_k w_k \bar m_k(f)$ по средним компонент на $I_k(f)$ (при $w_k = 1/K$ — $Q(f)$ сводки).
    Варианты: ``equal`` — равные веса; ``without_<компонента>`` — компонента отброшена, остальные с равными весами;
    ``dirichlet`` — ``n_draws`` весов из $\mathrm{Dir}(1, \dots, 1)$ (``numpy.random.default_rng(seed)``).
    ``leader`` — система с наибольшим $Q_w$ (при равных — первая по идентификатору), ``leader_kept`` — совпадает ли
    лидер с лидером при равных весах (для ``dirichlet`` — доля выборок), ``tau_*`` — $\tau_b$ Кендалла между
    $Q_w$ и $Q$ при равных весах (среднее, 5-й перцентиль и минимум по выборкам)."""
    import numpy as np

    def tau(a, b) -> float | None:
        value = float(kendall_tau_b(a, b)[0])
        return None if math.isnan(value) else value

    ranked = _ranked_systems(table, cfg)
    out = []
    for branch in BRANCHES:
        spec = q_spec(branch, cfg)
        systems, means = [], []
        for sid in ranked:
            arrays = table.values[sid]
            m = [float(np.nanmean(arrays[k])) if (~np.isnan(arrays[k])).any() else math.nan for k in spec.components]
            if not any(math.isnan(v) for v in m):
                systems.append(sid)
                means.append(m)
        if len(systems) < 2:
            continue
        M = np.asarray(means)
        K = M.shape[1]

        def leader(q) -> str:
            return systems[int(np.argmax(q))]

        base = M.mean(axis=1)
        main_leader = leader(base)

        def row(variant: str, components, q_leader: str, kept, taus, draws=None) -> dict:
            finite = [t for t in taus if t is not None]
            return {"branch": branch, "variant": variant, "components": ";".join(components),
                    "n_systems": len(systems), "n_draws": draws, "leader": q_leader,
                    "leader_display": (table.info.get(q_leader) or {}).get("display", ""), "leader_kept": kept,
                    "tau_mean": float(np.mean(finite)) if finite else None,
                    "tau_p05": float(np.quantile(finite, 0.05)) if finite else None,
                    "tau_min": float(np.min(finite)) if finite else None}

        out.append(row("equal", spec.canonical, main_leader, True, [1.0]))
        for j, name in enumerate(spec.canonical):
            keep = [i for i in range(K) if i != j]
            if not keep:
                continue
            q = M[:, keep].mean(axis=1)
            out.append(row(f"without_{name}", [spec.canonical[i] for i in keep], leader(q),
                           leader(q) == main_leader, [tau(base, q)]))
        weights = np.random.default_rng(seed).dirichlet(np.ones(K), size=n_draws)
        draws = weights @ M.T
        kept = float(np.mean([leader(q) == main_leader for q in draws]))
        taus = [None if math.isnan(t) else float(t) for t in kendall_tau_b(base, draws)]
        out.append(row("dirichlet", spec.canonical, main_leader, kept, taus, n_draws))
    return out


def kendall_tau_b(x, ys):
    r"""$\tau_b$ Кендалла между вектором ``x`` и каждой строкой ``ys`` (вектор или матрица):
    $\tau_b = \sum_{i<j} s^x_{ij} s^y_{ij} / \sqrt{\sum_{i<j} (s^x_{ij})^2 \sum_{i<j} (s^y_{ij})^2}$,
    $s_{ij} = \mathrm{sign}(v_i - v_j)$ (совпадает с ``scipy.stats.kendalltau``); ``NaN``, если один из векторов
    постоянен."""
    import numpy as np

    x = np.asarray(x, dtype=float)
    ys = np.atleast_2d(np.asarray(ys, dtype=float))
    i, j = np.triu_indices(x.size, 1)
    sx = np.sign(x[i] - x[j])
    sy = np.sign(ys[:, i] - ys[:, j])
    den = np.sqrt(float(np.sum(sx * sx)) * np.sum(sy * sy, axis=1))
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0, (sy @ sx) / np.where(den > 0, den, 1.0), np.nan)


def decomposition_rows(table: ItemTable, boot: SharedBootstrap, cfg: dict, significance_level: float) -> list[dict]:
    r"""Описательное разложение по строкам DeepSeek (генератор Sumi): веб-поиск (Sumi с поиском − без),
    конвейер промышленной системы (Sumi без поиска − $f_\rho^{\mathrm{DS}}$), кэшированный поиск
    ($f_\rho^{\mathrm{DS}} - f_0^{\mathrm{DS}}$), генератор ($f_\rho^{(\ell)} - f_\rho^{\mathrm{DS}}$) — для
    первичной метрики и $Q$ обеих ветвей, с интервалами и вкладами компонент $Q$; без $p$-значений."""
    s_cfg = cfg.get("systems") or {}
    ref, web = s_cfg.get("reference", "sumi__corpus"), s_cfg.get("web", "sumi__web")
    f0, frho = s_cfg.get("closed_book_prefix", "f_0__"), s_cfg.get("retrieval_prefix", "f_rho__")
    gen = (cfg.get("decomposition") or {}).get("generator", "deepseek-r1-distill-qwen-32b-q5_k_m")
    systems = set(table.systems)
    pairs = [("web_search", web, ref), ("production_pipeline", ref, frho + gen),
             ("cached_retrieval", frho + gen, f0 + gen)]
    pairs += [("generator", frho + m, frho + gen) for m in _models_of(systems, cfg) if m != gen]
    out = []
    for branch in BRANCHES:
        for metric in (branch, q_spec(branch, cfg)):
            for contribution, x, y in pairs:
                if x not in systems or y not in systems:
                    continue
                r = _pair(table, boot, x, y, metric, significance_level)
                r.pop("_d_items", None)
                if r["delta"] is None:
                    continue
                out.append({"branch": branch, "contribution": contribution, "system_x": x, "system_y": y,
                            "display_x": table.info[x]["display"], "display_y": table.info[y]["display"]} | r)
    return out


# Порядок столбцов выходных CSV (фиксирован для побайтной воспроизводимости).
SUMMARY_COLUMNS = ("system_id", "display", "family", "kind", "mode", "model_id", "metric", "n", "n_na", "mean",
                   "ci_low", "ci_high", "k", "wilson_low", "wilson_high")
RANK_COLUMNS = ("metric", "system_id", "display", "estimate", "rank", "rank_lower", "rank_upper", "leader",
                "n_systems", "crit_value", "B")
DQ_COLUMNS = ("dq_primary", "dq_one_minus_far", "dq_cr_id", "dq_ar")
DECOMPOSITION_COLUMNS = ("branch", "metric", "contribution", "system_x", "system_y", "display_x", "display_y",
                         "n", "n_pos", "n_neg", "mean_x", "mean_y", "delta", "ci_low", "ci_high", "se_boot",
                         *DQ_COLUMNS)
COMPARISON_COLUMNS = ("variant", "role", "family", "hypothesis", "branch", "primary_metric", "metric", "system_x",
                      "system_y", "display_x", "display_y", "n", "n_pos", "n_neg", "mean_x", "mean_y", "delta",
                      "ci_low", "ci_high", "se_boot", "test", "p_value", "p_holm", "reject", "robust_test",
                      "p_robust", "p_robust_holm", "reject_robust", "stability", "cliffs_delta", "m_family", "mdd",
                      "mdd_holm", *DQ_COLUMNS)
DECISION_COLUMNS = ("variant", "role", "family", "hypothesis", "branch", "primary_metric", "system_x", "system_y",
                    "display_x", "display_y", "delta_primary", "ci_low_primary", "ci_high_primary",
                    "p_holm_primary", "reject_primary", "delta_q", "ci_low_q", "ci_high_q", "p_holm_q", "reject_q",
                    "established", "direction", "unstable")
FAMILY_COLUMNS = ("variant", "role", "family", "hypothesis", "branch", "m_family", "m", "k_primary", "k_q",
                  "k_established", "k_established_negative", "all_established")
MDD_COLUMNS = ("branch", "family", "metric", "m_family", "n_median", "se_median", "mdd", "mdd_holm")
WEIGHT_COLUMNS = ("branch", "variant", "components", "n_systems", "n_draws", "leader", "leader_display",
                  "leader_kept", "tau_mean", "tau_p05", "tau_min")


def _cell(value) -> str:
    """Значение ячейки CSV: NA — пустая строка, логические — 0/1, числа — шесть значащих цифр."""
    import numpy as np

    if value is None:
        return ""
    if isinstance(value, (bool, np.bool_)):
        return "1" if value else "0"
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if isinstance(value, (float, np.floating)):
        v = float(value)
        if math.isnan(v):
            return ""
        return f"{v + 0.0:.6g}"
    return str(value)


def write_table(path: Path, rows: Sequence[Mapping], columns: Sequence[str]) -> Path:
    """CSV с фиксированными столбцами (UTF-8, заголовок всегда, в том числе при пустой таблице)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(columns)
        for r in rows:
            writer.writerow([_cell(r.get(c)) for c in columns])
    return path


def read_csv_rows(paths: Iterable[Path]) -> list[dict]:
    rows: list[dict] = []
    for p in paths:
        with open(p, newline="", encoding="utf-8") as fh:
            rows += list(csv.DictReader(fh))
    return rows


def _resolve(path: str | Path) -> Path:
    from code import REPO_ROOT

    p = Path(path)
    return p if p.is_absolute() else REPO_ROOT / p


def _rel(path: Path) -> str:
    from code import REPO_ROOT

    try:
        return str(Path(path).resolve().relative_to(REPO_ROOT))
    except ValueError:
        return str(path)


def _sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_stats_config(path: str | Path = DEFAULT_CONFIG) -> tuple[dict, Path]:
    r"""Конфигурация статистики. Если передан файл без раздела ``confirmatory`` (например, ``eval.yaml`` из
    прежней цели ``make stats``), читается ``code/configs/stats.yaml``."""
    from code import load_config

    p = _resolve(path)
    cfg = load_config(p)
    if "confirmatory" not in cfg:
        p = _resolve(DEFAULT_CONFIG)
        print(f"  {_rel(_resolve(path))} не содержит раздела confirmatory — читается {_rel(p)}")
        cfg = load_config(p)
    return cfg, p


def _adr034_commit(sha: str) -> tuple[bool | None, str]:
    r"""Проверка ``adr034_sha`` по репозиторию (только чтение): ``(True, …)`` — коммит есть и в его
    ``docs/decisions.md`` записан ADR-034; ``(False, причина)`` — нет; ``(None, причина)`` — проверить нельзя (нет
    git или код запущен не из клона репозитория, например из архива) — тогда достаточно формата sha."""
    import subprocess

    from code import REPO_ROOT

    try:
        inside = subprocess.run(["git", "rev-parse", "--is-inside-work-tree"], cwd=REPO_ROOT, capture_output=True,
                                text=True)
    except OSError:
        return None, "git недоступен, коммит ADR-034 не проверен"
    if inside.returncode != 0 or inside.stdout.strip() != "true":
        return None, "каталог не является клоном репозитория, коммит ADR-034 не проверен"
    shown = subprocess.run(["git", "show", f"{sha}:docs/decisions.md"], cwd=REPO_ROOT, capture_output=True,
                           text=True)
    if shown.returncode != 0:
        return False, f"adr034_sha = {sha!r}: такого коммита (с docs/decisions.md) в репозитории нет"
    if "ADR-034" not in shown.stdout:
        return False, f"adr034_sha = {sha!r}: в docs/decisions.md этого коммита нет ADR-034"
    return True, "коммит ADR-034 найден"


def confirmatory_mode(cfg: dict, provisional: bool) -> tuple[bool, list[str], str]:
    r"""Защита ADR-034: окончательные файлы $H_1$–$H_3$ — только при ``primary_metric`` ∈ {m_corr, f1, none} и
    ``adr034_sha`` — sha коммита (hex, 7–40 знаков), в ``docs/decisions.md`` которого записан ADR-034
    (``_adr034_commit``; вне клона репозитория проверяется только формат); иначе — лишь предварительные
    (``--provisional``) по обеим ветвям. Возвращает (окончательный режим, ветви окончательного режима, пояснение)."""
    conf = cfg.get("confirmatory") or {}
    primary, sha = conf.get("primary_metric"), conf.get("adr034_sha")
    if primary is None and sha is None:
        reason = "в stats.yaml не заданы primary_metric и adr034_sha (ADR-034)"
    elif primary not in ("m_corr", "f1", "none"):
        reason = f"primary_metric = {primary!r}: допустимы m_corr, f1, none"
    elif not sha or not _SHA_RE.fullmatch(str(sha)):
        reason = f"adr034_sha = {sha!r}: нужен git sha коммита ADR-034"
    else:
        found, note = _adr034_commit(str(sha))
        if found is False:
            return False, [], note
        return True, ([] if primary == "none" else [primary]), f"ADR-034 зафиксирован ({note})"
    return False, [], reason


def run_stats(cfg: dict, rows: Sequence[Mapping], out_dir: Path, provisional: bool = False,
              pilot_ids: Iterable[str] | None = None, B: int | None = None, signflip_B: int | None = None,
              split: str | None = None) -> dict[str, Path]:
    r"""Все расчёты ``make stats`` по строкам поточечных оценок; возвращает записанные файлы."""
    seed = int(cfg.get("seed", SEED))
    level = float(cfg.get("significance_level", 0.05))
    power = float(cfg.get("power", 0.8))
    B = int(B or cfg.get("bootstrap_B", 10000))
    signflip_B = int(signflip_B or cfg.get("signflip_B", 100000))
    split = split or cfg.get("split", "test")
    out_dir = Path(out_dir)
    written: dict[str, Path] = {}

    if split != "all" and any(not r.get("split") for r in rows):
        print("  у части строк нет split — они включены в анализ")
    table = build_item_table(rows, split)
    if not table.positions:
        raise ValueError(f"нет поточечных оценок на split {split!r}")
    boot = SharedBootstrap(table.n_pos, table.n_neg, B, seed)
    print(f"  split {split}: {table.n_pos} G+ / {table.n_neg} G⊥, систем {len(table.systems)}; "
          f"B = {B}, B знаков = {signflip_B}")

    written["system_summary"] = write_table(out_dir / "system_summary.csv",
                                            summary_rows(table, boot, cfg, level), SUMMARY_COLUMNS)
    written["rank_intervals"] = write_table(out_dir / "rank_intervals.csv",
                                            rank_rows(table, boot, cfg, level), RANK_COLUMNS)
    written["decomposition"] = write_table(out_dir / "decomposition.csv",
                                           decomposition_rows(table, boot, cfg, level), DECOMPOSITION_COLUMNS)
    draws = int((cfg.get("sensitivity") or {}).get("dirichlet_draws", 1000))
    written["q_weights"] = write_table(out_dir / "q_weights.csv", weight_rows(table, cfg, seed, draws),
                                       WEIGHT_COLUMNS)

    final, final_branches, reason = confirmatory_mode(cfg, provisional)
    runs: list[tuple[str, list[str]]] = []
    if final:
        if final_branches:
            runs.append(("", final_branches))
        else:
            print("  primary_metric = none: H1–H3 только описательно (ADR-034), файлы семей не пишутся")
    else:
        print(f"  H1–H3 не вычисляются как окончательные: {reason}")
    if provisional:
        runs.append(("_provisional", list(BRANCHES)))
    elif not final:
        print("  для предварительного расчёта обеих ветвей — флаг --provisional (файлы *_provisional.csv)")

    if runs:
        planned = family_pairs(table.systems, cfg)
        absent = sorted({s for pairs in planned.values() for x, y, _ in pairs for s in (x, y)
                         if s not in table.values})
        if absent:
            print(f"  нет данных у систем семей ({', '.join(absent)}): сравнения остаются в семьях с p = 1")
        if not (cfg.get("systems") or {}).get("models"):
            print("  systems.models не задан: семьи Холма построены по системам входа, а не по списку L (ADR-033a)")
    tables_cache: dict[frozenset, tuple[ItemTable, SharedBootstrap]] = {frozenset(): (table, boot)}
    variants = build_variants(cfg, pilot_ids) if runs else []
    for suffix, branches in runs:
        branches = [b for b in branches if _has_values(table, b)]
        missing = sorted(set(BRANCHES if suffix else final_branches) - set(branches))
        if missing:
            print(f"  ветви без данных пропущены: {', '.join(missing)}")
        all_rows: list[dict] = []
        for variant in variants:
            if variant.exclude_positions not in tables_cache:
                sub = build_item_table(rows, split, variant.exclude_positions)
                tables_cache[variant.exclude_positions] = (sub, SharedBootstrap(sub.n_pos, sub.n_neg, B, seed))
            v_table, v_boot = tables_cache[variant.exclude_positions]
            all_rows += confirmatory_rows(v_table, v_boot, cfg, branches, variant, signflip_B, seed, level)
        decisions = decision_rows(all_rows, level)
        main_rows = [r for r in all_rows if r["variant"] == "main"]
        written[f"comparisons{suffix}"] = write_table(out_dir / f"comparisons{suffix}.csv", main_rows,
                                                      COMPARISON_COLUMNS)
        written[f"sensitivity{suffix}"] = write_table(out_dir / f"sensitivity{suffix}.csv",
                                                      [r for r in all_rows if r["variant"] != "main"],
                                                      COMPARISON_COLUMNS)
        written[f"decisions{suffix}"] = write_table(out_dir / f"decisions{suffix}.csv", decisions, DECISION_COLUMNS)
        written[f"families{suffix}"] = write_table(out_dir / f"families{suffix}.csv",
                                                   family_summary_rows(decisions, all_rows, level), FAMILY_COLUMNS)
        written[f"mdd{suffix}"] = write_table(out_dir / f"mdd{suffix}.csv", mdd_rows(all_rows, level, power),
                                              MDD_COLUMNS)
        for d in decisions:
            if d["variant"] == "main" and d["established"]:
                sign = "лучше" if d["direction"] > 0 else "хуже"
                print(f"  [{d['branch']}{suffix}] {d['family']}: {d['system_x']} {sign} {d['system_y']}"
                      f"{' (неустойчиво)' if d['unstable'] else ''}")
    return written


def _packages() -> dict:
    import platform
    from importlib import metadata

    out = {"python": platform.python_version()}
    for name in ("numpy", "scipy"):
        try:
            out[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            out[name] = None
    return out


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default=DEFAULT_CONFIG, help="конфигурация статистики (code/configs/stats.yaml)")
    parser.add_argument("--per-item", help="CSV поточечных оценок (по умолчанию inputs.per_item из stats.yaml)")
    parser.add_argument("--runs", nargs="*",
                        help="run_id прогонов: читать results/runs/<run_id>/per_item.csv вместо публичного файла")
    parser.add_argument("--out-dir", help="каталог выходных CSV (по умолчанию output_dir из stats.yaml)")
    parser.add_argument("--provisional", action="store_true",
                        help="предварительный расчёт H1–H3 по обеим ветвям (m_corr и F1) в файлы *_provisional.csv")
    parser.add_argument("--split", choices=("test", "dev", "all"), help="по умолчанию split из stats.yaml")
    parser.add_argument("--B", type=int, help="число бутстреп-повторов (по умолчанию bootstrap_B)")
    parser.add_argument("--signflip-B", type=int, help="число наборов знаков (по умолчанию signflip_B)")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    from code import REPO_ROOT

    args = build_parser().parse_args(argv)
    cfg, cfg_path = load_stats_config(args.config)
    inputs = cfg.get("inputs") or {}
    if args.runs:
        per_item_paths = [REPO_ROOT / "results" / "runs" / rid / "per_item.csv" for rid in args.runs]
    else:
        per_item_paths = [_resolve(args.per_item or inputs.get("per_item", "results/tables/per_item_scores.csv"))]
    for p in per_item_paths:
        if not p.exists():
            raise SystemExit(f"нет файла поточечных оценок {_rel(p)} (code.eval.score_run --publish)")
    pilot_path = _resolve(inputs.get("pilot_subset", "results/subsets/open12-v1.jsonl"))
    pilot_ids = None
    if pilot_path.exists():
        with open(pilot_path, encoding="utf-8") as fh:
            pilot_ids = sorted({json.loads(line)["position_id"] for line in fh if line.strip()})
    out_dir = _resolve(args.out_dir or cfg.get("output_dir", "results/tables"))
    rows = read_csv_rows(per_item_paths)
    print(f"stats: {', '.join(_rel(p) for p in per_item_paths)} → {_rel(out_dir)}")
    written = run_stats(cfg, rows, out_dir, provisional=args.provisional, pilot_ids=pilot_ids, B=args.B,
                        signflip_B=args.signflip_B, split=args.split)
    conf = cfg.get("confirmatory") or {}
    final, _, reason = confirmatory_mode(cfg, args.provisional)
    manifest = {
        "command": " ".join(["python -m code.eval.stats", *(sys.argv[1:] if argv is None else argv)]),
        "config": {"path": _rel(cfg_path), "sha256": _sha256(cfg_path)},
        "inputs": [{"path": _rel(p), "sha256": _sha256(p)} for p in per_item_paths]
        + ([{"path": _rel(pilot_path), "sha256": _sha256(pilot_path)}] if pilot_ids is not None else []),
        "split": args.split or cfg.get("split", "test"),
        "seed": int(cfg.get("seed", SEED)),
        "bootstrap_B": int(args.B or cfg.get("bootstrap_B", 10000)),
        "signflip_B": int(args.signflip_B or cfg.get("signflip_B", 100000)),
        "significance_level": float(cfg.get("significance_level", 0.05)),
        "final": final, "provisional": bool(args.provisional), "guard": reason,
        "primary_metric": conf.get("primary_metric"), "adr034_sha": conf.get("adr034_sha"),
        "outputs": [{"path": _rel(p), "sha256": _sha256(p)} for _, p in sorted(written.items())],
        "packages": _packages(),
    }
    manifest_path = out_dir / "stats_manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"  → {len(written)} таблиц и {_rel(manifest_path)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
