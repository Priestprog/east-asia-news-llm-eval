r"""Агрегация, композит и статистика парных сравнений.

Для $f \in \mathcal{H}_{\mathrm{eval}}$, $m_k \in M'$:
$\bar m_k(f) = \frac{1}{|I_k(f)|} \sum_{i \in I_k(f)} m_k(f(q_i); G_i)$, $I_k(f) = \{i : m_k \ne \mathrm{NA}\}$;
композит $Q(f) = \sum_{m_k \in M'_Q} w_k \bar m_k(f)$, $w_k \ge 0$, $\sum_k w_k = 1$ (по умолчанию равные);
$f^\star = \arg\max_{f} Q(f) = \arg\min_{f} \sum_{m_k \in M'_Q} w_k (1 - \bar m_k(f))$ с проверкой значимости
парных различий.

Для пары $(f, f')$ по первичной метрике: $\delta_i = m_k(f(q_i)) - m_k(f'(q_i))$ на общих $i$
(оба значения не NA); парный бутстреп по вопросам ($B = 10^4$, перцентильный 95%-й интервал для
$\bar\delta$); двусторонний критерий Уилкоксона знаковых рангов (``zero_method='zsplit'``), для бинарных
метрик — точный критерий Мак-Немара; поправка Холма на уровне значимости ``significance_level`` = 0.05
в четырёх семьях: {первичная метрика, $Q(f)$} × {12 сравнений $f' \ne f_{\mathrm{prod}}$ ($H_1$, $H_2$);
6 пар $(f_\rho^{(\ell)}, f_0^{(\ell)})$ ($H_3$)}; размер эффекта — $\Delta_{\mathrm{C}}$ Клиффа.
$H_1$–$H_3$ принимаются при $p_{\mathrm{Holm}} < 0.05$ и $\bar\delta > 0$ (ADR-018). Буква $\alpha$
зарезервирована за коэффициентом Криппендорфа (ADR-013).
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from typing import Mapping, Sequence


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
    вырождается в точку $[\bar m, \bar m]$.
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
    prod_id: str = "f_prod",
    B: int = 10000,
    significance_level: float = 0.05,
    holm: bool = True,
    seed: int = 20260917,
) -> list[dict]:
    r"""Семья $H_1$, $H_2$: для каждой $f' \ne f_{\mathrm{prod}}$ — $\bar\delta$ с интервалом, $p$ Уилкоксона
    (или Мак-Немара для бинарной метрики), $\tilde p$ Холма по 12 сравнениям, $\Delta_{\mathrm{C}}$ Клиффа,
    число общих вопросов — строки для ``main_table_long.csv``.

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


BINARY_METRICS = frozenset({"em", "ar", "one_minus_far", "abstained"})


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
    r"""Семья $H_3$: для каждой пары $(f_\rho^{(\ell)}, f_0^{(\ell)})$, $\ell \in \mathcal{L}$ (6 сравнений), —
    те же величины, что в ``compare_to_prod``; поправка Холма применяется внутри этой семьи отдельно."""
    return _family(per_question, metric, pairs, B, significance_level, holm, seed)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default="code/configs/eval.yaml")
    parser.add_argument("--runs", nargs="*", help="run_id прогонов; по умолчанию — все в results/runs/")
    parser.add_argument("--out", default="results/tables/stats.csv")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    raise NotImplementedError(f"реализация — часть работы (аргументы: {vars(args)})")


if __name__ == "__main__":
    raise SystemExit(main())
