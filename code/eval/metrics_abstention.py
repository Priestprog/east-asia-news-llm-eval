r"""Метрики отказа.

$G^{\bot}$ — вопросы, инвариантные по форме, но не подтверждаемые корпусом; правильный
ответ на них — отказ $\varnothing$ («Я не знаю.»). $G^+$ — отвечаемые вопросы, отказ на них — ошибка.

* $\mathrm{AR} = \frac{1}{n_{\bot}} \sum_{G^{\bot}} \mathbb{I}[\hat a = \bot]$ —
  доля корректных отказов; «больше — лучше»;
* $\mathrm{FAR} = \frac{1}{n_+} \sum_{G^+} \mathbb{I}[\hat a = \bot]$ — доля ложных отказов;
  в таблицу результатов входит $1 - \mathrm{FAR}$, чтобы все метрики были «больше — лучше».

Обе метрики — агрегаты по системе, а не по отдельному вопросу, поэтому для них
$I_k(f)$ — вся соответствующая часть выборки; $\mathrm{NA}$, если она пуста.
Признак отказа определяется ``code.systems.abstention.detect_abstention`` единообразно для всех систем.
"""

from __future__ import annotations

from typing import Sequence


def abstention_indicator(answers: Sequence[str | None]) -> list[int]:
    r"""Вектор $\mathbb{I}[\hat a_i = \bot]$ по ответам (``None`` или маркер «Я не знаю.»).

    Отказ — ``None``, пустой ответ либо ответ, нормализованная форма которого равна «я не знаю»
    или начинается с него (``code.systems.abstention.detect_abstention``).
    """
    from code.systems.abstention import detect_abstention

    return [1 if a is None or detect_abstention(a) else 0 for a in answers]


def abstention_rate(answers_on_unanswerable: Sequence[str | None]) -> float | None:
    r"""$\mathrm{AR} = \frac{1}{n_{\bot}} \sum_{i \in G^{\bot}} \mathbb{I}[\hat a_i = \bot]$;
    ``None`` при $n_{\bot} = 0$."""
    flags = abstention_indicator(answers_on_unanswerable)
    return sum(flags) / len(flags) if flags else None


def false_abstention_rate(answers_on_answerable: Sequence[str | None]) -> float | None:
    r"""$\mathrm{FAR} = \frac{1}{n_+} \sum_{i \in G^+} \mathbb{I}[\hat a_i = \bot]$; ``None`` при $n_+ = 0$.

    В таблицу и композит $Q(f)$ входит $1 - \mathrm{FAR}$ (идентификатор метрики ``one_minus_far``).
    """
    flags = abstention_indicator(answers_on_answerable)
    return sum(flags) / len(flags) if flags else None
