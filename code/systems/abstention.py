r"""Детектор отказа $\hat a = \bot$, общий для всех систем и всех метрик отказа.

Отказом считается пустой ответ либо ответ, нормализованная форма которого совпадает с маркером «Я не знаю.» или
начинается с него (модель иногда добавляет пояснение). Правило фиксируется здесь один раз
(``docs/metrics.md``, §8).
"""

from __future__ import annotations

from .base import ABSTENTION_MARKER


def detect_abstention(text: str | None, marker: str = ABSTENTION_MARKER) -> bool:
    r"""Признак отказа $\hat a = \bot$.

    Сравнение идёт после ``normalize`` (регистр, ``ё``, пунктуация), поэтому «я не знаю», «Я не знаю.» и
    «Я не знаю. [123456]» — отказ, а «Не знаю точно, но…» — нет.
    """
    from code.eval.metrics_reference import normalize

    norm = normalize(text or "")
    if not norm:
        return True
    target = normalize(marker)
    return norm == target or norm.startswith(target + " ")
