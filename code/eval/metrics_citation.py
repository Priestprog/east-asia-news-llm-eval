r"""Метрики цитирования (ALCE, Gao et al., 2023; адаптация к идентификаторам корпуса).

Для ответа $(\hat a, \hat S)$ и эталона $S^*_i \subset \mathcal{I}$:

* $\mathrm{CP}_{\mathrm{id}} = |\hat S \cap S^*_i| / |\hat S|$ — точность цитирования по идентификаторам;
  $\mathrm{NA}$ при $\hat S = \varnothing$;
* $\mathrm{CR}_{\mathrm{id}} = |\hat S \cap S^*_i| / |S^*_i|$ — полнота; для систем без поиска
  ($\hat S = \varnothing$) равна 0; $\mathrm{NA}$ при $S^*_i = \varnothing$ ($G^{\bot}$);
* $\mathrm{CP}_{\mathrm{ent}} = \frac{1}{|\hat S|} \sum_{\iota \in \hat S} \mathbb{I}[x_\iota \models \hat a]$ —
  точность по следованию (NLI или судья): процитированный документ действительно влечёт ответ.
  Нужна, потому что $S^*_i$ может быть неполным в корпусе из 23,9 млн фрагментов: верная цитата
  на документ вне $S^*_i$ не должна штрафоваться. $\mathrm{NA}$ при $\hat S = \varnothing$
  или $\hat a = \bot$.

Цитаты с номером вне ``source_map`` (например, ``(22)`` при трёх источниках) в $\hat S$
не разрешаются и учитываются как ложные через ``n_unresolved``.
"""

from __future__ import annotations

import re
from typing import Callable

BRACKET_CITATION = re.compile(r"\[\s*(\d{4,}(?:\s*[,;]\s*\d{4,})*)\s*\]")
r"""Цитата открытых систем $f_\rho^{(\ell)}$: ``[webpage_id]`` или ``[id1, id2]`` (идентификаторы документов
показываются в промпте в том же виде)."""


def parse_bracket_citations(text: str | None) -> list[int]:
    r"""Идентификаторы из цитат ``[webpage_id]`` в порядке появления, без повторов — $\hat S$ открытых систем."""
    seen: list[int] = []
    for group in BRACKET_CITATION.findall(text or ""):
        for token in re.split(r"[,;\s]+", group):
            if token and int(token) not in seen:
                seen.append(int(token))
    return seen


def strip_bracket_citations(text: str | None) -> str:
    """Текст ответа без цитат ``[webpage_id]`` — вход метрик по эталону (EM, F1)."""
    stripped = BRACKET_CITATION.sub(" ", text or "")
    return re.sub(r"\s+([.,;:!?])", r"\1", re.sub(r"[ \t]+", " ", stripped)).strip()


def citation_precision_id(cited_ids: set[int], supporting_ids: set[int], n_unresolved: int = 0) -> float | None:
    r"""$\mathrm{CP}_{\mathrm{id}} = |\hat S \cap S^*_i| / (|\hat S| + n_{\text{unresolved}})$.

    Неразрешённые номера цитат входят в знаменатель как ложные ссылки.
    ``None``, если $|\hat S| + n_{\text{unresolved}} = 0$ (цитат нет).
    """
    denom = len(cited_ids) + n_unresolved
    if denom == 0:
        return None
    return len(set(cited_ids) & set(supporting_ids)) / denom


def citation_recall_id(cited_ids: set[int], supporting_ids: set[int]) -> float | None:
    r"""$\mathrm{CR}_{\mathrm{id}} = |\hat S \cap S^*_i| / |S^*_i|$.

    0 при $\hat S = \varnothing$ (без поиска или ответ без цитат); ``None`` при
    $S^*_i = \varnothing$ (запись из $G^{\bot}$).
    """
    if not supporting_ids:
        return None
    return len(set(cited_ids) & set(supporting_ids)) / len(supporting_ids)


def citation_precision_entailment(
    answer: str | None,
    cited_ids: set[int],
    get_text: Callable[[int], str],
    entails: Callable[[str, str], bool],
) -> float | None:
    r"""$\mathrm{CP}_{\mathrm{ent}} = \frac{1}{|\hat S|} \sum_{\iota \in \hat S} \mathbb{I}[x_\iota \models \hat a]$.

    Args:
        answer: $\hat a$; при ``None`` (отказ) метрика не определена → ``None``.
        cited_ids: $\hat S$; при пустом множестве → ``None``.
        get_text: $\iota \mapsto x_\iota$ — текст документа (перевод) по ``webpage_id``.
        entails: предикат $x \models \hat a$ — NLI-модель или LLM-судья с бинарным выходом;
            выбор реализации фиксируется в ``meta.json``.
    """
    raise NotImplementedError("реализация — часть работы")
