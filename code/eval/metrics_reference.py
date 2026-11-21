r"""Метрики по эталону (определены на $G^+$).

Для записи $G_i = (q_i, A^*_i, S^*_i, \mu_i)$ с каноническим ответом и алиасами $A^*_i$
и ответа $\hat a$:

* $\mathrm{EM} = \max_{a \in A^*_i} \mathbb{I}[\mathrm{norm}(\hat a) = \mathrm{norm}(a)]$;
* токенный F1 после лемматизации, максимум по алиасам;
* BERTScore-F1 с мультиязычным энкодером, максимум по алиасам;
* косинусная близость эмбеддингов (``sentence-transformers``), максимум по алиасам.

Правило NA: на $G^{\bot}$ метрики по эталону не определены (``None``).
Отказ $\hat a = \bot$ на $G^+$ — неверный ответ, метрика равна 0 (отказы на $G^+$
учитываются отдельно через $\mathrm{FAR}$). Транслитерация имён ломает EM и F1, поэтому
алиасы обязательны, а BERTScore и косинус даются как мягкие метрики.
"""

from __future__ import annotations

import re
from functools import lru_cache
from typing import Sequence

# Стоп-слова по леммам (docs/metrics.md, §3, шаг 8): предлоги, союзы, частицы; отрицательные
# частицы «не», «ни» в список не входят. Список версионируется вместе с выборкой.
STOPWORDS_RU: frozenset[str] = frozenset()

# Внешние служебные слова: снимаются только в начале и в конце ответа
_EDGE_WORDS = frozenset({"год", "года", "году", "г", "the", "a", "an"})
_DECIMAL = re.compile(r"(?<=\d)[.,](?=\d)")
_NON_WORD = re.compile(r"[^\w\s\u0001]", re.UNICODE)
_CYRILLIC = re.compile(r"[а-я]")


def normalize(text: str) -> str:
    r"""$\mathrm{norm}(\cdot)$: нижний регистр, ``ё → е``, удаление пунктуации и кавычек,
    схлопывание пробелов, снятие внешних артиклей и служебных слов («год», «г.»).

    Десятичный разделитель внутри числа сохраняется и приводится к точке: «2,7» и «2.7» совпадают.
    """
    text = (text or "").lower().replace("ё", "е")
    text = _DECIMAL.sub("\u0001", text)
    text = _NON_WORD.sub(" ", text).replace("_", " ").replace("\u0001", ".")
    tokens = text.split()
    while tokens and tokens[0] in _EDGE_WORDS:
        tokens.pop(0)
    while tokens and tokens[-1] in _EDGE_WORDS:
        tokens.pop()
    return " ".join(tokens)


@lru_cache(maxsize=1)
def _morph():
    import pymorphy3

    return pymorphy3.MorphAnalyzer()


@lru_cache(maxsize=65536)
def _lemma(token: str) -> str:
    return _morph().parse(token)[0].normal_form if _CYRILLIC.search(token) else token


def lemmatize_tokens(text: str) -> list[str]:
    """Токены ``normalize(text)``, приведённые к леммам ``pymorphy3`` (для русского);
    латиница, цифры и китайские иероглифы остаются как есть."""
    return [_lemma(t) for t in normalize(text).split()]


def exact_match(answer: str | None, aliases: Sequence[str]) -> float | None:
    r"""$\mathrm{EM} = \max_{a \in A^*_i} \mathbb{I}[\mathrm{norm}(\hat a) = \mathrm{norm}(a)]$.

    Возвращает 0 при отказе, ``None`` при пустом ``aliases`` (запись из $G^{\bot}$).
    """
    refs = [normalize(a) for a in aliases if normalize(a)]
    if not refs:
        return None
    if _is_abstention(answer):
        return 0.0
    norm = normalize(answer)
    return 1.0 if any(norm == ref for ref in refs) else 0.0


def _is_abstention(answer: str | None) -> bool:
    """Отказ для EM и F1: ``None`` (решение детектора отказа, ADR-033a, п. 5) или строгая формула «Я не знаю».

    Мягкие отказы и сбои отсекает вызывающий код (``score_run`` передаёт ``None``); здесь не применяется
    прежнее правило префикса «я не знаю…», иначе длинный содержательный ответ с такой оговоркой получал бы 0.
    """
    from code.eval.answer_clean import detect_refusal

    return answer is None or detect_refusal(answer)["strict"]


def _f1_tokens(pred: list[str], gold: list[str]) -> float:
    from collections import Counter

    if not pred or not gold:
        return 0.0
    common = sum((Counter(pred) & Counter(gold)).values())
    if common == 0:
        return 0.0
    precision, recall = common / len(pred), common / len(gold)
    return 2 * precision * recall / (precision + recall)


def token_f1(answer: str | None, aliases: Sequence[str]) -> float | None:
    r"""Токенный F1 по леммам, максимум по алиасам.

    $P = |T(\hat a) \cap T(a)| / |T(\hat a)|$, $R = |T(\hat a) \cap T(a)| / |T(a)|$,
    $\mathrm{F1} = 2PR / (P + R)$ по мультимножествам лемм ($\cap$ — пересечение мультимножеств);
    $\mathrm{F1} = \max_{a \in A^*_i}$. 0 при отказе или пустом пересечении; ``None`` на $G^{\bot}$.
    Стоп-слова ``STOPWORDS_RU`` снимаются с обеих сторон (пока список пуст).
    """
    golds = [[t for t in lemmatize_tokens(a) if t not in STOPWORDS_RU] for a in aliases]
    golds = [g for g in golds if g]
    if not golds:
        return None
    if _is_abstention(answer):
        return 0.0
    pred = [t for t in lemmatize_tokens(answer) if t not in STOPWORDS_RU]
    return max(_f1_tokens(pred, gold) for gold in golds)


def bertscore_f1(
    answers: Sequence[str | None],
    aliases: Sequence[Sequence[str]],
    model_type: str = "bert-base-multilingual-cased",
    batch_size: int = 32,
) -> list[float | None]:
    r"""BERTScore-F1 (Zhang et al., 2020) по паре (ответ, алиас), максимум по алиасам; батчевая версия.

    Используется мультиязычный энкодер (русский ответ может содержать китайские имена в оригинале).
    Без бейзлайн-масштабирования, чтобы значение оставалось в $[0, 1]$. 0 при отказе;
    ``None`` на $G^{\bot}$. Версия модели фиксируется в ``meta.json``.
    """
    raise NotImplementedError("реализация — часть работы")


def cosine_similarity(answer: str | None, aliases: Sequence[str], encoder) -> float | None:
    r"""$\max_{a \in A^*_i} \cos(e(\hat a), e(a))$, $e$ — энкодер ``sentence-transformers``
    (в проде — ``distiluse-base-multilingual-cased-v2``, 512).

    Значение обрезается к $[0, 1]$. 0 при отказе; ``None`` на $G^{\bot}$.
    Совпадает по смыслу с ``semantic_similarity`` прод-репозитория и включена как
    кандидатная метрика, подлежащая валидации.
    """
    raise NotImplementedError("реализация — часть работы")
