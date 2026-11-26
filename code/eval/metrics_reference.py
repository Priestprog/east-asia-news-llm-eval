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

import os
import re
from functools import lru_cache
from typing import Sequence

# Стоп-слова по леммам (docs/metrics.md, §3, п. 6; список пуст): предлоги, союзы, частицы; отрицательные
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


BERTSCORE_MODEL = "xlm-roberta-large"
"""Энкодер BERTScore (docs/metrics.md, §5.3): мультиязычный, не энкодер ретривера; слой — по умолчанию ``bert_score``."""


def bertscore_device() -> str:
    """Устройство для энкодера BERTScore: ``BERTSCORE_DEVICE`` из окружения, иначе CUDA, затем MPS, иначе CPU."""
    import torch

    if os.environ.get("BERTSCORE_DEVICE"):
        return os.environ["BERTSCORE_DEVICE"]
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def bertscore_hash(model_type: str = BERTSCORE_MODEL) -> str:
    """Хеш настроек ``bert_score`` (энкодер, слой, без idf, без перемасштабирования, версии библиотек) без загрузки весов."""
    from bert_score.utils import get_hash, model2layers

    return get_hash(model_type, model2layers[model_type], False, False, False, False)


def make_bertscorer(model_type: str = BERTSCORE_MODEL, batch_size: int = 32, device: str | None = None):
    """``bert_score.BERTScorer`` по docs/metrics.md, §5.3: слой по умолчанию, без idf и без перемасштабирования.
    ``BERTSCORE_BATCH_SIZE`` в окружении заменяет размер пакета (на значения F1 он не влияет; меньший пакет —
    меньше памяти на длинных ответах), устройство — ``bertscore_device``."""
    from bert_score import BERTScorer

    batch_size = int(os.environ.get("BERTSCORE_BATCH_SIZE") or batch_size)
    return BERTScorer(model_type=model_type, idf=False, rescale_with_baseline=False, batch_size=batch_size,
                      device=device or bertscore_device())


def bertscore_pair_key(scorer_hash: str, candidate: str, reference: str) -> str:
    """Ключ кэша пары (ответ, алиас): sha256 от хеша настроек и обоих текстов."""
    import hashlib

    return hashlib.sha256("\x1f".join((scorer_hash, candidate, reference)).encode("utf-8")).hexdigest()


def bertscore_f1(
    answers: Sequence[str | None],
    aliases: Sequence[Sequence[str]],
    model_type: str = BERTSCORE_MODEL,
    batch_size: int = 32,
    scorer=None,
    cache: dict[str, float] | None = None,
    chunk_size: int = 256,
    on_chunk=None,
) -> list[float | None]:
    r"""BERTScore-F1 (Zhang et al., 2020) по паре (ответ, алиас), максимум по алиасам; батчевая версия.

    Энкодер ``xlm-roberta-large`` со слоем по умолчанию ``bert_score``, без idf-взвешивания и без
    перемасштабирования по базовой линии; отрицательные значения обрезаются до 0 (docs/metrics.md, §5.3).
    Ответ длиннее 510 токенов энкодера усекается библиотекой. Ответ ``None`` (отказ или сбой — решает
    вызывающий код) или пустой — 0; пустой список алиасов ($G^{\bot}$) — ``None``.

    ``scorer`` — объект с атрибутом ``hash`` и методом ``score(cands, refs) -> (P, R, F)``, как у
    ``bert_score.BERTScorer``; по умолчанию создаётся, только если в ``cache`` нет хотя бы одной пары.
    ``cache`` — словарь «``bertscore_pair_key`` → F1 пары»; новые пары в него дописываются.
    Новые пары считаются частями по ``chunk_size``: ``bert_score`` держит в памяти вложения всех предложений
    одного вызова, а на машине с 8 ГБ памяти полный набор пар не помещается. После каждой части вызывается
    ``on_chunk(new, done, total)`` (``new`` — значения пар этой части), чтобы вызывающий код сохранял кэш по ходу;
    на значения F1 разбиение не влияет.
    """
    cache = {} if cache is None else cache
    scorer_hash: str | None = None
    out: list[float | None] = []
    item_keys: list[list[str]] = []
    todo: dict[str, tuple[str, str]] = {}
    for answer, refs in zip(answers, aliases, strict=True):
        refs = [str(a) for a in (refs or []) if str(a).strip()]
        if not refs:
            out.append(None)
            item_keys.append([])
            continue
        if answer is None or not str(answer).strip():
            out.append(0.0)
            item_keys.append([])
            continue
        if scorer_hash is None:
            scorer_hash = scorer.hash if scorer is not None else bertscore_hash(model_type)
        keys = [bertscore_pair_key(scorer_hash, str(answer), ref) for ref in refs]
        for key, ref in zip(keys, refs):
            if key not in cache:
                todo.setdefault(key, (str(answer), ref))
        out.append(None)
        item_keys.append(keys)
    if todo:
        scorer = scorer if scorer is not None else make_bertscorer(model_type, batch_size)
        keys = list(todo)
        step = max(1, int(chunk_size))
        for start in range(0, len(keys), step):
            part = keys[start:start + step]
            _, _, f1 = scorer.score([todo[k][0] for k in part], [todo[k][1] for k in part])
            values = f1.tolist() if hasattr(f1, "tolist") else list(f1)
            new = {k: float(v) for k, v in zip(part, values, strict=True)}
            cache.update(new)
            if on_chunk is not None:
                on_chunk(new, start + len(part), len(keys))
    for i, keys in enumerate(item_keys):
        if keys:
            out[i] = min(1.0, max(0.0, max(cache[k] for k in keys)))
    return out


def cosine_similarity(answer: str | None, aliases: Sequence[str], encoder) -> float | None:
    r"""$\max_{a \in A^*_i} \cos(e(\hat a), e(a))$, $e$ — энкодер ``sentence-transformers``
    (в проде — ``distiluse-base-multilingual-cased-v2``, 512).

    Значение обрезается к $[0, 1]$. 0 при отказе; ``None`` на $G^{\bot}$.
    Совпадает по смыслу с ``semantic_similarity`` прод-репозитория и включена как
    кандидатная метрика, подлежащая валидации.
    """
    raise NotImplementedError("реализация — часть работы")
