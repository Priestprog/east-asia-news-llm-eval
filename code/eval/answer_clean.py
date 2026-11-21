r"""Очистка ответа системы перед метриками по эталону и судьёй; детектор отказа.

``clean_answer`` применяется к $\hat a$ каждой системы перед $\mathrm{EM}$, $\mathrm{F1}$ и судьёй
(docs/metrics.md, §1, п. 7; §3, «Очистка ответа и формы эталона»). Снимаются, по порядку:

1. остатки рассуждений и разметки: блоки ``<think>…</think>``, незакрытый ``<think>…`` (обрыв по
   ``max_tokens``), всё до одиночного ``</think>``, теги ``<answer>``, ``</answer>`` и служебные токены
   ``<|…|>``;
2. пометки «(собственные знания)»;
3. ссылки-номера: ``[N]``, ``[N, M]``, ``[1–3]``, ``[webpage_id]`` (любое число цифр) и ``(N)``, ``(N)(M)``,
   ``(N, M)`` ($N$ — 1–3 цифры; четырёхзначное число в скобках, например год, остаётся);
4. скобочные дубли на языке оригинала сразу после кириллического слова: «Си Цзиньпин (习近平)» →
   «Си Цзиньпин»; содержимое скобок — только иероглифы, кана, хангыль, латиница, цифры, пробелы и
   знаки препинания, хотя бы одна буква (допускается пометка языка: «(кит. 习近平)», «(англ. FCC)»);
5. экранирование ``\%`` → ``%``, лишние пробелы, пробел перед знаком препинания, пустые скобки.

Нормализация эталона ``metrics_reference.normalize`` не меняется: согласие аннотаторов по выборке
воспроизводится прежней функцией.

Детектор отказа (docs/metrics.md, §8):

* **строгий** — текст после очистки совпадает с «Я не знаю» с точностью до регистра, «ё» и пунктуации;
* **мягкий** — не более ``SOFT_MAX_TOKENS`` = 25 токенов после очистки, нет ссылок-номеров, есть один
  из шаблонов ``SOFT_REFUSAL_PATTERNS`` («не знаю», «недостаточно данных/информации», «нет данных»,
  «информации нет», «в предоставленных документах нет / не указано / не упоминается», «документы не содержат»,
  «в контексте отсутствует», «не могу ответить», «ответить невозможно», «не удалось найти информацию»),
  и ответ не начинается с «Да» или «Нет» со знаком препинания («Нет, в документе нет такого положения» —
  ответ «нет», а не отказ).

Основное правило: $\hat a = \bot$, если сработал строгий **или** мягкий детектор (``is_refusal``); оба
флага сохраняются, результаты только со строгим детектором — анализ чувствительности. Пустой текст
отказом не считается: пустой ответ — сбой генерации (``failure = 'empty'``), его учитывает прогон.
"""

from __future__ import annotations

import re
from typing import Iterable

SOFT_MAX_TOKENS = 25
"""Мягкий отказ — ответ не длиннее 25 токенов (docs/metrics.md, §8)."""

STRICT_REFUSAL = "я не знаю"
"""Нормализованная форма канонического отказа «Я не знаю.»."""

# ---------------------------------------------------------------- классы символов (содержимое [...] регулярных выражений)

_CYRILLIC_LETTER = "А-Яа-яЁё"
_LATIN_LETTERS = "A-Za-z\\u00c0-\\u024f\\u1e00-\\u1eff"           # латиница, в том числе пиньинь с тонами
_EAST_ASIAN_LETTERS = (
    "\\u2e80-\\u2fdf\\u3005-\\u3007\\u3040-\\u30ff\\u3100-\\u312f\\u3130-\\u318f\\u31f0-\\u31ff"  # радикалы, кана, бопомофо
    "\\u3400-\\u4dbf\\u4e00-\\u9fff\\uac00-\\ud7af\\uf900-\\ufaff\\U00020000-\\U0002ebef"      # иероглифы, хангыль
    "\\uff21-\\uff3a\\uff41-\\uff5a"                                                  # полноширинная латиница
)
_ORIGINAL_PUNCT = (
    " \\t.,;:'’·/&+\\-–—\\u30fb"                       # пробел, латинская пунктуация, катакана-точка
    "\\u3000-\\u3004\\u3008-\\u3011\\u3014-\\u301f"      # CJK-пунктуация: 、。《》「」【】 и т. п.
    "\\uff06\\uff0c-\\uff0e\\uff10-\\uff1b"              # полноширинные ＆，－．, цифры, ：；
)
_CJK_IDEOGRAPHS = "\\u3400-\\u4dbf\\u4e00-\\u9fff\\uf900-\\ufaff"
_OPEN_ROUND, _CLOSE_ROUND = "(\\uff08", ")\\uff09"                 # обычные и полноширинные скобки
_OPEN_SQUARE, _CLOSE_SQUARE = "\\[\\uff3b\\u3010", "\\]\\uff3d\\u3011"  # [ ［ 【 и ] ］ 】
_LIST_SEP = ",;\\uff0c\\u3001"                                   # , ; ， 、
_HORIZONTAL_SPACE = " \\t\\u00a0\\u2009\\u202f"                    # пробел, табуляция, неразрывный и узкие

# ---------------------------------------------------------------- разметка и рассуждения

_THINK_BLOCK = re.compile(r"<think>.*?</think>", re.S | re.I)
_TAG = re.compile(r"</?(?:think|answer)\s*>", re.I)
_SPECIAL_TOKEN = re.compile(r"<\|[^|<>]{1,40}\|>")

# ---------------------------------------------------------------- ссылки и пометки

SQUARE_CITATION = re.compile(
    rf"[{_OPEN_SQUARE}]\s*\d+(?:\s*(?:[{_LIST_SEP}]|[-–—])\s*\d+)*\s*[{_CLOSE_SQUARE}]")
"""Ссылка в квадратных скобках: ``[1]``, ``[1, 2]``, ``[1–3]``, ``[159311803]``, ``[90819344, 90674260]``."""

ROUND_CITATION = re.compile(rf"[{_OPEN_ROUND}]\s*\d{{1,3}}(?:\s*[{_LIST_SEP}]\s*\d{{1,3}})*\s*[{_CLOSE_ROUND}]")
"""Ссылка в круглых скобках: ``(1)``, ``(12)``, ``(1, 3)``; ``(1)(2)`` — две ссылки подряд."""

_OWN_KNOWLEDGE = re.compile(
    rf"[{_OPEN_ROUND}\[]\s*(?:из\s+|на\s+основе\s+)?собственн\w*\s+знани\w*[^{_CLOSE_ROUND}\]\n]{{0,30}}"
    rf"[{_CLOSE_ROUND}\]]", re.I)
_EMPTY_BRACKETS = re.compile(rf"[{_OPEN_ROUND}]\s*[{_CLOSE_ROUND}]|\[\s*\]")

_ORIGINAL_SCRIPT = re.compile(
    rf"(?<=[{_CYRILLIC_LETTER}])(?P<quote>[»“”\"'’]?)[{_HORIZONTAL_SPACE}]*[{_OPEN_ROUND}][ \t]*"
    r"(?:(?:кит|англ|яп|кор)\.|(?:китайск|английск|японск|корейск)\w*|пиньинь|pinyin)?[ \t]*[:\uff1a]?[ \t]*"
    rf"(?P<body>[0-9{_LATIN_LETTERS}{_EAST_ASIAN_LETTERS}{_ORIGINAL_PUNCT}]+?)[ \t]*[{_CLOSE_ROUND}]",
    re.I,
)
_HAS_LETTER = re.compile(rf"[{_LATIN_LETTERS}{_EAST_ASIAN_LETTERS}]")

# ---------------------------------------------------------------- пробелы

_HSPACE = re.compile(rf"[{_HORIZONTAL_SPACE}]+")
_SPACE_BEFORE_PUNCT = re.compile(r" +([.,;:!?…»”)\]])")

# ---------------------------------------------------------------- отказ

_TOKEN = re.compile(rf"[{_CJK_IDEOGRAPHS}]|[^\W_]+")
_NON_WORD = re.compile(r"[^\w\s]|_")

_SOURCE_NOUN = r"(?:(?:предоставленн|представленн|приведенн)\w* )?(?:источник|документ|материал|фрагмент|контекст|текст)\w*"
_ABOUT_THIS = r"(?:(?:об этом|по (?:этому|данному) вопросу) )?"

SOFT_REFUSAL_PATTERNS: tuple[re.Pattern, ...] = (
    re.compile(r"\bне знаю\b"),
    re.compile(r"\bнедостаточно (?:данных|информации|сведений)\b"),
    re.compile(r"\bнет (?:(?:точных|достоверных|необходимых|достаточных|конкретных) )?(?:данных|информации|сведений)\b"),
    re.compile(rf"\b(?:данных|информации|сведений) {_ABOUT_THIS}нет\b"),
    re.compile(rf"\b(?:данные|информация|сведения) {_ABOUT_THIS}отсутству\w*"),
    re.compile(rf"\bв {_SOURCE_NOUN} (?:нет|отсутству\w*|не (?:содерж|указ|упомина|сообща|приводи|говори)\w*)"),
    re.compile(rf"\b{_SOURCE_NOUN} не содерж\w*"),
    re.compile(r"\b(?:не могу|невозможно) (?:ответить|дать ответ)\b"),
    re.compile(r"\bответить (?:на (?:этот|данный|заданный) вопрос )?(?:невозможно|нельзя|не могу)\b"),
    re.compile(r"\bне удалось найти (?:информаци|данн|сведени|ответ)\w*"),
)
"""Шаблоны мягкого отказа; сопоставляются с текстом в нижнем регистре, «ё» → «е», пробелы схлопнуты
(пунктуация сохраняется, поэтому «Нет, информации…» шаблону «нет информации» не отвечает). Ссылки на документы
(«не указано», «не содержат») считаются отказом только вместе с существительным «источник», «документ»,
«контекст» и т. п.: ответ «нет, не упомянул» (алиас эталона) отказом не считается. Список фиксируется
в ADR-033a; в пилоте 12-11 модели с контекстом отказывались формулировками «В предоставленных документах не
указано, …», «Предоставленные документы не содержат …»."""


_YES_NO_ANSWER = re.compile(r"^[«\"'„“(]?(?:да|нет)[»\"'“”)]?\s*[,.;:!?…—–-]")
"""Ответ начинается с «Да» или «Нет» и знака препинания («Нет, документ не содержит такого положения»): это ответ
по существу, мягким отказом он не считается (судьи и аннотаторы оценивают названный ответ). «Нет данных» —
без знака препинания — остаётся формулой отказа."""


def _strip_markup(text: str) -> str:
    """Шаг 1: блоки рассуждений, незакрытый ``<think>``, всё до одиночного ``</think>``, теги и служебные токены."""
    text = _THINK_BLOCK.sub(" ", text)
    low = text.lower()
    if "<think>" in low:
        text = text[: low.index("<think>")]
        low = text.lower()
    if "</think>" in low:
        text = text[low.rindex("</think>") + len("</think>"):]
    return _SPECIAL_TOKEN.sub(" ", _TAG.sub(" ", text))


def _drop_original_script(match: re.Match) -> str:
    # пробел после снятой вставки не даёт склеить соседние слова; лишний снимет _tidy
    return match.group("quote") + " " if _HAS_LETTER.search(match.group("body")) else match.group(0)


def _tidy(text: str) -> str:
    """Шаг 5: пустые скобки, пробелы (переводы строк сохраняются, не больше одной пустой строки подряд)."""
    text = _EMPTY_BRACKETS.sub(" ", text)
    text = _HSPACE.sub(" ", text)
    text = re.sub(r" *\n *", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return _SPACE_BEFORE_PUNCT.sub(r"\1", text).strip()


def clean_answer(text: str | None) -> str:
    """Ответ системы без ссылок-номеров, пометок «(собственные знания)», скобочных дублей на языке
    оригинала, остатков разметки и лишних пробелов (см. докстринг модуля). ``None`` → ``""``.

    Функция идемпотентна: ``clean_answer(clean_answer(x)) == clean_answer(x)``.
    """
    text = _strip_markup(text or "")
    text = _OWN_KNOWLEDGE.sub(" ", text)
    text = SQUARE_CITATION.sub(" ", text)
    text = ROUND_CITATION.sub(" ", text)
    text = _ORIGINAL_SCRIPT.sub(_drop_original_script, text)
    text = text.replace("\\%", "%")
    return _tidy(text)


def reference_forms(references: Iterable[str]) -> tuple[str, ...]:
    r"""$A^*_i$ для сравнения с очищенным ответом: исходные формы эталона и, следом, их формы после
    ``clean_answer``, если они непусты и отличаются от исходных (без повторов).

    Очищается только ответ системы, поэтому эталон со скобочным дублем («Тугуавань (To Kwa Wan)») без этого
    не совпал бы с ответом, повторившим его дословно: скобка в ответе снята, в эталоне — нет. Нормализация
    ``metrics_reference.normalize`` и сами записи выборки не меняются.
    """
    refs = [r for r in references if r]
    out = list(dict.fromkeys(refs))
    for ref in refs:
        cleaned = clean_answer(ref)
        if cleaned and cleaned != ref and cleaned not in out:
            out.append(cleaned)
    return tuple(out)


def has_citations(text: str | None) -> bool:
    """Есть ли в ответе (вне блока рассуждений) ссылки-номера ``[N]`` или ``(N)``."""
    body = _strip_markup(text or "")
    return bool(SQUARE_CITATION.search(body) or ROUND_CITATION.search(body))


def count_tokens(text: str | None) -> int:
    """Число токенов: последовательности букв и цифр, каждый иероглиф — отдельный токен (своё правило счёта: norm иероглифы не разбивает)."""
    return len(_TOKEN.findall(text or ""))


def _refusal_form(text: str) -> str:
    """Нижний регистр, «ё» → «е», пунктуация удалена, пробелы схлопнуты — для строгого детектора."""
    return " ".join(_NON_WORD.sub(" ", text.lower().replace("ё", "е")).split())


def detect_refusal(text: str | None) -> dict[str, bool]:
    r"""Флаги отказа ``{'strict': bool, 'soft': bool}`` (docs/metrics.md, §8).

    ``strict`` — очищенный текст равен «Я не знаю» с точностью до регистра и пунктуации
    («Я не знаю.», «я не знаю», «Я не знаю. [123456]»). ``soft`` — очищенный текст не длиннее 25 токенов,
    в исходном нет ссылок-номеров, есть шаблон из ``SOFT_REFUSAL_PATTERNS`` и ответ не начинается с «Да» или
    «Нет» со знаком препинания (``_YES_NO_ANSWER``). Строгий отказ без ссылок одновременно и мягкий. Пустой
    текст — оба флага ложны (это сбой, а не отказ).
    """
    cleaned = clean_answer(text)
    if not cleaned:
        return {"strict": False, "soft": False}
    strict = _refusal_form(cleaned) == STRICT_REFUSAL
    lowered = " ".join(cleaned.lower().replace("ё", "е").split())
    soft = (count_tokens(cleaned) <= SOFT_MAX_TOKENS and not has_citations(text)
            and not _YES_NO_ANSWER.match(lowered)
            and any(p.search(lowered) for p in SOFT_REFUSAL_PATTERNS))
    # Длинный ответ, последнее предложение которого — формула отказа («… точной даты в документах нет.
    # Я не знаю.»): модель сама объявляет, что ответа не даёт (ADR-033a, п. 5).
    soft = soft or (not strict and _ends_with_refusal(cleaned))
    return {"strict": strict, "soft": soft}


def _ends_with_refusal(cleaned: str) -> bool:
    """Последнее предложение очищенного ответа — строгая формула «Я не знаю»."""
    parts = [p for p in re.split(r"(?<=[.!?…])\s+", cleaned.strip()) if p.strip()]
    return len(parts) > 1 and _refusal_form(parts[-1]) == STRICT_REFUSAL


def is_refusal(text: str | None) -> bool:
    r"""Основное правило $\hat a = \bot$: строгий или мягкий отказ."""
    flags = detect_refusal(text)
    return flags["strict"] or flags["soft"]
