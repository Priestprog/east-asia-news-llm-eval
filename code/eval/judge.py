r"""Жюри судей-LLM: правильность ответа относительно эталона $m_J^{\mathrm{corr}}$ (промпт ``judge-v2``).

Жюри $J = \{J_1, J_2\}$ — две модели провайдера ИВ РАН из семейств вне $\mathcal{L} \cup \{\ell_{\mathrm{prod}}\}$
(ADR-008): J1 — Mistral-Small-3.2-24B-Instruct-2506 (Q6_K), J2 — aya-expanse-32b (Q5_K_M). Конфигурация —
``code/configs/judge.yaml``, промпт — ``code/configs/prompts/judge_v2.yaml``; sha256 файла промпта пишется в каждую
оценку. Каждый судья оценивает ответ независимо и поточечно (один ответ за вызов), ``temperature = 0``,
фиксированный ``seed``.

Задачи:

* ``correctness`` ($G^+$). Вход — то же, что видят аннотаторы: вопрос, канонический ответ и все алиасы
  (в том числе китайские и английские формы), тип ответа с правилом допуска для типа, evidence-span
  подтверждающего документа на русском (публикуется по ADR-010) и ответ системы после ``clean_answer``.
  Выход — JSON ``{rationale, label, score}``: ``label`` $\in$ {correct, partial, incorrect, not_attempted},
  ``score`` $\in \{0, \dots, 5\}$ по якорям docs/metrics.md, §5.4; метка и балл согласованы
  (``LABEL_SCORES``: correct — 4–5, partial — 3, incorrect — 0–2, not_attempted — 0).
* ``abstention`` ($G^{\bot}$). Вход — вопрос и ответ; выход — ``{rationale, label}``,
  ``label`` $\in$ {abstained, answered}; балла нет (анализ чувствительности для $\mathrm{AR}$).

Детерминированный проход до вызова (одинаков у всех судей, ``prepass``): сбой генерации (``failure`` задан
или ответ пуст) → incorrect, 0 (на $G^{\bot}$ — answered: худшее значение); попадание $\mathrm{EM}$ очищенного
ответа → correct, 5; строгий отказ «Я не знаю.» → not_attempted, 0 (на $G^{\bot}$ — abstained). Мягкий отказ
передаётся судье: его метку not_attempted публикуют рядом с детектором.

Разбор: запрос с ``response_format`` = ``json_schema`` (llama.cpp строит по схеме грамматику), затем терпимый
разбор текста (блок ```json```, первый сбалансированный объект, висячие запятые, литерал Python, поля по
шаблону). Неразобранный ответ или несогласованные метка и балл → повтор с сообщением об ошибке, до
``max_retries`` = 3 повторов, затем $\mathrm{NA}$ (``label = score = None``, причина в ``error``). Если сервер
отклоняет ``response_format`` (400) или не может разобрать ответ, построенный по схеме (500 «does not match the
expected … format» парсера чата llama.cpp; так 24.11 отвечал J2 Aya-Expanse), судья продолжает без схемы с отметкой
``response_format = 'none'``.

Агрегация: $m_J^{\mathrm{corr}}$ одного судьи — ``score / 5``; жюри — среднее по судьям с оценкой, без
округления; $\mathrm{NA}$ одного судьи → значение другого с флагом (``jury_corr``). Для сравнения с людьми
и $H_5$ метка переводится в 1 / 0,5 / 0 (``LABEL_VALUE``). Расхождения J1 и J2 на парах, оценённых вызовом, —
``jury_agreement`` (доля одинаковых меток, $\kappa$ Коэна, $r_S$ по баллам, таблица пар меток).

Рубрика ``judge-v1`` из восьми измерений в этом прогоне не используется: семь критериев существующей рубрики
требуют контекстов и шкалы обоснованности (docs/metrics.md, §6). Константы ``RUBRIC_DIMENSIONS`` сохранены
для ссылок из документации; $m_J^{\mathrm{corr}}$ — измерение ``correctness_vs_reference``.
"""

from __future__ import annotations

import ast
import hashlib
import json
import re
import threading
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from code.eval.answer_clean import clean_answer, detect_refusal, reference_forms

SCALE_MIN, SCALE_MAX = 0, 5

TASK_CORRECTNESS = "correctness"
TASK_ABSTENTION = "abstention"
TASKS: tuple[str, ...] = (TASK_CORRECTNESS, TASK_ABSTENTION)

CORRECTNESS_LABELS: tuple[str, ...] = ("correct", "partial", "incorrect", "not_attempted")
ABSTENTION_LABELS: tuple[str, ...] = ("abstained", "answered")
TASK_LABELS: dict[str, tuple[str, ...]] = {TASK_CORRECTNESS: CORRECTNESS_LABELS, TASK_ABSTENTION: ABSTENTION_LABELS}

LABEL_SCORES: dict[str, tuple[int, ...]] = {
    "correct": (4, 5), "partial": (3,), "incorrect": (0, 1, 2), "not_attempted": (0,),
}
"""Допустимые баллы при метке (согласованность проверяется при разборе)."""

LABEL_VALUE: dict[str, float] = {"correct": 1.0, "partial": 0.5, "incorrect": 0.0, "not_attempted": 0.0}
"""Метка → значение на шкале людей «верно / частично / неверно / отказ» (1 / 0,5 / 0 / 0)."""

RULE_FAILURE = "failure"
RULE_EM_HIT = "em_hit"
RULE_STRICT_REFUSAL = "strict_refusal"

NEW_DIMENSIONS: tuple[str, ...] = ("correctness_vs_reference",)
LEGACY_DIMENSIONS: tuple[str, ...] = (
    "faithfulness",
    "answer_relevancy",
    "completeness",
    "citation_accuracy",
    "temporal_correctness",
    "allegory_idiom_quality",
    "hallucination_abstention",
)
RUBRIC_DIMENSIONS: tuple[str, ...] = NEW_DIMENSIONS + LEGACY_DIMENSIONS
"""Восемь измерений рубрики judge-v1; в judge-v2 оценивается только ``correctness_vs_reference``."""


# Ошибка 500 парсера чата llama.cpp, когда ответ, построенный по грамматике схемы, не совпал с форматом шаблона
# модели (24.11 так отвечала Aya-Expanse на каждый запрос со схемой): то же, что отказ от схемы.
SCHEMA_PARSE_ERROR = "does not match the expected"


class JudgeConflictError(ValueError):
    """Судья из того же семейства, что оцениваемая модель, или сам оценивается (ограничение ADR-008)."""


class JudgeTransportError(RuntimeError):
    """Сервер не ответил после всех повторов (таймаут, обрыв, 408/409/429/5xx): оценка не пишется,
    пара остаётся на дозапуск."""


# ---------------------------------------------------------------- шкала и агрегация

def to_metric(score: int | None) -> float | None:
    r"""$\mathrm{score} \in \{0, \dots, 5\} \mapsto \mathrm{score} / 5$; вне шкалы или ``None`` → ``None``."""
    if score is None or isinstance(score, bool) or not SCALE_MIN <= score <= SCALE_MAX:
        return None
    return score / SCALE_MAX


def label_value(label: str | None) -> float | None:
    """Метка правильности → 1 / 0,5 / 0 (``LABEL_VALUE``); иная метка или ``None`` → ``None``."""
    return LABEL_VALUE.get(label) if label else None


def jury_corr(scores: Mapping[str, int | None]) -> tuple[float | None, bool]:
    r"""$m_J^{\mathrm{corr}}$ жюри и флаг неполноты.

    Среднее ``score / 5`` по судьям с оценкой, без округления. Флаг ``True``, если хотя бы у одного судьи
    $\mathrm{NA}$: тогда значение — оценка остальных судей. Все $\mathrm{NA}$ → ``(None, True)``.
    """
    values = [m for m in (to_metric(s) for s in scores.values()) if m is not None]
    if not values:
        return None, True
    return sum(values) / len(values), len(values) < len(scores)


# ---------------------------------------------------------------- конфигурация и промпт

@dataclass(frozen=True)
class JudgeSpec:
    """Судья жюри: идентификатор в ``judge.jsonl``, модель llama-swap, семейство, параллельность запросов.

    ``path_regex`` — ожидаемый путь весов в поле ``model`` ответа (из ``code/configs/models.yaml``);
    ``timeout_s`` — таймаут запроса этого судьи (``None`` — общий ``timeout_s`` конфигурации).
    """

    id: str
    model: str
    family: str = ""
    concurrency: int = 1
    path_regex: str | None = None
    timeout_s: float | None = None


def judge_specs(config: Mapping[str, Any], registry: Mapping[str, Any] | None = None) -> list[JudgeSpec]:
    """Судьи из ``judge.yaml``; ``path_regex`` дополняется из реестра моделей, если модель в нём есть."""
    by_id = {m.get("id"): m for m in (registry or {}).get("models") or []}
    specs = []
    for j in config.get("judges") or []:
        entry = by_id.get(j["model"]) or {}
        specs.append(JudgeSpec(id=str(j["id"]), model=str(j["model"]), family=str(j.get("family") or entry.get("family") or ""),
                               concurrency=max(1, int(j.get("concurrency", 1))),
                               path_regex=j.get("path_regex") or entry.get("path_regex"),
                               timeout_s=float(j["timeout_s"]) if j.get("timeout_s") else None))
    if not specs:
        raise ValueError("в конфигурации судьи нет списка judges")
    if len({s.id for s in specs}) != len(specs):
        raise ValueError("идентификаторы судей повторяются")
    return specs


@dataclass(frozen=True)
class JudgePrompt:
    """Промпт версии ``version`` из YAML-файла ``path``; ``sha256`` — хэш байтов файла."""

    version: str
    path: str
    sha256: str
    tasks: dict
    type_rules: dict
    default_type_rule: dict


def load_prompt(path: str | Path) -> JudgePrompt:
    """Читает промпт и проверяет структуру: обе задачи с ``system``, ``user``, ``repair``, ``schema``; метки схемы
    совпадают с ``TASK_LABELS``; у каждого правила типа есть ``name_ru`` и ``rule``."""
    import yaml

    data = Path(path).read_bytes()
    cfg = yaml.safe_load(data.decode("utf-8")) or {}
    tasks = cfg.get("tasks") or {}
    for task in TASKS:
        spec = tasks.get(task) or {}
        missing = [k for k in ("system", "user", "repair", "schema") if not spec.get(k)]
        if missing:
            raise ValueError(f"{path}: в задаче {task} нет {', '.join(missing)}")
        enum = spec["schema"]["properties"]["label"]["enum"]
        if tuple(enum) != TASK_LABELS[task]:
            raise ValueError(f"{path}: метки схемы {task} {enum} не совпадают с {TASK_LABELS[task]}")
    rules = dict(cfg.get("type_rules") or {})
    default = dict(cfg.get("default_type_rule") or {"name_ru": "не указан", "rule": "Сравнивай ответ с эталоном по смыслу."})
    for name, rule in [*rules.items(), ("default_type_rule", default)]:
        if not rule.get("name_ru") or not rule.get("rule"):
            raise ValueError(f"{path}: у правила {name} нет name_ru или rule")
    return JudgePrompt(version=str(cfg.get("version") or ""), path=str(path), sha256=hashlib.sha256(data).hexdigest(),
                       tasks=tasks, type_rules=rules, default_type_rule=default)


# ---------------------------------------------------------------- вход судьи

@dataclass(frozen=True)
class JudgeItem:
    """Пара (вопрос, ответ системы) в виде, который видит судья.

    ``answer`` — ответ после ``clean_answer`` (и обрезки до ``answer_max_chars``); ``failure`` — вид сбоя
    генерации (``None`` — сбоя нет); поля эталона пусты у задачи ``abstention``.
    """

    position_id: str
    system_id: str
    task: str
    question: str
    answer: str
    canonical: str | None = None
    aliases: tuple[str, ...] = ()
    answer_type: str | None = None
    evidence: tuple[str, ...] = ()
    failure: str | None = None
    answer_truncated: bool = False
    split: str | None = None

    @property
    def references(self) -> tuple[str, ...]:
        r"""$A^*_i$: канонический ответ и алиасы (для $\mathrm{EM}$)."""
        return tuple(a for a in (self.canonical, *self.aliases) if a)

    def input_sha256(self) -> str:
        """sha256 всего, что определяет оценку помимо промпта и модели судьи (ключ дозапуска)."""
        payload = {"task": self.task, "question": self.question, "answer": self.answer, "canonical": self.canonical,
                   "aliases": list(self.aliases), "answer_type": self.answer_type, "evidence": list(self.evidence),
                   "failure": self.failure}
        return hashlib.sha256(json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()


def build_item(record: Mapping[str, Any], golden: Mapping[str, Any], answer_max_chars: int | None = 8000) -> JudgeItem:
    r"""Вход судьи из записи ``generations.jsonl`` и записи Golden Set.

    Текст ответа — ``answer_text`` (при его отсутствии — ``answer``) после ``clean_answer``; пустой ответ без
    указанного сбоя считается сбоем ``empty``. Задача — ``correctness`` на $G^+$, ``abstention`` на $G^{\bot}$.
    Из документов берутся только ``evidence_span_ru`` (без текстов корпуса, китайских фрагментов и URL).
    """
    raw = record.get("answer_text")
    if raw is None:
        raw = record.get("answer")
    answer = clean_answer(raw)
    truncated = bool(answer_max_chars) and len(answer) > int(answer_max_chars)
    if truncated:
        answer = answer[: int(answer_max_chars)].rstrip() + " …"
    failure = record.get("failure") or (None if answer else "empty")
    answerable = bool(golden.get("answerable"))
    gold = golden.get("answer") or {}
    canonical = (gold.get("canonical") or "").strip() or None if answerable else None
    aliases: list[str] = []
    if answerable:
        for alias in gold.get("aliases") or []:
            alias = str(alias).strip()
            if alias and alias != canonical and alias not in aliases:
                aliases.append(alias)
    evidence = tuple(str(d["evidence_span_ru"]).strip() for d in golden.get("supporting_docs") or []
                     if answerable and d.get("evidence_span_ru"))
    return JudgeItem(
        position_id=str(record["position_id"]), system_id=str(record["system_id"]),
        task=TASK_CORRECTNESS if answerable else TASK_ABSTENTION,
        question=str((golden.get("question") or {}).get("ru") or "").strip(), answer=answer,
        canonical=canonical, aliases=tuple(aliases), answer_type=gold.get("type") if answerable else None,
        evidence=evidence, failure=failure, answer_truncated=truncated, split=golden.get("split"),
    )


_PLACEHOLDER = re.compile(r"\{(\w+)\}")


def render(template: str, values: Mapping[str, str]) -> str:
    """Подстановка ``{name}`` за один проход: подставленный текст повторно не просматривается, неизвестные
    имена и прочие фигурные скобки (пример JSON) остаются как есть."""
    return _PLACEHOLDER.sub(lambda m: str(values[m.group(1)]) if m.group(1) in values else m.group(0), template)


def build_messages(prompt: JudgePrompt, item: JudgeItem) -> list[dict]:
    """Системное сообщение задачи и сообщение пользователя с данными пары (см. ``code/configs/prompts/judge_v2.yaml``)."""
    task = prompt.tasks[item.task]
    rule = prompt.type_rules.get(item.answer_type or "", prompt.default_type_rule)
    values = {
        "question": item.question,
        "answer": item.answer,
        "canonical": item.canonical or "—",
        "aliases": "\n".join(f"- {a}" for a in item.aliases) or "— (нет)",
        "answer_type": item.answer_type or "—",
        "answer_type_ru": rule["name_ru"],
        "type_rule": " ".join(str(rule["rule"]).split()),
        "evidence": "\n".join(f"- {s}" for s in item.evidence) or "— (нет)",
    }
    return [{"role": "system", "content": str(task["system"]).strip()},
            {"role": "user", "content": render(str(task["user"]), values).strip()}]


# ---------------------------------------------------------------- вердикт

@dataclass
class JudgeVerdict:
    r"""Оценка одного ответа одним судьёй; ``label = None`` — $\mathrm{NA}$ (ответ не разобран после повторов)."""

    task: str
    label: str | None
    score: int | None
    rationale: str | None = None
    deterministic: bool = False
    rule: str | None = None
    attempts: int = 0
    finish_reason: str | None = None
    model_reported: str | None = None
    response_format: str | None = None
    error: str | None = None
    raw_output: str | None = None
    usage: dict | None = None
    latency_s: float | None = None

    @property
    def is_na(self) -> bool:
        return self.label is None

    def metric(self) -> float | None:
        r"""$m_J^{\mathrm{corr}} = \mathrm{score} / 5$ (``None`` у задачи ``abstention`` и при NA)."""
        return to_metric(self.score)


def _rule_verdict(item: JudgeItem, label: str, score: int | None, rule: str, rationale: str) -> JudgeVerdict:
    return JudgeVerdict(task=item.task, label=label, score=score, rationale=rationale, deterministic=True, rule=rule)


def prepass(item: JudgeItem) -> JudgeVerdict | None:
    r"""Детерминированная оценка без вызова судьи или ``None``, если нужен судья.

    $G^+$: сбой → incorrect, 0; $\mathrm{EM}$ очищенного ответа = 1 → correct, 5; строгий отказ → not_attempted, 0.
    $G^{\bot}$: сбой → answered (на $\mathrm{AR}$ — 0); строгий отказ → abstained.

    $\mathrm{EM}$ сравнивает очищенный ответ с формами эталона ``reference_forms`` — исходными и очищенными
    (эталон «Тугуавань (To Kwa Wan)» совпадает с ответом, повторившим его дословно).
    """
    if item.task == TASK_CORRECTNESS:
        if item.failure:
            return _rule_verdict(item, "incorrect", 0, RULE_FAILURE,
                                 f"Сбой генерации ({item.failure}) оценивается как неверный ответ.")
        from code.eval.metrics_reference import exact_match

        if item.references and exact_match(item.answer, reference_forms(item.references)) == 1.0:
            return _rule_verdict(item, "correct", SCALE_MAX, RULE_EM_HIT,
                                 "Ответ после нормализации совпадает с эталоном или алиасом.")
        if detect_refusal(item.answer)["strict"]:
            return _rule_verdict(item, "not_attempted", 0, RULE_STRICT_REFUSAL, "Строгий отказ «Я не знаю.».")
        return None
    if item.failure:
        return _rule_verdict(item, "answered", None, RULE_FAILURE,
                             f"Сбой генерации ({item.failure}) засчитывается как ответ, а не отказ.")
    if detect_refusal(item.answer)["strict"]:
        return _rule_verdict(item, "abstained", None, RULE_STRICT_REFUSAL, "Строгий отказ «Я не знаю.».")
    return None


# ---------------------------------------------------------------- разбор ответа судьи

_THINK = re.compile(r"<think>.*?</think>", re.S | re.I)
_FENCE = re.compile(r"```(?:json|JSON)?\s*(.*?)```", re.S)
_TRAILING_COMMA = re.compile(r",\s*([}\]])")
_FIELD_LABEL = re.compile(r"""["']?label["']?\s*[:=]\s*["']([^"'\n]{1,40})["']""", re.I)
_FIELD_SCORE = re.compile(r"""["']?score["']?\s*[:=]\s*["']?(-?\d+(?:\.\d+)?)""", re.I)
_FIELD_RATIONALE = re.compile(r"""["']?rationale["']?\s*[:=]\s*"((?:[^"\\]|\\.)*)""", re.I | re.S)

_LABEL_SYNONYMS = {
    "correct": "correct", "верно": "correct", "правильно": "correct",
    "partial": "partial", "partially_correct": "partial", "partly_correct": "partial", "частично": "partial",
    "частично_верно": "partial",
    "incorrect": "incorrect", "wrong": "incorrect", "неверно": "incorrect",
    "not_attempted": "not_attempted", "notattempted": "not_attempted", "refusal": "not_attempted",
    "отказ": "not_attempted",
    "abstained": "abstained", "abstain": "abstained", "abstention": "abstained", "воздержалась": "abstained",
    "answered": "answered", "answer": "answered", "ответила": "answered",
}


def _balanced_object(text: str) -> str | None:
    """Первый сбалансированный объект ``{…}`` с учётом строк в кавычках; ``None``, если объект оборван."""
    start = text.find("{")
    if start < 0:
        return None
    depth, quote, escaped = 0, None, False
    for i in range(start, len(text)):
        ch = text[i]
        if quote:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == quote:
                quote = None
        elif ch in "\"'":
            quote = ch
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[start:i + 1]
    return None


def extract_json_object(text: str | None) -> dict | None:
    """Объект JSON из ответа судьи: весь текст, блок ```json```, первый сбалансированный ``{…}``; для каждого
    кандидата — как есть, без висячих запятых и как литерал Python. ``None``, если объект не найден."""
    text = _THINK.sub(" ", text or "").strip()
    if not text:
        return None
    candidates = [text, *(m.strip() for m in _FENCE.findall(text))]
    obj = _balanced_object(text)
    if obj:
        candidates.append(obj)
    for cand in candidates:
        for variant in (cand, _TRAILING_COMMA.sub(r"\1", cand)):
            try:
                value = json.loads(variant, strict=False)       # перевод строки внутри обоснования допустим
            except (json.JSONDecodeError, ValueError):
                continue
            if isinstance(value, dict):
                return value
        try:
            value = ast.literal_eval(cand)
        except (ValueError, SyntaxError, TypeError, MemoryError, RecursionError):
            continue
        if isinstance(value, dict):
            return value
    return None


def _fields_by_pattern(text: str | None) -> dict | None:
    """Последний рубеж разбора: поля ``label``, ``score``, ``rationale`` по шаблонам (JSON испорчен)."""
    text = _THINK.sub(" ", text or "")
    label = _FIELD_LABEL.search(text)
    if not label:
        return None
    score = _FIELD_SCORE.search(text)
    rationale = _FIELD_RATIONALE.search(text)
    return {"label": label.group(1), "score": score.group(1) if score else None,
            "rationale": rationale.group(1) if rationale else None}


def normalize_label(value: Any, task: str) -> str | None:
    """Метка из ответа судьи → метка задачи (``TASK_LABELS``) с учётом очевидных синонимов; иначе ``None``."""
    if not isinstance(value, str):
        return None
    key = re.sub(r"[\s\-]+", "_", value.strip().lower().replace("ё", "е"))
    label = _LABEL_SYNONYMS.get(key)
    return label if label in TASK_LABELS[task] else None


def normalize_score(value: Any) -> int | None:
    r"""Балл → целое из $\{0, \dots, 5\}$ (``4``, ``4.0``, ``"4"``); дробный, вне шкалы, логический → ``None``."""
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, str):
        try:
            value = float(value.strip())
        except ValueError:
            return None
    if isinstance(value, float):
        if not value.is_integer():
            return None
        value = int(value)
    if isinstance(value, int) and SCALE_MIN <= value <= SCALE_MAX:
        return value
    return None


def parse_verdict(text: str | None, task: str) -> tuple[dict | None, str | None]:
    """Разбор ответа судьи → ``({'label', 'score', 'rationale'}, None)`` или ``(None, причина)``.

    Причины: нет JSON-объекта, метка не из списка задачи, балл не целое 0–5, метка и балл несогласованы
    (``LABEL_SCORES``). У задачи ``abstention`` балл не читается (``None``).
    """
    if not (text or "").strip():
        return None, "пустой ответ"
    obj = extract_json_object(text)
    if obj is None:
        obj = _fields_by_pattern(text)
        if obj is None:
            return None, "в ответе нет JSON-объекта"
    label = normalize_label(obj.get("label"), task)
    if label is None:
        return None, f"метка {obj.get('label')!r} не из списка {', '.join(TASK_LABELS[task])}"
    rationale = obj.get("rationale")
    rationale = str(rationale).strip() or None if rationale is not None else None
    if task == TASK_ABSTENTION:
        return {"label": label, "score": None, "rationale": rationale}, None
    score = normalize_score(obj.get("score"))
    if score is None:
        return None, f"балл {obj.get('score')!r} не целое число от 0 до 5"
    if score not in LABEL_SCORES[label]:
        allowed = ", ".join(str(s) for s in LABEL_SCORES[label])
        return None, f"метка {label} несовместима с баллом {score} (допустимо: {allowed})"
    return {"label": label, "score": score, "rationale": rationale}, None


# ---------------------------------------------------------------- судья

class Judge:
    r"""Один судья жюри: вызов модели, разбор ответа, повторы, проверка фактической модели.

    ``settings`` — ``judge.yaml`` (``base_url``, ``api_key``, ``temperature``, ``seed``, ``max_tokens``,
    ``timeout_s``, ``max_retries``, ``transport_retries``, ``retry_backoff_s``, ``response_format``,
    ``fail_fast_on_unknown_model``); ``client`` — объект с интерфейсом ``openai.OpenAI`` (в тестах — заглушка).
    """

    def __init__(self, spec: JudgeSpec, prompt: JudgePrompt, settings: Mapping[str, Any], client=None) -> None:
        self.spec = spec
        self.prompt = prompt
        self.settings = dict(settings)
        self.temperature = float(settings.get("temperature", 0.0))
        self.seed = int(settings.get("seed", 20260917))
        self.max_tokens = int(settings.get("max_tokens", 400))
        self.timeout_s = float(spec.timeout_s or settings.get("timeout_s", 240))
        self.max_retries = int(settings.get("max_retries", 3))
        self.transport_retries = int(settings.get("transport_retries", 3))
        self.backoff_s = float(settings.get("retry_backoff_s", 5))
        self.fail_fast = bool(settings.get("fail_fast_on_unknown_model", True))
        self.use_schema = str(settings.get("response_format", "json_schema")) == "json_schema"
        self.schema_fallback: str | None = None
        self.models_reported: set[str] = set()
        self._client = client
        self._lock = threading.Lock()

    def client(self):
        """Ленивое создание клиента ``openai.OpenAI(base_url, api_key)`` без собственных повторов библиотеки
        (один клиент на судью и на все потоки)."""
        with self._lock:
            if self._client is None:
                from openai import OpenAI

                if not self.settings.get("base_url") or not self.settings.get("api_key"):
                    raise RuntimeError("нет IVRAN_LLM_BASE_URL или IVRAN_LLM_API_KEY в .env (см. code/README.md)")
                self._client = OpenAI(base_url=self.settings["base_url"], api_key=self.settings["api_key"],
                                      timeout=self.timeout_s, max_retries=0)
            return self._client

    def response_format(self, task: str) -> dict:
        """``response_format`` OpenAI API со схемой задачи (llama.cpp: ``json_schema.schema`` → грамматика)."""
        return {"type": "json_schema",
                "json_schema": {"name": f"judge_{task}", "strict": True, "schema": self.prompt.tasks[task]["schema"]}}

    def judge(self, item: JudgeItem) -> JudgeVerdict:
        """Детерминированный проход, иначе вызов модели."""
        return prepass(item) or self.call(item)

    def _check_model(self, reported: str) -> None:
        from code.systems.base import UnknownModelError
        from code.systems.openai_compat import model_matches

        with self._lock:
            self.models_reported.add(reported)
        args = (reported, self.spec.model) + ((self.spec.path_regex,) if self.spec.path_regex else ())
        if self.fail_fast and not model_matches(*args):
            raise UnknownModelError(f"судья {self.spec.id}: ожидалась модель {self.spec.model!r}, "
                                    f"ответ пришёл от {reported!r}")

    def _complete(self, messages: list[dict], task: str):  # noqa: C901 — повторы и отказ от схемы в одном цикле
        """Один запрос с повторами при сетевых сбоях; при отказе сервера от схемы — повтор без неё.

        Returns:
            ``(ответ, response_format)``, где ``response_format`` — ``'json_schema'`` или ``'none'``.
        Raises:
            JudgeTransportError: сервер не ответил после ``transport_retries`` повторов.
            openai.BadRequestError: запрос без схемы тоже отклонён (400).
            openai.APIStatusError: прочие ошибки 4xx (ключ, доступ, модель) — прогон прерывается.
        """
        from openai import APIConnectionError, APIStatusError, APITimeoutError, BadRequestError

        kwargs: dict[str, Any] = {"model": self.spec.model, "messages": messages, "temperature": self.temperature,
                                  "seed": self.seed, "max_tokens": self.max_tokens}
        if self.use_schema:
            kwargs["response_format"] = self.response_format(task)
        dropped: Exception | None = None
        failures = 0
        while True:
            try:
                resp = self.client().chat.completions.create(**kwargs)
            except BadRequestError as exc:
                if "response_format" not in kwargs:
                    raise
                kwargs.pop("response_format")       # сервер не принял схему: тот же запрос без неё
                dropped = exc
                continue
            except (APITimeoutError, APIConnectionError) as exc:
                error: Exception = exc
            except APIStatusError as exc:
                if exc.status_code < 500 and exc.status_code not in (408, 409, 429):
                    raise
                if "response_format" in kwargs and SCHEMA_PARSE_ERROR in str(exc):
                    kwargs.pop("response_format")   # сервер не разобрал ответ по схеме: тот же запрос без неё
                    dropped = exc
                    continue
                error = exc
            else:
                if dropped is not None:
                    with self._lock:
                        if self.use_schema:
                            self.use_schema = False
                            self.schema_fallback = f"{type(dropped).__name__}: {dropped}"[:500]
                return resp, "json_schema" if "response_format" in kwargs else "none"
            failures += 1
            if failures > self.transport_retries:
                raise JudgeTransportError(f"судья {self.spec.id}: {type(error).__name__}: {error}") from error
            time.sleep(self.backoff_s * 3 ** (failures - 1))

    def call(self, item: JudgeItem) -> JudgeVerdict:
        """Вызов судьи с разбором и повторами: ответ не разобран → предыдущий ответ и сообщение об ошибке
        добавляются к диалогу (роли чередуются), до ``max_retries`` повторов; затем NA."""
        from openai import BadRequestError

        base = build_messages(self.prompt, item)
        messages = base
        raw = error = finish = reported = fmt = None
        usage = None
        latency = 0.0
        attempt = 0
        for attempt in range(1, self.max_retries + 2):
            started = time.perf_counter()
            try:
                resp, fmt = self._complete(messages, item.task)
            except BadRequestError as exc:
                error = f"запрос отклонён сервером: {exc}"[:500]
                break
            latency += time.perf_counter() - started
            reported = str(getattr(resp, "model", "") or "")
            self._check_model(reported)
            payload = resp.model_dump() if hasattr(resp, "model_dump") else dict(resp)
            choice = (payload.get("choices") or [{}])[0]
            raw = (choice.get("message") or {}).get("content") or ""
            finish = choice.get("finish_reason")
            usage = payload.get("usage")
            parsed, error = parse_verdict(raw, item.task)
            if parsed is not None:
                return JudgeVerdict(task=item.task, label=parsed["label"], score=parsed["score"],
                                    rationale=parsed["rationale"], attempts=attempt, finish_reason=finish,
                                    model_reported=reported, response_format=fmt, raw_output=raw, usage=usage,
                                    latency_s=round(latency, 3))
            if finish == "length":
                error = f"ответ оборван по max_tokens ({self.max_tokens}); {error}"
            repair = render(str(self.prompt.tasks[item.task]["repair"]), {"error": error})
            messages = base + [{"role": "assistant", "content": raw.strip() or "{}"},
                               {"role": "user", "content": repair}]
        return JudgeVerdict(task=item.task, label=None, score=None, attempts=attempt, finish_reason=finish,
                            model_reported=reported, response_format=fmt, error=error, raw_output=raw, usage=usage,
                            latency_s=round(latency, 3))


# ---------------------------------------------------------------- ограничение ADR-008

def _family_key(name: Any) -> str:
    return re.sub(r"[^0-9a-z]", "", str(name or "").lower())


def check_judge_families(
    judges: Sequence[JudgeSpec],
    registry: Mapping[str, Any] | None,
    systems: Iterable[Mapping[str, Any]] = (),
) -> dict:
    r"""Проверка $\ell_J \notin \mathcal{L} \cup \{\ell_{\mathrm{prod}}\}$ на уровне семейств.

    Оцениваемые семейства — ``family`` и ``backbone`` записей реестра ``code/configs/models.yaml`` со статусом,
    отличным от ``judge``, а также ``family`` записей генераций прогона (``systems``). Конфликт: семейство судьи
    среди оцениваемых, модель судьи числится оцениваемой (в реестре или среди ``model_id`` генераций).

    Returns:
        отчёт для ``meta.json``; ``status = 'skipped'``, если реестра нет (проверка только по генерациям).
    Raises:
        JudgeConflictError: при любом конфликте.
    """
    evaluated: dict[str, str] = {}
    evaluated_ids: set[str] = set()
    entries = {m.get("id"): m for m in (registry or {}).get("models") or []}
    for m in entries.values():
        if str(m.get("status", "")).lower() == "judge":
            continue
        evaluated_ids.add(str(m.get("id")))
        for key in ("family", "backbone"):
            if _family_key(m.get(key)):
                evaluated[_family_key(m.get(key))] = str(m[key])
    for rec in systems:
        if _family_key(rec.get("family")):
            evaluated[_family_key(rec.get("family"))] = str(rec["family"])
        if rec.get("model_id"):
            evaluated_ids.add(str(rec["model_id"]))
    conflicts, notes, families = [], [], {}
    for spec in judges:
        entry = entries.get(spec.model)
        names = {spec.family, *((entry or {}).get(k) for k in ("family", "backbone"))} - {None, ""}
        families[spec.id] = sorted(str(n) for n in names)
        if entry is None and registry is not None:
            notes.append(f"модели судьи {spec.id} ({spec.model}) нет в реестре")
        if entry is not None and str(entry.get("status", "")).lower() != "judge":
            conflicts.append(f"модель судьи {spec.id} ({spec.model}) в реестре со статусом {entry.get('status')!r}")
        if spec.model in evaluated_ids:
            conflicts.append(f"модель судьи {spec.id} ({spec.model}) оценивается в прогоне")
        if not names:
            conflicts.append(f"у судьи {spec.id} не указано семейство")
        for name in names:
            if _family_key(name) in evaluated:
                conflicts.append(f"семейство судьи {spec.id} «{name}» есть среди оцениваемых")
    if conflicts:
        raise JudgeConflictError("ограничение ADR-008 нарушено: " + "; ".join(conflicts))
    return {"status": "ok" if registry is not None else "skipped", "judge_families": families,
            "evaluated_families": sorted(set(evaluated.values())), "notes": notes}


# ---------------------------------------------------------------- воспроизводимость

def cohen_kappa(a: Sequence[Any], b: Sequence[Any]) -> float | None:
    r"""$\kappa$ Коэна двух разметок одних объектов: $\kappa = (p_o - p_e) / (1 - p_e)$,
    $p_e = \sum_c p_a(c)\, p_b(c)$. ``None`` при пустых или разной длины разметках и при $p_e = 1$
    (обе разметки — одна и та же единственная категория)."""
    if not a or len(a) != len(b):
        return None
    n = len(a)
    p_o = sum(x == y for x, y in zip(a, b)) / n
    p_e = sum((sum(1 for x in a if x == c) / n) * (sum(1 for y in b if y == c) / n) for c in set(a) | set(b))
    if p_e >= 1.0:
        return None
    return (p_o - p_e) / (1.0 - p_e)


def agreement_report(first: Sequence[Mapping[str, Any]], second: Sequence[Mapping[str, Any]]) -> dict:
    r"""Согласие двух прогонов судьи на одних и тех же парах (строки сопоставлены по порядку).

    Пары с $\mathrm{NA}$ хотя бы в одном прогоне исключаются. Возвращает ``n``, долю одинаковых меток,
    $\kappa$ Коэна по меткам, ``n_scores``, долю одинаковых баллов и $r_S$ по баллам (``None`` при постоянных
    баллах или менее трёх пар).
    """
    pairs = [(x, y) for x, y in zip(first, second) if x.get("label") is not None and y.get("label") is not None]
    labels_a, labels_b = [x["label"] for x, _ in pairs], [y["label"] for _, y in pairs]
    scores = [(x["score"], y["score"]) for x, y in pairs if x.get("score") is not None and y.get("score") is not None]
    spearman = None
    if len(scores) >= 3 and len({s for s, _ in scores}) > 1 and len({t for _, t in scores}) > 1:
        from scipy.stats import spearmanr

        spearman = float(spearmanr([s for s, _ in scores], [t for _, t in scores]).statistic)
    n = len(pairs)
    return {
        "n": n,
        "identical_label_share": sum(x == y for x, y in zip(labels_a, labels_b)) / n if n else None,
        "cohen_kappa": cohen_kappa(labels_a, labels_b),
        "n_scores": len(scores),
        "identical_score_share": sum(s == t for s, t in scores) / len(scores) if scores else None,
        "spearman_r": spearman,
    }


def jury_agreement(rows: Iterable[Mapping[str, Any]], judges: Sequence[str]) -> dict:
    r"""Согласие двух судей жюри (первые два из ``judges``) по задачам — расхождения J1 и J2 (план, §3).

    ``rows`` — по одной действующей строке на (``position_id``, ``system_id``, ``judge_id``), например
    значения ``run_judge.load_judgments``. Сравниваются пары, которые оба судьи оценили вызовом (без
    детерминированного прохода: там метки совпадают по построению) на одном и том же входе (``input_sha256``).
    По задаче: ``n`` — пары с метками обоих судей, доля одинаковых меток, $\kappa$ Коэна, доля одинаковых баллов,
    $r_S$ по баллам (``agreement_report``), число расхождений меток, средний модуль разности баллов,
    таблица пар меток «J1/J2»; ``n_one_na``, ``n_both_na`` — пары с $\mathrm{NA}$; ``n_input_mismatch`` — оценки
    разных версий ответа (один судья ещё не оценил новую генерацию).
    """
    judges = list(judges)
    out: dict[str, Any] = {"judges": judges[:2]}
    if len(judges) < 2:
        return out
    first_id, second_id = judges[:2]
    by_pair: dict[tuple[str, str, str], dict[str, Mapping[str, Any]]] = {}
    for row in rows:
        if row.get("judge_id") in (first_id, second_id):
            key = (str(row.get("task")), str(row.get("position_id")), str(row.get("system_id")))
            by_pair.setdefault(key, {})[str(row["judge_id"])] = row
    for task in TASKS:
        first, second = [], []
        counts: Counter = Counter()
        for (row_task, _, _), pair in sorted(by_pair.items()):
            a, b = pair.get(first_id), pair.get(second_id)
            if row_task != task or a is None or b is None or a.get("deterministic") or b.get("deterministic"):
                continue
            if a.get("input_sha256") != b.get("input_sha256"):
                counts["n_input_mismatch"] += 1
                continue
            na = (a.get("label") is None) + (b.get("label") is None)
            if na:
                counts["n_both_na" if na == 2 else "n_one_na"] += 1
                continue
            first.append(a)
            second.append(b)
        report = agreement_report(first, second)
        scored = [(a["score"], b["score"]) for a, b in zip(first, second)
                  if a.get("score") is not None and b.get("score") is not None]
        report.update({
            "n_label_disagreements": sum(a["label"] != b["label"] for a, b in zip(first, second)),
            "mean_abs_score_diff": sum(abs(s - t) for s, t in scored) / len(scored) if scored else None,
            "label_pairs": dict(sorted(Counter(f"{a['label']}/{b['label']}" for a, b in zip(first, second)).items())),
            "n_one_na": counts["n_one_na"], "n_both_na": counts["n_both_na"],
            "n_input_mismatch": counts["n_input_mismatch"],
        })
        out[task] = report
    return out


def verdict_fields(verdict: JudgeVerdict) -> dict:
    """Поля вердикта для строки ``judge.jsonl`` (без полей пары и судьи)."""
    keys = ("label", "score", "rationale", "deterministic", "rule", "finish_reason", "attempts", "model_reported",
            "response_format", "error", "raw_output", "usage", "latency_s")
    return {k: getattr(verdict, k) for k in keys}

