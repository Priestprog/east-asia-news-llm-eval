r"""Человеческая валидация ответов систем на Яндекс Заданиях: страницы заданий, ослепление, импорт оценок.

Подвыборка $G_h$ — 100 вопросов $G^+$ test-разбиения (``results/subsets/gh-v1.jsonl``, волна 1 — 60 вопросов,
волна 2 — 40), системы $\mathcal{H}_h$ — ``systems`` в ``code/configs/human_validation.yaml``: Sumi без поиска
($f_{\mathrm{prod}}$), $f_\rho$ и $f_0$ генератора Sumi и $f_0$ модели другого семейства. Исполнитель ставит
каждому ответу одну из меток «верно», «частично», «неверно», «отказ»; балл $h^{(r)}_{i,f}$ — 1, 0.5, 0, 0.

Экспорт (``export``):

* одна страница на вопрос $q_i \in G_h$: вопрос, канонический ответ и его варианты (алиасы, в том числе китайская
  и английская записи), тип ответа, фрагмент-подтверждение на русском и до четырёх ответов систем под метками
  A–D в перемешанном с фиксированным зерном порядке; система не указывается;
* ответ показывается после ``clean_answer`` (``code.eval.answer_clean``): без ссылок-номеров, служебных тегов и
  скобок с оригинальной записью;
* строгий отказ «Я не знаю.» исполнителю не показывается и получает метку «отказ» автоматически; сбой генерации
  (``failure``) и пустой ответ — метку ``auto_labels.failure``; такие пары пишутся в ``auto_labels.csv``;
* контрольные страницы, около 10 % от основных в каждой волне, — вопросы $G^+$ test-разбиения вне $G_h$
  с ответом из одного факта: эталон дословно → «верно», алиас или другая транслитерация → «верно», «Я не знаю.» →
  «отказ», ответ другого вопроса → «неверно»; контрольные и основные страницы перемешаны, номера страниц
  (``w1-001``…) назначаются после перемешивания и ничего не раскрывают;
* выход в ``data/human_validation/`` (открытые): ``items_public.jsonl`` — по строке на вопрос $G_h$ (показанные,
  автоматически размеченные и отсутствующие системы, без текстов и без соответствия меток A–D системам),
  ``auto_labels.csv``, ``export_manifest.json`` (sha256 входов, число страниц); в
  ``data/_private/human_validation/`` (закрытые): ``tasks_wave{1,2}.tsv`` (заголовки ``INPUT:<поле>``, переносы
  строк заменены пробелами), ``tasks_wave{1,2}.json`` (``[{"input_values": {...}}]``, переносы строк сохранены —
  основной формат загрузки), ``blinding.csv`` (страница, метка A–D, система или тип контроля, ожидаемая метка,
  sha256 текста ячейки) и ``project_spec.json`` (поля входа и выхода проекта);
* повторный экспорт не перезаписывает ``blinding.csv``, если меняет уже записанные страницы (новый ответ пары,
  другой порядок прогонов): загруженные задания разошлись бы с картой ослепления (``--force`` — до загрузки).

Импорт (``import``): выгрузки платформы той же структуры, что ``data/_private/yatasks/*.json`` (задания со
статусом ``ACCEPTED``; ``tasks[i].input_values`` и ``solutions[i].output_values`` с полями ``label_A``…``label_D``
и ``comment``) или в плоском формате платформы (``inputValues``, ``outputValues``, ``workerId``, время
в миллисекундах; ``code.annotation.yatasks.normalize_assignment``) → ``ratings.csv`` со столбцами ``position_id, system_id, rater, label, score, comment_present``.
Исполнители обезличиваются как в ``code.annotation.yatasks``: H1…Hn в порядке первого взятого задания;
идентификаторы платформы в файлы не попадают. Фильтр исполнителей заморожен в конфигурации: доля верных меток на
контрольных страницах ниже ``filter.min_control_accuracy`` (0.75) — исполнитель исключается; меньше
``filter.min_control_labels`` контрольных меток — «не проверен» (по умолчанию остаётся). Метки исключённых —
``ratings_excluded.csv``, сводка по исполнителям — ``raters.csv``, отчёт — ``import_report.json``; комментарии
и ответы на контрольных страницах — только в закрытом каталоге.

Запуск: ``python -m code.eval.human_validation export --runs <run_id> …`` и
``python -m code.eval.human_validation import`` (цели ``make hv-export``, ``make hv-import``).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
import re
import statistics
from collections import Counter, defaultdict
from pathlib import Path
from typing import Callable, Mapping, Sequence

from code import REPO_ROOT, load_config

CONFIG = "code/configs/human_validation.yaml"
SEED = 20260917

LABELS = ("верно", "частично", "неверно", "отказ")
SCORE = {"верно": 1.0, "частично": 0.5, "неверно": 0.0, "отказ": 0.0}
SLOTS = ("A", "B", "C", "D")

# Значения меток в выгрузке → метка шкалы (шаблон может хранить английские коды)
LABEL_ALIASES = {
    "верно": "верно", "correct": "верно",
    "частично": "частично", "partial": "частично",
    "неверно": "неверно", "incorrect": "неверно", "wrong": "неверно",
    "отказ": "отказ", "refusal": "отказ", "not_attempted": "отказ",
}

# Тип ответа (answer.type в golden_set.jsonl) → подпись для исполнителя
ANSWER_TYPE_RU = {
    "date": "дата",
    "location": "место",
    "list": "список",
    "boolean": "да или нет",
    "person": "человек",
    "short_text": "короткий ответ своими словами",
    "organization": "организация",
    "quantity": "величина с единицами измерения",
    "entity": "название",
    "number": "число",
    "percentage": "процент",
}

# Контрольные ответы: тип → ожидаемая метка; идентификатор «системы» в blinding.csv — control:<тип>
CONTROL_EXPECTED = {"reference": "верно", "alias": "верно", "refusal": "отказ", "other": "неверно"}
# Типы ответа контрольных вопросов (один факт); список, «да/нет» и пересказ дают спорные контроли
SINGLE_FACT_TYPES = frozenset({"person", "location", "organization", "entity", "date", "number", "quantity",
                               "percentage"})

INPUT_FIELDS = ("page_id", "question", "reference", "reference_variants", "answer_type", "evidence", "n_answers",
                *(f"answer_{s}" for s in SLOTS))
BLINDING_FIELDS = ("page_id", "wave", "kind", "position_id", "id", "slot", "system_id", "expected_label",
                   "text_sha256")
RATING_FIELDS = ("position_id", "system_id", "rater", "label", "score", "comment_present")
AUTO_FIELDS = ("position_id", "system_id", "label", "score", "rule")
RATER_FIELDS = ("rater", "status", "pages", "main_labels", "control_labels", "control_correct", "control_accuracy",
                "median_minutes_per_page")

_CYRILLIC = re.compile(r"[А-Яа-яЁё]")
_LATIN = re.compile(r"[A-Za-z]")
_CJK = re.compile(r"[㐀-鿿豈-﫿]")
_LINEBREAKS = re.compile(r"\s*[\r\n]+\s*")

Cleaner = Callable[[str], str]
RefusalDetector = Callable[[str], Mapping[str, bool]]


# --- служебное ----------------------------------------------------------------------------------

def _rng(seed: int, *keys: object) -> random.Random:
    """Генератор с зерном из ``seed`` и ключей (строковое зерно хешируется sha512 — не зависит от PYTHONHASHSEED)."""
    return random.Random("|".join([str(seed), *map(str, keys)]))


def _norm(text: str) -> str:
    from code.eval.metrics_reference import normalize

    return normalize(text)


def _contains(haystack: str, needle: str) -> bool:
    """Вхождение нормализованной строки целыми словами."""
    return bool(needle) and f" {needle} " in f" {haystack} "


def text_sha256(text: object) -> str:
    """sha256 текста ответа с пробелами, схлопнутыми в один (TSV заменяет переводы строк пробелами, поэтому
    загрузка из TSV и из JSON даёт один и тот же хэш)."""
    return hashlib.sha256(" ".join(str(text or "").split()).encode("utf-8")).hexdigest()


def sha256_of(path: Path) -> str | None:
    if not path.exists():
        return None
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def write_jsonl(rows: Sequence[dict], path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    return path


def write_csv(rows: Sequence[Mapping], fields: Sequence[str], path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(fields), extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    return path


def _rater_number(rater: str) -> int:
    return int(rater[1:]) if rater[1:].isdigit() else 0


def _round_half_up(x: float) -> int:
    return int(math.floor(x + 0.5))


# --- входные данные -----------------------------------------------------------------------------

def load_golden(golden_path: Path, positions_path: Path) -> dict[str, dict]:
    """Записи выборки по ``position_id`` (связь ``id`` ↔ ``position_id`` — ``positions.jsonl``)."""
    position_of = {r["id"]: r["position_id"] for r in read_jsonl(positions_path)}
    out = {}
    for rec in read_jsonl(golden_path):
        pid = position_of.get(rec["id"])
        if pid is None:
            raise ValueError(f"{rec['id']}: нет в {positions_path}")
        out[pid] = {**rec, "position_id": pid}
    return out


def load_generations(paths: Sequence[Path], systems: Sequence[str],
                     positions: set[str]) -> tuple[dict[tuple[str, str], dict], int]:
    """Ответы систем ``systems`` на позиции ``positions`` из ``generations.jsonl`` прогонов.

    Ключ — ``(position_id, system_id)``; при повторе пары действует последняя запись (журнал дописывается),
    второе значение — число вытесненных записей."""
    wanted = set(systems)
    out: dict[tuple[str, str], dict] = {}
    superseded = 0
    for path in paths:
        for rec in read_jsonl(path):
            key = (rec.get("position_id") or rec.get("question_id"), rec.get("system_id"))
            if key[1] not in wanted or key[0] not in positions:
                continue
            superseded += key in out
            out[key] = rec
    return out, superseded


def resolve_systems(systems: Sequence[str], fallback: Mapping[str, str],
                    generations: Mapping[tuple[str, str], dict]) -> tuple[list[str], dict[str, str]]:
    """Замена системы без единого ответа на $G_h$ запасной (``fallback_systems``);
    второе значение — сделанные замены."""
    present = {s for _, s in generations}
    out, used = [], {}
    for s in systems:
        alt = fallback.get(s)
        if s not in present and alt and alt in present:
            out.append(alt)
            used[s] = alt
        else:
            out.append(s)
    if len(set(out)) != len(out):
        raise ValueError(f"системы повторяются после замены: {out}")
    if len(out) > len(SLOTS):
        raise ValueError(f"на странице не более {len(SLOTS)} ответов, систем {len(out)}")
    return out, used


def default_cleaner() -> Cleaner:
    from code.eval.answer_clean import clean_answer

    return clean_answer


def default_refusal_detector() -> RefusalDetector:
    from code.eval.answer_clean import detect_refusal

    return detect_refusal


# --- страница вопроса ---------------------------------------------------------------------------

def page_view(record: dict, max_spans: int = 2) -> dict:
    """Что исполнитель видит о вопросе: вопрос, эталон, его варианты, тип ответа, фрагмент-подтверждение."""
    answer = record.get("answer") or {}
    canonical = answer.get("canonical") or ""
    seen, variants = {_norm(canonical)}, []
    for alias in answer.get("aliases") or []:
        key = _norm(alias)
        if alias and key and key not in seen:
            seen.add(key)
            variants.append(alias.strip())
    spans: list[str] = []
    for doc in record.get("supporting_docs") or []:
        span = (doc.get("evidence_span_ru") or "").strip()
        if span and span not in spans:
            spans.append(span)
    return {
        "question": record["question"]["ru"],
        "reference": canonical,
        "reference_variants": " | ".join(variants),
        "answer_type": ANSWER_TYPE_RU.get(answer.get("type"), answer.get("type") or ""),
        "evidence": "\n".join(spans[:max_spans]),
    }


def classify_answer(gen: dict | None, cleaner: Cleaner, detector: RefusalDetector,
                    auto_labels: Mapping[str, str]) -> dict:
    """Пара (вопрос, система) → ``{"status": shown | auto | missing, "text" | "label", "rule"}``.

    Сбой генерации и пустой ответ — автоматическая метка ``auto_labels["failure"]``; строгий отказ после очистки —
    ``auto_labels["strict_refusal"]``; остальное показывается исполнителю (мягкий отказ — тоже)."""
    if gen is None:
        return {"status": "missing"}
    if gen.get("failure"):
        return {"status": "auto", "label": auto_labels["failure"], "rule": f"failure:{gen['failure']}"}
    raw = gen.get("answer_text")
    if raw is None:
        raw = gen.get("answer") or ""
    text = (cleaner(raw) or "").strip()
    if not text:
        return {"status": "auto", "label": auto_labels["failure"], "rule": "failure:empty"}
    if detector(text).get("strict"):
        return {"status": "auto", "label": auto_labels["strict_refusal"], "rule": "strict_refusal"}
    return {"status": "shown", "text": text}


def build_main_pages(gh: Sequence[dict], golden: Mapping[str, dict],
                     generations: Mapping[tuple[str, str], dict], systems: Sequence[str], *,
                     cleaner: Cleaner, detector: RefusalDetector, auto_labels: Mapping[str, str],
                     seed: int = SEED, max_spans: int = 2) -> tuple[list[dict], list[dict], list[dict]]:
    """Страницы вопросов $G_h$, строки ``items_public.jsonl`` и автоматические метки.

    Порядок ответов на странице — перемешивание отсортированных идентификаторов систем генератором
    ``_rng(seed, "answers", position_id)``; метки A–D — по порядку после перемешивания."""
    pages, public, auto_rows = [], [], []
    for row in sorted(gh, key=lambda r: r["position_id"]):
        pid = row["position_id"]
        record = golden.get(pid)
        if record is None or not record.get("answerable"):
            raise ValueError(f"{pid}: нет среди вопросов G+ выборки")
        shown, entries = [], []
        for system_id in systems:
            c = classify_answer(generations.get((pid, system_id)), cleaner, detector, auto_labels)
            entries.append({"system_id": system_id, "status": c["status"], "label": c.get("label"),
                            "rule": c.get("rule")})
            if c["status"] == "shown":
                shown.append((system_id, c["text"]))
            elif c["status"] == "auto":
                auto_rows.append({"position_id": pid, "system_id": system_id, "label": c["label"],
                                  "score": f"{SCORE[c['label']]:g}", "rule": c["rule"]})
        order = sorted(shown)
        _rng(seed, "answers", pid).shuffle(order)
        answers = [{"slot": SLOTS[k], "system_id": s, "text": t, "expected": ""} for k, (s, t) in enumerate(order)]
        public.append({"position_id": pid, "id": record["id"], "wave": int(row["gh_wave"]),
                       "question_type": record.get("question_type"), "region": row.get("region"),
                       "answer_type": (record.get("answer") or {}).get("type"), "n_shown": len(answers),
                       "systems": entries})
        if answers:
            pages.append({"wave": int(row["gh_wave"]), "kind": "main", "position_id": pid, "id": record["id"],
                          "view": page_view(record, max_spans), "answers": answers})
    return pages, public, auto_rows


# --- контрольные страницы -----------------------------------------------------------------------

def control_pool(golden: Mapping[str, dict], exclude: set[str]) -> list[dict]:
    """Вопросы $G^+$ test-разбиения вне $G_h$ с известным ответом."""
    return [r for pid, r in sorted(golden.items())
            if r.get("split") == "test" and r.get("answerable") and pid not in exclude
            and (r.get("answer") or {}).get("canonical")]


def alias_variant(record: dict) -> str | None:
    """Вариант эталона для контроля «другая запись → верно»: алиас, отличный от канонического ответа.

    Предпочтение: кириллица, не входящая в канонический ответ целыми словами (другая транслитерация или формат
    числа), затем любая кириллица, затем латиница, затем остальное; при равенстве — порядок алиасов в записи."""
    answer = record["answer"]
    canonical = _norm(answer["canonical"])
    best: tuple[int, int, str] | None = None
    for k, alias in enumerate(answer.get("aliases") or []):
        key = _norm(alias)
        if not key or key == canonical:
            continue
        cyrillic = bool(_CYRILLIC.search(alias))
        nested = _contains(canonical, key) or _contains(key, canonical)
        latin = bool(_LATIN.search(alias)) and not _CJK.search(alias)
        rank = 0 if cyrillic and not nested else 1 if cyrillic else 2 if latin else 3
        if best is None or (rank, k) < best[:2]:
            best = (rank, k, alias.strip())
    return best[2] if best else None


def is_equivalent(text: str, record: dict) -> bool:
    """Совпадает ли ``text`` с эталоном записи или его алиасом (равенство или вхождение целыми словами)."""
    answer = record.get("answer") or {}
    norm = _norm(text)
    refs = [r for r in (_norm(a) for a in [answer.get("canonical") or "", *(answer.get("aliases") or [])]) if r]
    return not norm or any(norm == r or _contains(norm, r) or _contains(r, norm) for r in refs)


def other_answer(record: dict, donors: Sequence[dict], rng: random.Random,
                 avoid: set[str] | None = None) -> str | None:
    """Канонический ответ другого вопроса, не совпадающий с эталоном ``record``: сначала того же типа ответа,
    затем любого, кроме «да/нет» (такой ответ на вопрос «кто» или «где» выдавал бы контрольную страницу);
    ответы из ``avoid`` (уже показанные на других контрольных страницах) — только если других нет."""
    answer_type = record["answer"].get("type")
    same = [d for d in donors if d["answer"].get("type") == answer_type]
    rest = [d for d in donors if d["answer"].get("type") not in (answer_type, "boolean")]
    for group in (same, rest):
        candidates = sorted({d["answer"]["canonical"] for d in group
                             if d["position_id"] != record["position_id"]
                             and not is_equivalent(d["answer"]["canonical"], record)})
        fresh = [c for c in candidates if c not in (avoid or set())]
        if fresh or candidates:
            return rng.choice(fresh or candidates)
    return None


def control_counts(main_pages: Sequence[dict], share: float, min_per_wave: int = 1) -> dict[int, int]:
    """Число контрольных страниц на волну: ``round(share × основных)``, не меньше ``min_per_wave``."""
    per_wave = Counter(p["wave"] for p in main_pages)
    return {w: max(min_per_wave, _round_half_up(share * n)) for w, n in sorted(per_wave.items()) if n}


def single_fact(record: dict) -> bool:
    """Ответ — один факт простого типа (не список, не «да/нет», не пересказ, без «;» в эталоне): у такого вопроса
    алиас однозначно «верно», а ответ другого вопроса однозначно «неверно»."""
    answer = record.get("answer") or {}
    return answer.get("type") in SINGLE_FACT_TYPES and ";" not in (answer.get("canonical") or "")


def build_control_pages(golden: Mapping[str, dict], exclude: set[str], counts: Mapping[int, int], *,
                        seed: int = SEED, refusal_text: str = "Я не знаю.", max_spans: int = 2,
                        cleaner: Cleaner | None = None) -> list[dict]:
    """Контрольные страницы: эталон дословно, алиас, «Я не знаю.», ответ другого вопроса — с ожидаемыми метками.

    Тексты контрольных ответов проходят ту же очистку ``cleaner``, что и ответы систем на основных страницах:
    скобка с оригиналом («Хунгхомский Колизей (紅館)») встречалась бы только на контрольных страницах и выдавала
    бы их; эталон в шапке страницы не меняется.

    Вопросы — из :func:`control_pool`, без повторов между волнами; сначала вопросы с одним фактом
    (:func:`single_fact`) и вариантом эталона (перемешаны генератором ``_rng(seed, "controls")``), затем остальные.
    Составной ответ дал бы спорный контроль: алиас «410 тысяч» к эталону «на 410 тыс. человеко-поездок; на 11,7 %»
    внимательный исполнитель оценит как «частично». Ответ другого вопроса берётся у вопросов пула без «;» в эталоне.

    Волны обрабатываются по порядку, и выбор для волны не зависит от числа страниц следующих волн: повторный
    экспорт, когда появились ответы волны 2, оставляет уже загруженные страницы волны 1 прежними."""
    pool = control_pool(golden, exclude)
    rng = _rng(seed, "controls")
    preferred = [r for r in pool if single_fact(r) and alias_variant(r)]
    preferred_ids = {r["position_id"] for r in preferred}
    rest = [r for r in pool if r["position_id"] not in preferred_ids]
    rng.shuffle(preferred)
    rng.shuffle(rest)
    queue = preferred + rest
    need = sum(counts.values())
    if need > len(queue):
        raise ValueError(f"контрольных вопросов нужно {need}, в пуле {len(queue)}")
    chosen = queue[:need]
    donors = [r for r in pool if ";" not in r["answer"]["canonical"]]
    pages, k, used = [], 0, set()
    for wave, n in sorted(counts.items()):
        for record in chosen[k:k + n]:
            pid = record["position_id"]
            other = other_answer(record, donors, _rng(seed, "other", pid), avoid=used)
            used.add(other)
            items = [("reference", record["answer"]["canonical"]), ("alias", alias_variant(record)),
                     ("refusal", refusal_text), ("other", other)]
            if cleaner is not None:
                items = [(kind, (cleaner(text) or "").strip() if text else text) for kind, text in items]
            items = [(kind, text) for kind, text in items if text]
            _rng(seed, "control-answers", pid).shuffle(items)
            answers = [{"slot": SLOTS[j], "system_id": f"control:{kind}", "text": text,
                        "expected": CONTROL_EXPECTED[kind]} for j, (kind, text) in enumerate(items)]
            pages.append({"wave": wave, "kind": "control", "position_id": pid, "id": record["id"],
                          "view": page_view(record, max_spans), "answers": answers})
        k += n
    return pages


def assign_page_ids(pages: Sequence[dict], seed: int = SEED) -> dict[int, list[dict]]:
    """Перемешивание страниц волны (основные и контрольные вместе) и номера ``w<волна>-<NNN>`` по порядку."""
    by_wave: dict[int, list[dict]] = defaultdict(list)
    for page in pages:
        by_wave[page["wave"]].append(page)
    for wave, items in by_wave.items():
        items.sort(key=lambda p: (p["kind"], p["position_id"]))
        _rng(seed, "pages", wave).shuffle(items)
        for k, page in enumerate(items, start=1):
            page["page_id"] = f"w{wave}-{k:03d}"
    return dict(sorted(by_wave.items()))


# --- файлы для платформы ------------------------------------------------------------------------

def input_values(page: dict) -> dict:
    """Входные поля страницы (``INPUT:<поле>`` в TSV, ``input_values`` в JSON)."""
    texts = {a["slot"]: a["text"] for a in page["answers"]}
    values = {"page_id": page["page_id"], **page["view"], "n_answers": len(page["answers"])}
    values.update({f"answer_{s}": texts.get(s, "") for s in SLOTS})
    return {k: values[k] for k in INPUT_FIELDS}


def _tsv_cell(value: object) -> str:
    return _LINEBREAKS.sub(" ", str(value)).replace("\t", " ").strip()


def write_tasks_tsv(pages: Sequence[dict], path: Path) -> Path:
    """TSV в формате загрузки Яндекс Заданий: заголовки ``INPUT:<поле>``, переносы строк заменены пробелами."""
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = ["\t".join(f"INPUT:{f}" for f in INPUT_FIELDS)]
    lines += ["\t".join(_tsv_cell(v) for v in input_values(p).values()) for p in pages]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def write_tasks_json(pages: Sequence[dict], path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tasks = [{"input_values": input_values(p)} for p in pages]
    path.write_text(json.dumps(tasks, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return path


def blinding_rows(pages: Sequence[dict]) -> list[dict]:
    """Строки ``blinding.csv``: страница, ячейка A–D, система или тип контроля, ожидаемая метка и sha256 текста
    ячейки (``text_sha256``) — по нему импорт сверяет, что оценённый текст и есть ответ этой системы."""
    return [{"page_id": p["page_id"], "wave": p["wave"], "kind": p["kind"], "position_id": p["position_id"],
             "id": p["id"], "slot": a["slot"], "system_id": a["system_id"], "expected_label": a["expected"],
             "text_sha256": text_sha256(a["text"])}
            for p in pages for a in p["answers"]]


def blinding_conflicts(old_rows: Sequence[Mapping], new_rows: Sequence[Mapping]) -> list[str]:
    """Страницы прежней карты ослепления, которые новый экспорт изменил бы или потерял: другой вопрос, другой
    набор ячеек, другая система в ячейке или другой текст (если sha256 есть в обеих картах).

    Если такие страницы уже загружены на платформу, перезапись ``blinding.csv`` приписала бы оценки не тем
    ответам; страницы, которых в прежней карте нет (новая волна), конфликтом не считаются."""
    def by_page(rows: Sequence[Mapping]) -> dict[str, dict[str, tuple]]:
        out: dict[str, dict[str, tuple]] = defaultdict(dict)
        for r in rows:
            out[str(r["page_id"])][str(r["slot"])] = (str(r.get("position_id")), str(r.get("system_id")),
                                                       r.get("text_sha256") or None)
        return out

    old, new = by_page(old_rows), by_page(new_rows)
    conflicts = []
    for page_id, slots in sorted(old.items()):
        fresh = new.get(page_id)
        if fresh is None or set(fresh) != set(slots) or any(
                fresh[s][:2] != v[:2] or (v[2] and fresh[s][2] and v[2] != fresh[s][2]) for s, v in slots.items()):
            conflicts.append(page_id)
    return conflicts


def project_spec() -> dict:
    """Поля входа и выхода проекта на платформе (спецификация в формате API Яндекс Заданий)."""
    inputs = {f: {"type": "string", "required": f != "n_answers" and not f.startswith("answer_")}
              for f in INPUT_FIELDS}
    inputs["n_answers"] = {"type": "integer", "required": True}
    outputs = {f"label_{s}": {"type": "string", "required": False, "allowed_values": list(LABELS)} for s in SLOTS}
    outputs["comment"] = {"type": "string", "required": False}
    return {"input_spec": inputs, "output_spec": outputs}


# --- экспорт ------------------------------------------------------------------------------------

def export(cfg: dict, runs: Sequence[str], *, cleaner: Cleaner | None = None,
           detector: RefusalDetector | None = None, root: Path = REPO_ROOT) -> dict:
    """Страницы обеих волн, ослепление и автоматические метки; файлы не пишутся (см. :func:`write_export`).

    Возвращает ``{"waves": {волна: [страницы]}, "public": [...], "auto": [...], "missing": [(pid, sys)],
    "systems": [...], "fallback": {...}, "manifest": {...}}``."""
    paths, seed = cfg["paths"], int(cfg.get("seed", SEED))
    cleaner = cleaner or default_cleaner()
    detector = detector or default_refusal_detector()
    golden = load_golden(root / paths["golden_set"], root / paths["positions"])
    gh = read_jsonl(root / paths["gh"])
    gh_ids = {r["position_id"] for r in gh}
    gen_paths = [root / paths.get("runs_dir", "results/runs") / run / "generations.jsonl" for run in runs]
    for path in gen_paths:
        if not path.exists():
            raise FileNotFoundError(path)
    candidates = list(cfg["systems"]) + list((cfg.get("fallback_systems") or {}).values())
    generations, superseded = load_generations(gen_paths, candidates, gh_ids)
    systems, used = resolve_systems(cfg["systems"], cfg.get("fallback_systems") or {}, generations)
    auto_cfg = cfg.get("auto_labels") or {"strict_refusal": "отказ", "failure": "неверно"}
    max_spans = int((cfg.get("pages") or {}).get("evidence_max_spans", 2))
    main, public, auto_rows = build_main_pages(gh, golden, generations, systems, cleaner=cleaner, detector=detector,
                                               auto_labels=auto_cfg, seed=seed, max_spans=max_spans)
    ctl = cfg.get("controls") or {}
    counts = control_counts(main, float(ctl.get("share", 0.10)), int(ctl.get("min_per_wave", 1)))
    controls = build_control_pages(golden, gh_ids, counts, seed=seed,
                                   refusal_text=ctl.get("refusal_text", "Я не знаю."), max_spans=max_spans,
                                   cleaner=cleaner)
    waves = assign_page_ids(main + controls, seed)
    missing = [(r["position_id"], e["system_id"]) for r in public for e in r["systems"] if e["status"] == "missing"]
    chars = [sum(len(a["text"]) for a in p["answers"]) for p in main]
    manifest = {
        "seed": seed,
        "systems": systems,
        "fallback_used": used,
        "runs": list(runs),
        "inputs": {str(p.relative_to(root)) if p.is_relative_to(root) else str(p): sha256_of(p)
                   for p in [root / paths["golden_set"], root / paths["positions"], root / paths["gh"], *gen_paths]},
        "superseded_generations": superseded,
        "pages": {str(w): {"main": sum(p["kind"] == "main" for p in ps),
                           "control": sum(p["kind"] == "control" for p in ps),
                           "answers_shown": sum(len(p["answers"]) for p in ps if p["kind"] == "main")}
                  for w, ps in waves.items()},
        "auto_labels": dict(Counter(r["rule"] for r in auto_rows)),
        "missing_pairs": len(missing),
        "chars_per_main_page": ({"median": statistics.median(chars), "max": max(chars)} if chars else {}),
    }
    return {"waves": waves, "public": public, "auto": auto_rows, "missing": missing, "systems": systems,
            "fallback": used, "manifest": manifest}


def write_export(result: dict, public_dir: Path, private_dir: Path) -> list[Path]:
    """Запись результатов :func:`export`: открытые файлы — без текстов ответов, закрытые — для загрузки."""
    written = [write_jsonl(result["public"], public_dir / "items_public.jsonl"),
               write_csv(result["auto"], AUTO_FIELDS, public_dir / "auto_labels.csv")]
    manifest = public_dir / "export_manifest.json"
    manifest.write_text(json.dumps(result["manifest"], ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    written.append(manifest)
    all_pages = []
    for wave, pages in result["waves"].items():
        written.append(write_tasks_tsv(pages, private_dir / f"tasks_wave{wave}.tsv"))
        written.append(write_tasks_json(pages, private_dir / f"tasks_wave{wave}.json"))
        all_pages.extend(pages)
    written.append(write_csv(blinding_rows(all_pages), BLINDING_FIELDS, private_dir / "blinding.csv"))
    written.extend(write_platform_files(private_dir))
    return written


# --- файлы для платформы -----------------------------------------------------------------------

TEMPLATE = "code/configs/human_validation_template.json"
"""Интерфейс страницы в формате конструктора шаблонов платформы (подписи — как в инструкции исполнителя)."""
INSTRUCTION = "docs/human_validation_instruction.md"

_MD_BOLD = re.compile(r"\*\*(.+?)\*\*")
_MD_OL = re.compile(r"^\d+\.\s+")


def _md_inline(text: str) -> str:
    text = text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    return _MD_BOLD.sub(r"<b>\1</b>", text)


def instruction_html(markdown: str) -> str:
    """Инструкция исполнителя в HTML для поля инструкции проекта.

    Поддерживается подмножество Markdown, которым написана инструкция: заголовки ``#``–``###``, абзацы, списки
    ``-`` и ``1.`` с переносом строк, полужирный ``**…**``. Строка абзаца, которая начинается с ``**``, идёт с новой
    строки (поля «Вопрос», «Правильный ответ» в примерах). Начальный HTML-комментарий отбрасывается."""
    text = re.sub(r"^\s*<!--.*?-->\s*", "", markdown, flags=re.S)
    html: list[str] = []
    for block in re.split(r"\n\s*\n", text.strip()):
        lines = block.splitlines()
        head = re.match(r"^(#{1,3})\s+(.*)$", lines[0])
        if head and len(lines) == 1:
            level = len(head.group(1))
            html.append(f"<h{level}>{_md_inline(head.group(2).strip())}</h{level}>")
            continue
        if lines[0].startswith("- ") or _MD_OL.match(lines[0]):
            tag = "ul" if lines[0].startswith("- ") else "ol"
            items: list[str] = []
            for line in lines:
                if line.startswith("- ") or _MD_OL.match(line):
                    items.append(line[2:] if line.startswith("- ") else _MD_OL.sub("", line, count=1))
                else:
                    items[-1] += " " + line.strip()
            html.append(f"<{tag}>" + "".join(f"<li>{_md_inline(i.strip())}</li>" for i in items) + f"</{tag}>")
            continue
        parts = [lines[0].strip()]
        for line in lines[1:]:
            parts.append(("<br>" if line.startswith("**") else " ") + line.strip())
        html.append("<p>" + _md_inline("".join(parts)).replace("&lt;br&gt;", "<br>") + "</p>")
    return "\n".join(html) + "\n"


def write_platform_files(private_dir: Path, root: Path = REPO_ROOT) -> list[Path]:
    """Поля проекта (``project_spec.json``), интерфейс (``template.json``) и инструкция (``instruction.html``)."""
    private_dir.mkdir(parents=True, exist_ok=True)
    spec = private_dir / "project_spec.json"
    spec.write_text(json.dumps(project_spec(), ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    template = private_dir / "template.json"
    template.write_text((root / TEMPLATE).read_text(encoding="utf-8"), encoding="utf-8")
    instruction = private_dir / "instruction.html"
    instruction.write_text(instruction_html((root / INSTRUCTION).read_text(encoding="utf-8")), encoding="utf-8")
    return [spec, template, instruction]


# --- импорт оценок ------------------------------------------------------------------------------

def read_export(path: Path) -> list[dict]:
    """Выгрузка платформы: список заданий (или объект с ключом ``items``/``assignments``) во вложенном или плоском
    формате; плоский приводится к вложенному (``code.annotation.yatasks.normalize_assignment``)."""
    from code.annotation.yatasks import normalize_assignment

    data = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    if isinstance(data, dict):
        data = data.get("items") or data.get("assignments") or []
    return [normalize_assignment(a) for a in data]


def load_blinding(path: Path) -> dict[str, dict]:
    """``blinding.csv`` → ``{page_id: {"wave", "kind", "position_id", "slots": {slot: {"system_id", "expected",
    "text_sha256"}}}}`` (``text_sha256`` — ``None`` у карт без этого столбца)."""
    pages: dict[str, dict] = {}
    with open(path, encoding="utf-8", newline="") as fh:
        for r in csv.DictReader(fh):
            page = pages.setdefault(r["page_id"], {"wave": int(r["wave"]), "kind": r["kind"],
                                                   "position_id": r["position_id"], "slots": {}})
            page["slots"][r["slot"]] = {"system_id": r["system_id"], "expected": r["expected_label"] or None,
                                        "text_sha256": r.get("text_sha256") or None}
    return pages


def normalize_label(value: object) -> str | None:
    """Значение поля ``label_X`` выгрузки → метка шкалы; ``None`` — пусто или неизвестное значение."""
    if value is None:
        return None
    return LABEL_ALIASES.get(str(value).strip().lower().replace("ё", "е"))


def import_ratings(assignments: Sequence[dict], blinding: Mapping[str, dict], filter_cfg: Mapping | None = None,
                   scores: Mapping[str, float] | None = None) -> dict:
    """Задания платформы → метки по парам, контрольные ответы, сводка по исполнителям и отчёт.

    Обезличивание — ``yatasks.pseudonyms`` с префиксом H по всем принятым заданиям всех волн. Повторная страница
    того же исполнителя не учитывается (берётся первая по ``submitted``). Пустая метка на контрольной странице
    считается ошибкой. Статус исполнителя: ``excluded`` — доля верных контрольных меток ниже порога;
    ``unchecked`` — контрольных меток меньше ``min_control_labels``; иначе ``kept``.

    Текст ячейки в задании (``input_values.answer_X``) сверяется с ``text_sha256`` карты ослепления: метка ячейки
    с другим текстом (пакет пересобран после загрузки) не засчитывается (``slot_text_mismatch`` в отчёте)."""
    from code.annotation.yatasks import minutes, pseudonyms

    filter_cfg = dict(filter_cfg or {})
    scores = dict(scores or SCORE)
    statuses = set(filter_cfg.get("accepted_status") or ["ACCEPTED"])
    min_acc = float(filter_cfg.get("min_control_accuracy", 0.75))
    min_ctl = int(filter_cfg.get("min_control_labels", 4))
    keep_unchecked = (filter_cfg.get("unchecked") or "keep") == "keep"

    accepted = [a for a in assignments if a.get("status") in statuses]
    names = pseudonyms(accepted, "H")
    report: Counter = Counter(assignments=len(assignments), accepted=len(accepted))
    main_rows, control_rows, comments = [], [], []
    pages_of: Counter = Counter()
    page_minutes: dict[str, list[float]] = defaultdict(list)
    seen: set[tuple[str, str]] = set()
    for a in sorted(accepted, key=lambda a: (a.get("submitted") or "", str(a.get("id") or ""))):
        rater = names[a["user_id"]]
        tasks, solutions = a.get("tasks") or [], a.get("solutions") or []
        report["task_solution_mismatch"] += len(tasks) != len(solutions)
        done = 0
        for task, solution in zip(tasks, solutions):
            inputs = task.get("input_values") or {}
            page_id = inputs.get("page_id")
            page = blinding.get(page_id)
            if page is None:
                report["unknown_pages"] += 1
                continue
            if (rater, page_id) in seen:
                report["duplicate_pages"] += 1
                continue
            seen.add((rater, page_id))
            done += 1
            values = solution.get("output_values") or {}
            comment = str(values.get("comment") or "").strip()
            if comment:
                comments.append({"page_id": page_id, "rater": rater, "comment": comment})
            for slot in SLOTS:
                raw = values.get(f"label_{slot}")
                info = page["slots"].get(slot)
                if info is None:
                    report["extra_labels"] += raw not in (None, "")
                    continue
                shown = inputs.get(f"answer_{slot}")
                if info.get("text_sha256") and shown is not None and text_sha256(shown) != info["text_sha256"]:
                    report["slot_text_mismatch"] += 1
                    continue
                label = normalize_label(raw)
                if label is None:
                    report["missing_labels" if raw in (None, "") else "unknown_labels"] += 1
                if page["kind"] == "control":
                    control_rows.append({"page_id": page_id, "wave": page["wave"], "rater": rater, "slot": slot,
                                         "control": info["system_id"], "expected": info["expected"],
                                         "label": label or "", "correct": int(label == info["expected"])})
                elif label is not None:
                    main_rows.append({"position_id": page["position_id"], "system_id": info["system_id"],
                                      "rater": rater, "label": label, "score": f"{scores[label]:g}",
                                      "comment_present": int(bool(comment))})
        pages_of[rater] += done
        m = minutes(a)
        if m is not None and done:
            page_minutes[rater].extend([m / done] * done)

    raters = []
    for rater in sorted(set(names.values()), key=_rater_number):
        ctl = [r for r in control_rows if r["rater"] == rater]
        n_ok = sum(r["correct"] for r in ctl)
        accuracy = n_ok / len(ctl) if ctl else None
        if len(ctl) < min_ctl:
            status = "unchecked"
        elif accuracy is not None and accuracy < min_acc:
            status = "excluded"
        else:
            status = "kept"
        raters.append({"rater": rater, "status": status, "pages": pages_of[rater],
                       "main_labels": sum(r["rater"] == rater for r in main_rows), "control_labels": len(ctl),
                       "control_correct": n_ok,
                       "control_accuracy": "" if accuracy is None else round(accuracy, 4),
                       "median_minutes_per_page": (round(statistics.median(page_minutes[rater]), 3)
                                                   if page_minutes[rater] else "")})
    kept = {r["rater"] for r in raters if r["status"] == "kept" or (r["status"] == "unchecked" and keep_unchecked)}
    order = lambda r: (r["position_id"], r["system_id"], _rater_number(r["rater"]))  # noqa: E731
    ratings = sorted((r for r in main_rows if r["rater"] in kept), key=order)
    excluded = sorted((r for r in main_rows if r["rater"] not in kept), key=order)

    per_pair = Counter((r["position_id"], r["system_id"]) for r in ratings)
    units = {(p["position_id"], s["system_id"]) for p in blinding.values() if p["kind"] == "main"
             for s in p["slots"].values()}
    expected = int(filter_cfg.get("labels_per_pair", 3))
    report.update({
        "raters": len(raters),
        "raters_kept": sum(r["status"] == "kept" for r in raters),
        "raters_unchecked": sum(r["status"] == "unchecked" for r in raters),
        "raters_excluded": sum(r["status"] == "excluded" for r in raters),
        "labels_kept": len(ratings),
        "labels_excluded": len(excluded),
        "control_labels": len(control_rows),
        "pairs_shown": len(units),
        "pairs_without_labels": len(units - set(per_pair)),
        "pairs_below_overlap": sum(per_pair.get(u, 0) < expected for u in units),
    })
    report["labels_per_pair"] = {str(k): v for k, v in sorted(Counter(per_pair.get(u, 0) for u in units).items())}
    report["filter"] = {"accepted_status": sorted(statuses), "min_control_accuracy": min_acc,
                        "min_control_labels": min_ctl, "unchecked": "keep" if keep_unchecked else "exclude"}
    return {"ratings": ratings, "excluded": excluded, "raters": raters, "controls": control_rows,
            "comments": comments, "report": dict(report)}


def write_import(result: dict, public_dir: Path, private_dir: Path) -> list[Path]:
    report = public_dir / "import_report.json"
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(json.dumps(result["report"], ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return [write_csv(result["ratings"], RATING_FIELDS, public_dir / "ratings.csv"),
            write_csv(result["excluded"], RATING_FIELDS, public_dir / "ratings_excluded.csv"),
            write_csv(result["raters"], RATER_FIELDS, public_dir / "raters.csv"),
            report,
            write_csv(result["controls"], ("page_id", "wave", "rater", "slot", "control", "expected", "label",
                                           "correct"), private_dir / "control_answers.csv"),
            write_jsonl(result["comments"], private_dir / "comments.jsonl")]


# --- CLI ----------------------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default=CONFIG)
    sub = parser.add_subparsers(dest="command", required=True)
    ex = sub.add_parser("export", help="страницы заданий обеих волн, ослепление, автоматические метки")
    ex.add_argument("--runs", nargs="*", default=None, help="идентификаторы прогонов (пусто — runs из конфигурации)")
    ex.add_argument("--allow-missing", action="store_true", help="записать пакет, даже если ответов не хватает")
    ex.add_argument("--force", action="store_true",
                    help="перезаписать blinding.csv, даже если пакет меняет прежние страницы (только до загрузки)")
    im = sub.add_parser("import", help="выгрузки платформы → ratings.csv, raters.csv, import_report.json")
    im.add_argument("--exports", nargs="*", default=None, help="файлы выгрузки (иначе paths.exports)")
    return parser


def _rel(path: Path) -> str:
    return str(path.relative_to(REPO_ROOT)) if path.is_relative_to(REPO_ROOT) else str(path)


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    cfg = load_config(REPO_ROOT / args.config)
    paths = cfg["paths"]
    public_dir, private_dir = REPO_ROOT / paths["public_dir"], REPO_ROOT / paths["private_dir"]
    if args.command == "export":
        runs = args.runs or list(cfg.get("runs") or [])        # пустой --runs (make без HV_RUNS) — из конфигурации
        if not runs:
            print("нет прогонов с ответами H_h: задайте --runs или runs в конфигурации")
            return 2
        result = export(cfg, runs)
        if result["missing"] and not args.allow_missing:
            print(f"нет ответов для {len(result['missing'])} пар, например {result['missing'][:5]}; "
                  "пакет не записан (--allow-missing — записать без них)")
            return 1
        blinding_path = private_dir / "blinding.csv"
        if blinding_path.exists() and not args.force:
            with open(blinding_path, encoding="utf-8", newline="") as fh:
                previous = list(csv.DictReader(fh))
            conflicts = blinding_conflicts(previous, blinding_rows([p for ps in result["waves"].values() for p in ps]))
            if conflicts:
                print(f"{_rel(blinding_path)}: новый пакет меняет {len(conflicts)} прежних страниц, например "
                      f"{conflicts[:5]} (изменились ответы или прогоны). Если эти страницы уже загружены, импорт "
                      "приписал бы оценки не тем ответам; пакет не записан (--force — перезаписать, только если "
                      "страницы ещё не загружены на платформу)")
                return 1
        for path in write_export(result, public_dir, private_dir):
            print(f"  {_rel(path)}")
        m = result["manifest"]
        print(f"системы: {', '.join(result['systems'])}" + (f"; замены: {result['fallback']}" if result["fallback"]
                                                              else ""))
        for wave, info in m["pages"].items():
            print(f"волна {wave}: основных страниц {info['main']}, контрольных {info['control']}, "
                  f"ответов показано {info['answers_shown']}")
        print(f"автоматические метки: {m['auto_labels']}; нет ответа: {m['missing_pairs']}; "
              f"символов на страницу: {m['chars_per_main_page']}")
        return 0
    exports = [REPO_ROOT / p for p in (args.exports if args.exports is not None else paths.get("exports") or [])]
    present = [p for p in exports if p.exists()]
    if not present:
        print("нет выгрузок платформы (закрытые данные); ratings.csv не изменён")
        return 0
    blinding = private_dir / "blinding.csv"
    if not blinding.exists():
        print(f"{_rel(blinding)}: нет карты ослепления (её пишет export); импорт невозможен")
        return 1
    assignments = [a for p in present for a in read_export(p)]
    result = import_ratings(assignments, load_blinding(blinding), cfg.get("filter"), cfg.get("labels"))
    for path in write_import(result, public_dir, private_dir):
        print(f"  {_rel(path)}")
    r = result["report"]
    print(f"заданий принято {r['accepted']} из {r['assignments']}; исполнителей {r['raters']}: оставлено "
          f"{r['raters_kept']}, не проверено {r['raters_unchecked']}, исключено {r['raters_excluded']}; "
          f"меток {r['labels_kept']} (исключено {r['labels_excluded']}); пар без меток {r['pairs_without_labels']}, "
          f"с неполным перекрытием {r['pairs_below_overlap']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
