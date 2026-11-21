r"""Контексты оракула $f_\star^{(\ell)}$: золотой фрагмент с evidence span среди четырёх дистракторов из топ-20.

Диагностика «сколько стоит ретривер»: генератор $g_\ell$ получает, как и $f_\rho^{(\ell)}$, пять коротких
фрагментов в том же формате, но один из них заведомо содержит доказательство ответа. Для каждой отвечаемой
записи $G^+$ выборки v1.0:

1. Золотой документ — документ $S^*_i$, у которого заполнен ``evidence_span_zh``. При сборке выборки span
   закреплён за документом-источником черновика, если тот остался в $S^*_i$, иначе за первым документом
   $S^*_i$ (``build_golden_set.supporting_docs``); в v1.0 это всегда ``supporting_docs[0]``.
2. Золотой фрагмент берётся из полного текста ``data/_cache/documents/<webpage_id>.json`` (поля ``text_zh`` и
   ``chunks``) по первому сработавшему правилу (столбец ``method`` сводки):

   * ``chunk_exact`` — фрагмент индекса, содержащий span после удаления пробельных и невидимых символов; если
     из-за перекрытия фрагментов таких несколько — тот, где span дальше от краёв;
   * ``chunk_fuzzy`` — фрагмент с наибольшей долей символов span, совпавших с ним по порядку (блоки
     ``difflib.SequenceMatcher`` не короче двух символов), если доля не ниже 0,8;
   * ``text_window`` — окно в 300 символов ``text_zh`` вокруг лучшего совпадения span (span разрезан границей
     фрагментов или перефразирован аннотатором);
   * ``top20_snippet`` — полного текста золотого документа в кэше нет, но его фрагмент в топ-20 вопроса
     содержит span (или совпадает с ним не меньше чем на 0,8).

   Фрагмент длиннее 300 символов обрезается до окна вокруг span: дистракторы тоже не длиннее 300 символов
   (``snippet_chars`` в ``code.annotation.retrieve_topk``), поэтому золотой фрагмент не выделяется длиной.
3. Дистракторы — первые по рангу четыре фрагмента топ-20 вопроса (``main_top20.jsonl``, ``pilot_top20.jsonl``;
   при повторе позиции побеждает первый файл, как в ``RetrieverCache``), чей документ не входит в $S^*_i$, не
   является документом-источником черновика (аннотаторы могли исключить его из $S^*_i$) и чей текст не содержит
   span. Текст и сходство дистрактора — те же, что видит $f_\rho^{(\ell)}$.
4. Позиция золотого фрагмента $1, \dots, 5$ уравновешена по записям: записи упорядочиваются по
   $\mathrm{sha256}(\text{seed}{:}\text{position\_id})$, и $j$-я по порядку (с нуля) получает позицию
   $(j \bmod 5) + 1$; дистракторы сохраняют взаимный порядок топ-20. Позиции не зависят от порядка файлов и
   версий библиотек, но зависят от состава записей (собираются один раз на все записи $G^+$).

Выход:

* ``data/_cache/retrieval/oracle_top5.jsonl`` (не в git: тексты корпуса) — собственный формат ``RetrieverCache``
  ``{"question_id": position_id, "retrieved_at", "contexts": [RetrievedContext]}``; у золотого фрагмента
  ``origin = "oracle"`` и метаданные документа из $S^*_i$, сходство — из топ-20, если ретривер нашёл этот же
  фрагмент, иначе 0; у дистракторов ``origin = "qdrant"``. ``retrieved_at`` — время поиска топ-20
  (``checked_at``), поэтому повторный запуск даёт тот же файл. Записей $G^{\bot}$ в файле нет: золотого фрагмента
  у них не существует, оракул запускается только на $G^+$;
* ``results/prelim/oracle_contexts_summary.csv`` (публичный, без текстов): позиция, способ поиска золотого
  фрагмента и доля совпадения span, номер фрагмента и длина, позиция в контексте (``gold_rank``), ранг золотого
  документа в топ-20 и есть ли span в найденном ретривером фрагменте, число и идентификаторы дистракторов;
* ``results/prelim/oracle_contexts_manifest.json`` — параметры, sha256 входов и обоих выходов, счётчики.

Запуск: ``python -m code.prelim.oracle_contexts`` — только локальные файлы, сеть не нужна.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
from collections import Counter
from dataclasses import dataclass
from difflib import SequenceMatcher
from importlib import metadata
from pathlib import Path
from typing import Iterable, Mapping, Sequence

from code import REPO_ROOT
from code.annotation.corpus import CHUNK_BITS, point_id_of
from code.audit.common import sha256, write_csv
from code.prelim import RESULTS_DIR

GOLDEN_DIR = REPO_ROOT / "data" / "golden_set" / "v1.0"
DRAFTS = (REPO_ROOT / "data" / "golden_set" / "v0.1-pilot" / "drafts.jsonl",
          REPO_ROOT / "data" / "golden_set" / "drafts" / "drafts.jsonl")
TOP20 = (REPO_ROOT / "data" / "_cache" / "retrieval" / "main_top20.jsonl",
         REPO_ROOT / "data" / "_cache" / "retrieval" / "pilot_top20.jsonl")
DOCUMENTS_DIR = REPO_ROOT / "data" / "_cache" / "documents"
OUT_PATH = REPO_ROOT / "data" / "_cache" / "retrieval" / "oracle_top5.jsonl"
SUMMARY_CSV = RESULTS_DIR / "oracle_contexts_summary.csv"
MANIFEST_PATH = RESULTS_DIR / "oracle_contexts_manifest.json"
COMMAND = "python -m code.prelim.oracle_contexts"

SEED = 20260917
K = 5                # фрагментов в контексте: золотой и K − 1 дистракторов (как top-5 у f_ρ)
MIN_OVERLAP = 0.8    # порог доли символов span для нечёткого совпадения
WINDOW_CHARS = 300   # длина окна; совпадает с snippet_chars фрагментов топ-20
MIN_BLOCK = 2        # совпадения короче двух символов не считаются: одиночные иероглифы совпадают случайно
INVISIBLE = frozenset("﻿​‌‍⁠")
METHODS = ("chunk_exact", "chunk_fuzzy", "text_window", "top20_snippet")
SUMMARY_FIELDS = ("position_id", "id", "split", "region", "gold_webpage_id", "gold_is_source", "method", "overlap",
                  "gold_chunk", "gold_chars", "gold_rank", "top20_rank", "top20_has_evidence", "n_distractors",
                  "distractor_ids")


# --- чтение входов --------------------------------------------------------------------------

def read_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def load_top20(paths: Sequence[Path]) -> dict[str, dict]:
    """Топ-20 по ``position_id``; при повторе позиции побеждает первая запись (как в ``RetrieverCache``)."""
    out: dict[str, dict] = {}
    for path in paths:
        for row in read_jsonl(path):
            out.setdefault(str(row["position_id"]), row)
    return out


def evidence_carrier(record: Mapping) -> dict | None:
    """Документ $S^*_i$ с evidence span (п. 1 докстринга модуля) или ``None``."""
    return next((d for d in record.get("supporting_docs") or [] if d.get("evidence_span_zh")), None)


def answerable_items(golden_dir: Path = GOLDEN_DIR, drafts: Sequence[Path] = DRAFTS,
                     top20: Sequence[Path] | None = TOP20) -> list[dict]:
    r"""Записи $G^+$ в порядке ``position_id``: ``id``, ``position_id``, ``split``, ``region``, ``question_ru``,
    ``s_star`` (``webpage_id`` из $S^*_i$), ``source`` (документ-источник черновика), ``record`` (запись выборки) и,
    если задан ``top20``, ``top20`` (запись кэша топ-20).

    Источник — ``webpage_id`` черновика позиции (как в ``code.annotation.golden_report``); список топ-20, найденный
    для другого документа позиции, устарел — это ошибка, а не пропуск.
    """
    golden_dir = Path(golden_dir)
    positions = {r["id"]: r for r in read_jsonl(golden_dir / "positions.jsonl")}
    by_pid = {d["position_id"]: d for path in drafts for d in read_jsonl(path)}
    lists = load_top20(top20) if top20 is not None else None
    items = []
    for rec in read_jsonl(golden_dir / "golden_set.jsonl"):
        if not rec.get("answerable"):
            continue
        pos = positions[rec["id"]]
        pid = pos["position_id"]
        if pid not in by_pid:
            raise SystemExit(f"нет черновика позиции {pid} ({rec['id']})")
        source = int(by_pid[pid]["webpage_id"])
        item = {"id": rec["id"], "position_id": pid, "split": rec.get("split", ""), "region": pos.get("region", ""),
                "question_ru": rec["question"]["ru"], "s_star": [int(d["webpage_id"]) for d in rec["supporting_docs"]],
                "source": source, "record": rec}
        if lists is not None:
            row = lists.get(pid)
            if row is None:
                raise SystemExit(f"нет топ-20 для позиции {pid} ({rec['id']}) в {', '.join(map(str, top20))}")
            if int(row["webpage_id"]) != source:
                raise SystemExit(f"топ-20 позиции {pid} найден для документа {row['webpage_id']}, а источник — {source}")
            item["top20"] = row
        items.append(item)
    return sorted(items, key=lambda it: it["position_id"])


# --- поиск span в тексте ---------------------------------------------------------------------

def normalize(text: str | None) -> tuple[str, list[int]]:
    """Текст без пробельных и невидимых символов и позиции оставшихся символов в исходном тексте."""
    kept = [(i, ch) for i, ch in enumerate(text or "") if not ch.isspace() and ch not in INVISIBLE]
    return "".join(ch for _, ch in kept), [i for i, _ in kept]


def overlap(span: str, text: str) -> float:
    r"""Доля символов span, совпавших с ``text`` по порядку: сумма длин блоков ``SequenceMatcher`` (без
    ``autojunk``, иначе частые иероглифы считаются мусором) не короче ``MIN_BLOCK``, делённая на $|span|$.
    Обе строки — после :func:`normalize`."""
    if not span:
        return 0.0
    blocks = SequenceMatcher(None, span, text, autojunk=False).get_matching_blocks()
    return sum(b.size for b in blocks if b.size >= MIN_BLOCK) / len(span)


def locate(span: str, text: str) -> tuple[int, int, float]:
    r"""Лучшее совпадение span в тексте (обе строки нормализованы): ``(начало, конец, доля)``.

    Точное вхождение — первое, доля 1. Иначе — окно длины $|span|$ с наибольшей :func:`overlap`: перебор
    с шагом $\lceil |span|/4 \rceil$, затем уточнение с шагом 1 вокруг лучшего окна; при равенстве — левое окно.
    """
    pos = text.find(span)
    if pos >= 0:
        return pos, pos + len(span), 1.0
    n, m = len(span), len(text)
    if not n or not m:
        return 0, 0, 0.0
    if m <= n:
        return 0, m, overlap(span, text)
    memo: dict[int, float] = {}

    def score(start: int) -> tuple[float, int]:
        if start not in memo:
            memo[start] = overlap(span, text[start:start + n])
        return memo[start], -start

    step = max(1, -(-n // 4))
    best = max(range(0, m - n + 1, step), key=score)
    best = max(range(max(0, best - step), min(m - n, best + step) + 1), key=score)
    return best, best + n, memo[best]


def _to_original(idx: Sequence[int], start: int, end: int) -> tuple[int, int]:
    """Границы совпадения в нормализованном тексте → границы в исходном."""
    if not idx:
        return 0, 0
    start = min(max(start, 0), len(idx) - 1)
    end = min(max(end, start + 1), len(idx))
    return idx[start], idx[end - 1] + 1


def window(text: str, start: int, end: int, size: int = WINDOW_CHARS) -> str:
    """Окно ``size`` символов исходного текста вокруг ``text[start:end]`` (не короче самого совпадения);
    текст не длиннее ``size`` возвращается целиком."""
    if len(text) <= size:
        return text.strip()
    width = max(size, end - start)
    lo = max(0, min((start + end) // 2 - width // 2, len(text) - width))
    return text[lo:lo + width].strip()


def _window_at(text: str, span_n: str, size: int) -> tuple[str, float]:
    """Окно вокруг лучшего совпадения span в ``text`` и доля совпадения."""
    norm, idx = normalize(text)
    start, end, share = locate(span_n, norm)
    return window(text, *_to_original(idx, start, end), size), share


@dataclass(frozen=True)
class Gold:
    """Золотой фрагмент: документ, текст для промпта и способ, которым он найден."""

    webpage_id: int
    text: str
    method: str              # chunk_exact | chunk_fuzzy | text_window | top20_snippet
    overlap: float           # доля символов span в фрагменте (1 — точное вхождение)
    chunk: int | None = None  # номер фрагмента индекса: point_id = webpage_id << 16 | chunk


def find_gold(span: str, webpage_id: int, doc: Mapping | None, hit: Mapping | None = None, *,
              min_overlap: float = MIN_OVERLAP, size: int = WINDOW_CHARS) -> Gold | None:
    """Золотой фрагмент документа ``webpage_id`` по правилам п. 2 докстринга модуля.

    ``doc`` — файл ``data/_cache/documents/<webpage_id>.json`` (``None``, если его нет), ``hit`` — элемент топ-20
    вопроса с этим документом (``None``, если ретривер его не нашёл). ``None`` — span пуст или не найден.
    """
    span_n, _ = normalize(span)
    if not span_n:
        return None
    if doc is not None:
        chunks = []
        for c in doc.get("chunks") or []:
            text = c.get("text") or ""
            norm, idx = normalize(text)
            chunks.append((int(c["chunk"]), text, norm, idx))
        exact = []
        for no, text, norm, idx in chunks:
            pos = norm.find(span_n)
            if pos >= 0:
                margin = min(pos, len(norm) - pos - len(span_n))
                exact.append((margin, -no, no, text, idx, pos))
        if exact:
            _, _, no, text, idx, pos = max(exact)
            return Gold(webpage_id, window(text, *_to_original(idx, pos, pos + len(span_n)), size),
                        "chunk_exact", 1.0, no)
        if chunks:
            share, _, no, text = max((overlap(span_n, norm), -no, no, text) for no, text, norm, _ in chunks)
            if share >= min_overlap:
                return Gold(webpage_id, _window_at(text, span_n, size)[0], "chunk_fuzzy", share, no)
        full = doc.get("text_zh") or ""
        if normalize(full)[0]:
            text, share = _window_at(full, span_n, size)
            return Gold(webpage_id, text, "text_window", share)
    if hit is not None:
        snippet = hit.get("snippet_zh") or ""
        norm, _ = normalize(snippet)
        share = 1.0 if span_n in norm else overlap(span_n, norm)
        if norm and share >= min_overlap:
            point = hit.get("point_id")
            chunk = int(point) & ((1 << CHUNK_BITS) - 1) if point is not None else None
            return Gold(webpage_id, _window_at(snippet, span_n, size)[0], "top20_snippet", share, chunk)
    return None


def gold_score(gold: Gold, hit: Mapping | None) -> float:
    """Сходство золотого фрагмента: из топ-20, если ретривер вернул этот же фрагмент, иначе 0."""
    if hit is None or gold.chunk is None:
        return 0.0
    point = hit.get("point_id")
    same = gold.method == "top20_snippet" or (point is not None and int(point) == point_id_of(gold.webpage_id,
                                                                                              gold.chunk))
    return float(hit.get("score") or 0.0) if same else 0.0


# --- дистракторы и позиции -------------------------------------------------------------------

def pick_distractors(results: Sequence[Mapping], exclude: Iterable[int], span: str, n: int = K - 1) -> list[Mapping]:
    """Первые по рангу ``n`` элементов топ-20: документ вне ``exclude`` и ещё не взят, текст не пуст и не
    содержит span (после :func:`normalize`)."""
    banned = {int(w) for w in exclude}
    span_n, _ = normalize(span)
    out: list[Mapping] = []
    for h in sorted(results, key=lambda h: int(h["rank"])):
        wid = int(h["webpage_id"])
        text_n, _ = normalize(h.get("snippet_zh"))
        if wid in banned or not text_n or (span_n and span_n in text_n):
            continue
        out.append(h)
        banned.add(wid)
        if len(out) == n:
            break
    return out


def gold_slots(sizes: Mapping[str, int], seed: int = SEED) -> dict[str, int]:
    r"""Позиция золотого фрагмента $1..n_p$ для каждой записи (``sizes``: ``position_id`` → длина контекста $n_p$):
    записи упорядочиваются по $\mathrm{sha256}(\text{seed}{:}\text{position\_id})$, $j$-я получает
    $(j \bmod n_p) + 1$, поэтому при $n_p = 5$ позиции встречаются поровну с точностью до одной записи."""
    order = sorted(sizes, key=lambda p: hashlib.sha256(f"{seed}:{p}".encode("utf-8")).hexdigest())
    return {p: j % max(1, int(sizes[p])) + 1 for j, p in enumerate(order)}


# --- сборка ----------------------------------------------------------------------------------

def build(items: Sequence[dict], documents_dir: Path = DOCUMENTS_DIR, *, seed: int = SEED, k: int = K,
          min_overlap: float = MIN_OVERLAP, size: int = WINDOW_CHARS) -> tuple[list[dict], list[dict], list[Path]]:
    """Строки ``oracle_top5.jsonl``, строки сводки и использованные файлы документов.

    ``items`` — результат :func:`answerable_items` с топ-20. Запись без span (``method = no_span``) или без
    золотого фрагмента (``not_found``) остаётся в сводке и в кэш не пишется.
    """
    from code.systems.retriever_cache import RetrievedContext

    prepared, used = [], []
    for it in items:
        results = it["top20"]["results"]
        carrier = evidence_carrier(it["record"])
        if carrier is None:
            prepared.append((it, None, None, None, [], "no_span"))
            continue
        wid, span = int(carrier["webpage_id"]), carrier["evidence_span_zh"]
        hit = next((h for h in results if int(h["webpage_id"]) == wid), None)
        path = Path(documents_dir) / f"{wid}.json"
        doc = json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
        if doc is not None:
            used.append(path)
        gold = find_gold(span, wid, doc, hit, min_overlap=min_overlap, size=size)
        if gold is None:
            prepared.append((it, carrier, None, hit, [], "not_found"))
            continue
        distractors = pick_distractors(results, {*it["s_star"], it["source"], wid}, span, k - 1)
        prepared.append((it, carrier, gold, hit, distractors, gold.method))
    slots = gold_slots({it["position_id"]: len(d) + 1 for it, _, gold, _, d, _ in prepared if gold is not None},
                       seed)

    cache_rows, summary = [], []
    for it, carrier, gold, hit, distractors, method in prepared:
        pid = it["position_id"]
        row = dict.fromkeys(SUMMARY_FIELDS, "") | {"position_id": pid, "id": it["id"], "split": it["split"],
                                                   "region": it["region"], "method": method}
        if carrier is not None:
            row["gold_webpage_id"] = int(carrier["webpage_id"])
        if gold is None:
            summary.append(row)
            continue
        ordered = [dict(webpage_id=int(h["webpage_id"]), score=float(h.get("score") or 0.0),
                        text=str(h.get("snippet_zh") or ""), uri=h.get("uri"), published_at=h.get("published_at"),
                        source=h.get("source"), origin="qdrant") for h in distractors]
        ordered.insert(slots[pid] - 1, dict(
            webpage_id=gold.webpage_id, score=gold_score(gold, hit), text=gold.text, urn_uuid=carrier.get("urn_uuid"),
            uri=carrier.get("uri"), published_at=carrier.get("published_at"), source=carrier.get("source"),
            origin="oracle"))
        contexts = [RetrievedContext(rank=r, **c).to_dict() for r, c in enumerate(ordered, 1)]
        cache_rows.append({"question_id": pid, "retrieved_at": it["top20"].get("checked_at"), "contexts": contexts})
        span_n = normalize(carrier["evidence_span_zh"])[0]
        row |= {
            "gold_is_source": int(gold.webpage_id == it["source"]), "overlap": round(gold.overlap, 4),
            "gold_chunk": "" if gold.chunk is None else gold.chunk, "gold_chars": len(gold.text),
            "gold_rank": slots[pid], "top20_rank": int(hit["rank"]) if hit is not None else "",
            "top20_has_evidence": int(hit is not None and span_n in normalize(hit.get("snippet_zh"))[0]),
            "n_distractors": len(distractors), "distractor_ids": ";".join(str(h["webpage_id"]) for h in distractors),
        }
        summary.append(row)
    return cache_rows, summary, sorted(set(used))


def counts(summary: Sequence[Mapping], k: int = K) -> dict:
    """Счётчики для манифеста и сообщения: способы, позиции, дистракторы, золотой документ в топ-20."""
    ok = [r for r in summary if r["method"] in METHODS]
    ranks = [int(r["top20_rank"]) for r in ok if r["top20_rank"] != ""]
    return {
        "answerable": len(summary),
        "written": len(ok),
        "methods": dict(sorted(Counter(r["method"] for r in summary).items())),
        "gold_rank": {str(j): sum(int(r["gold_rank"]) == j for r in ok) for j in range(1, k + 1)},
        "n_distractors": {str(n): c for n, c in sorted(Counter(int(r["n_distractors"]) for r in ok).items())},
        "gold_is_source": sum(int(r["gold_is_source"]) for r in ok),
        "gold_in_top20": len(ranks),
        "gold_in_top5": sum(r <= k for r in ranks),
        "top20_has_evidence": sum(int(r["top20_has_evidence"]) for r in ok),
        "overlap_below_1": sum(float(r["overlap"]) < 1 for r in ok),
    }


# --- манифест --------------------------------------------------------------------------------

def rel(path: Path) -> str:
    """Путь относительно корня репозитория (вне репозитория — как есть)."""
    try:
        return str(Path(path).resolve().relative_to(REPO_ROOT))
    except ValueError:
        return str(path)


def files_digest(paths: Iterable[Path]) -> str:
    """sha256 строк «имя sha256» по файлам (по имени) — отпечаток каталога входов одной строкой манифеста."""
    lines = sorted(f"{Path(p).name} {sha256(Path(p))}\n" for p in paths)
    return hashlib.sha256("".join(lines).encode("utf-8")).hexdigest()


def hf_snapshot(repo_id: str, revision: str | None = None) -> str | None:
    """Коммит модели в локальном кэше Hugging Face (имя каталога ``snapshots/<commit>``) без обращения к сети;
    ``None``, если модели в кэше нет."""
    try:
        from huggingface_hub import try_to_load_from_cache

        found = try_to_load_from_cache(repo_id, "config.json", revision=revision)
    except Exception:  # noqa: BLE001 — манифест пишется и без ревизии
        return None
    return Path(found).parent.name if isinstance(found, str) else None


def write_manifest(path: Path, stage: str, command: str, params: Mapping, inputs: Sequence[tuple[Path, bool]],
                   outputs: Sequence[tuple[Path, bool]], extra_inputs: Sequence[Mapping] = (),
                   counts: Mapping | None = None, packages: Sequence[str] = ()) -> Path:
    """Добавляет или заменяет запись этапа ``stage`` в небольшом манифесте ``path``: команда, время
    (``SOURCE_DATE_EPOCH``, если задана), git sha, параметры, входы и выходы с sha256 и признаком публичности,
    счётчики, версии Python и пакетов. Закрытые файлы не публикуются, их sha256 позволяет сверить повтор."""
    from code.prelim.manifest import _git, _now

    versions = {"python": platform.python_version()}
    for name in packages:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    path = Path(path)
    data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    data[stage] = {
        "command": command,
        "created_at": _now(),
        "git_sha": _git("rev-parse", "HEAD"),
        "git_dirty": bool(_git("status", "--porcelain", "--", "code")),
        "params": dict(params),
        "inputs": [{"path": rel(p), "public": public, "sha256": sha256(p) if Path(p).exists() else None}
                   for p, public in inputs] + [dict(e) for e in extra_inputs],
        "outputs": [{"path": rel(p), "public": public, "sha256": sha256(p)} for p, public in outputs],
        "counts": dict(counts or {}),
        "versions": versions,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return path


# --- запуск ----------------------------------------------------------------------------------

def run(golden_dir: Path = GOLDEN_DIR, drafts: Sequence[Path] = DRAFTS, top20: Sequence[Path] = TOP20,
        documents_dir: Path = DOCUMENTS_DIR, out: Path = OUT_PATH, summary_csv: Path = SUMMARY_CSV,
        manifest: Path = MANIFEST_PATH, *, seed: int = SEED, k: int = K, min_overlap: float = MIN_OVERLAP,
        size: int = WINDOW_CHARS, command: str = COMMAND) -> dict:
    """Собирает контексты оракула, пишет кэш, сводку и манифест; возвращает счётчики."""
    golden_dir, out, summary_csv = Path(golden_dir), Path(out), Path(summary_csv)
    items = answerable_items(golden_dir, drafts, top20)
    cache_rows, summary, used = build(items, documents_dir, seed=seed, k=k, min_overlap=min_overlap, size=size)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in cache_rows), encoding="utf-8")
    write_csv(summary, summary_csv)
    stats = counts(summary, k)
    write_manifest(
        manifest, "oracle_contexts", command,
        {"seed": seed, "k": k, "min_overlap": min_overlap, "window_chars": size, "min_block": MIN_BLOCK},
        [(golden_dir / "golden_set.jsonl", True), (golden_dir / "positions.jsonl", True),
         *[(Path(p), True) for p in drafts], *[(Path(p), False) for p in top20]],
        [(out, False), (summary_csv, True)],
        extra_inputs=[{"path": rel(Path(documents_dir)), "public": False, "files": len(used),
                       "sha256": files_digest(used), "note": "sha256 строк «имя sha256» использованных документов"}],
        counts=stats,
    )
    return stats


def _path(value: str) -> Path:
    return REPO_ROOT / value


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog=COMMAND, description=__doc__.splitlines()[0])
    parser.add_argument("--golden-dir", type=_path, default=GOLDEN_DIR)
    parser.add_argument("--top20", type=_path, nargs="+", default=list(TOP20), help="кэши топ-20 (первый побеждает)")
    parser.add_argument("--documents", type=_path, default=DOCUMENTS_DIR)
    parser.add_argument("--out", type=_path, default=OUT_PATH)
    parser.add_argument("--summary", type=_path, default=SUMMARY_CSV)
    parser.add_argument("--manifest", type=_path, default=MANIFEST_PATH)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--k", type=int, default=K, help="фрагментов в контексте (золотой и k − 1 дистракторов)")
    parser.add_argument("--min-overlap", type=float, default=MIN_OVERLAP)
    parser.add_argument("--window-chars", type=int, default=WINDOW_CHARS)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    args = build_parser().parse_args(argv)
    stats = run(args.golden_dir, DRAFTS, args.top20, args.documents, args.out, args.summary, args.manifest,
                seed=args.seed, k=args.k, min_overlap=args.min_overlap, size=args.window_chars,
                command=" ".join([COMMAND, *argv]))
    print(json.dumps(stats, ensure_ascii=False))
    lost = stats["answerable"] - stats["written"]
    if lost:
        print(f"без золотого фрагмента: {lost} записей (столбец method в {rel(args.summary)})", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
