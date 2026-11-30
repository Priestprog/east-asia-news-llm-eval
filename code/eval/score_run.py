r"""Оценка прогона детерминированными метриками и присоединение оценок судей (``make score-subset``, полный прогон).

Вход — ``results/runs/<run_id>/generations.jsonl`` (``code.eval.run_generation``) и, если есть, ``judge.jsonl``
того же каталога (``code.eval.run_judge``); эталон — Golden Set v1.0 при наличии (сопоставление по ``position_id``
через ``positions.jsonl``, записи вне v1.0 отбрасываются), иначе промежуточный эталон по единогласным ответам
аннотаторов (``reference_interim.jsonl`` каталога прогона, ``code.eval.subset``). Частичный прогон оценивается
так же: метрики системы считаются по имеющимся генерациям, сравнения — по общим вопросам пары. Прогон со
статусом ``running`` не оценивается без ``--allow-running``.

Соглашения (docs/metrics.md, контракт полного прогона):

* ответ перед EM, F1 и судьёй очищается ``code.eval.answer_clean.clean_answer`` (цитаты ``[N]``, ``(N)``,
  «(собственные знания)», скобки с оригинальным написанием); отказ $\hat a = \bot$ — строгий или мягкий детектор
  ``detect_refusal`` (оба флага сохраняются);
* генерация с ``failure`` ≠ ``null`` — сбой: худшее значение каждой метрики ($0$ по правильности и
  $\mathrm{CR}_{\mathrm{id}}$, $1 - \mathrm{FAR} = 0$ на $G^+$, $\mathrm{AR} = 0$ на $G^{\bot}$), отказом не считается,
  $\hat S = \varnothing$ ($\mathrm{CP}_{\mathrm{id}} = \mathrm{NA}$); у прогонов до контракта сбой восстанавливается
  по пустому ответу (``length_no_answer`` при ``finish_reason = length``, иначе ``empty``);
* на $G^+$ отказ даёт 0 по метрикам правильности; $\mathrm{CP}_{\mathrm{id}}$ учитывает неразрешённые номера
  цитат Sumi (``n_unresolved``) как ложные; $\mathrm{CR}_{\mathrm{id}}$ считается и относительно одного
  документа-источника черновика (``cr_id_source``);
* $m_J^{\mathrm{corr}}$ судьи $J$ — ``score``/5 из ``judge.jsonl``, если у пары есть строка этого судьи (иначе
  NA); поверх строки детерминированные правила — сбой и отказ → 0, попадание EM → 1; ``m_corr`` — среднее по
  доступным судьям J1, J2 без округления, при одном судье — его значение с флагом ``judge_flag``
  (``only_J1``/``only_J2``, ``no_judge`` — нет ни одного); судья, не оценивший систему, даёт NA по всей системе.
  Строки другого промпта (``judge_meta.json``) и прежних генераций пары не используются (``load_judgements``).

Выход в каталоге прогона:

* ``per_item.csv`` — по строке на (система, вопрос), все split'ы: метрики, флаги, задержка, токены,
  фактическая модель, очищенный и исходный текст ответа;
* ``summary.csv`` — по строке на систему на выбранном ``--split``: $n$, средние с 95%-м перцентильным
  бутстреп-интервалом ($B = 10^4$, seed 20260917), сбои, отказы (строгие / мягкие), медиана задержки;
* ``h3.csv`` — $H_3$: пары $(f_\rho^{(\ell)}, f_0^{(\ell)})$ по F1 и $m_J^{\mathrm{corr}}$ (Уилкоксон, ``zsplit``) и
  по EM, $1 - \mathrm{FAR}$ (точный Мак-Немар): $\bar\delta$ с парным бутстреп-интервалом, $p$, $p_{\mathrm{Holm}}$ по
  моделям прогона, $\Delta_{\mathrm{C}}$;
* ``summary.md`` — те же таблицы и оговорки.

С ``--publish`` поточечные оценки без текстов ответов и обоснований судей (``PUBLIC_COLUMNS``) записываются в
``results/tables/per_item_scores.csv``: строки систем этого прогона заменяются, остальные сохраняются.
"""

from __future__ import annotations

import argparse
import csv
import importlib
import json
import os
import statistics
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Mapping, Sequence

from code import REPO_ROOT, load_config
from code.eval.metrics_citation import citation_precision_id, citation_recall_id, strip_bracket_citations
from code.eval.metrics_reference import exact_match, token_f1
from code.eval.stats import bootstrap_mean_ci, compare_retrieval_gain
from code.eval.subset import build_interim_reference, read_jsonl

SUMMARY_METRICS = ("em", "f1", "bertscore_f1", "m_corr", "cp_id", "cr_id", "cr_id_source", "ar", "one_minus_far")
JUDGE_IDS = ("J1", "J2")
DEFAULT_GOLDEN = "data/golden_set/v1.0/golden_set.jsonl"
MODELS_CONFIG = "code/configs/models.yaml"
PER_ITEM_SCORES = "results/tables/per_item_scores.csv"
BERTSCORE_CACHE = "bertscore_cache.jsonl"
"""Кэш BERTScore-F1 пар (ответ, алиас) в каталоге прогона: ключ — sha256 настроек и текстов, тексты не хранятся."""
BERTSCORE_META = "bertscore_meta.json"
FAILURE_SHARE_FLAG = 0.05
"""Доля сбоев, выше которой система помечается в сводке (``flag_failures``)."""

SPECIAL_SYSTEMS = {
    "sumi__corpus": ("Sumi без поиска", "Sumi", "prod_api"),
    "sumi__web": ("Sumi с поиском", "Sumi", "prod_api"),
    "ext__chatgpt": ("ChatGPT", "OpenAI", "manual"),
}
"""Отображаемое имя, семейство и вид систем, идентификатор которых не содержит модели."""

PER_ITEM_COLUMNS = (
    "system_id", "model_id", "mode", "display", "family", "kind", "position_id", "split", "answerable",
    "failed", "failure_kind", "abstained", "refusal_strict", "refusal_soft", "empty_answer", "finish_reason",
    "em", "f1", "bertscore_f1", "m_corr", "m_corr_j1", "m_corr_j2", "judge_label_j1", "judge_label_j2", "judge_flag",
    "cp_id", "cr_id", "cr_id_source", "ar", "one_minus_far", "n_cited", "n_cited_not_shown", "n_unresolved",
    "latency_s", "server_s", "completion_tokens", "model_reported", "answer_plain", "answer_text",
)
"""Столбцы ``per_item.csv`` (тексты ответов — последние два)."""

PUBLIC_COLUMNS = (
    "run_id", "system_id", "model_id", "mode", "display", "family", "kind", "position_id", "split", "answerable",
    "failed", "failure_kind", "abstained", "refusal_strict", "refusal_soft", "empty_answer", "finish_reason",
    "em", "f1", "bertscore_f1", "m_corr", "m_corr_j1", "m_corr_j2", "judge_label_j1", "judge_label_j2", "judge_flag",
    "cp_id", "cr_id", "cr_id_source", "ar", "one_minus_far", "n_cited", "n_cited_not_shown", "n_unresolved",
    "latency_s", "server_s", "completion_tokens", "model_reported",
)
"""Белый список столбцов ``results/tables/per_item_scores.csv``: идентификаторы, оценки и флаги, без текстов."""


class RunStillRunningError(RuntimeError):
    """Прогон ещё идёт (``meta.status = running``): оценка дала бы устаревшую сводку."""


def load_generations(path: Path) -> list[dict]:
    """Последняя запись на пару (``position_id``, ``system_id``)."""
    latest: dict[tuple[str, str], dict] = {}
    for rec in read_jsonl(path):
        latest[(rec["position_id"], rec["system_id"])] = rec
    return list(latest.values())


def _resolve(path: str | Path) -> Path:
    p = Path(path)
    return p if p.is_absolute() else REPO_ROOT / p


def _golden_path(cfg: dict) -> Path:
    ref = (cfg.get("reference") or {}).get("golden_set") or (cfg.get("paths") or {}).get("golden_set")
    return _resolve(ref or DEFAULT_GOLDEN)


def _position_from_record(rec: dict) -> str | None:
    for value in (rec.get("position_id"), (rec.get("provenance") or {}).get("position_id"), rec.get("id")):
        if isinstance(value, str) and value[:2] in {"p-", "r-", "s-"}:
            return value
    return None


def golden_positions(golden_path: str | Path) -> dict[str, dict]:
    r"""Эталон Golden Set по ``position_id`` (соответствие ``id`` → ``position_id`` из ``positions.jsonl`` рядом с
    выборкой): $A^*_i$ — канонический ответ и алиасы, $S^*_i$ — ``supporting_docs``, документ-источник черновика
    ``provenance.draft.supporting_ids``, ``split``, тип вопроса, регион.

    Если у черновика нет документа-источника (в v1.0 — одна запись: черновик был без ответа, и все документы
    $S^*_i$ аннотаторы взяли из выдачи ретривера), ``source_ids`` пуст и ``cr_id_source`` = NA: первый документ
    $S^*_i$ пришёл из того же топ-20, смещение которого эта метрика и устраняет. Первый опорный документ
    подставляется только для записей вовсе без блока черновика."""
    golden_path = Path(golden_path)
    positions_file = golden_path.with_name("positions.jsonl")
    by_id = {r["id"]: r for r in read_jsonl(positions_file)} if positions_file.exists() else {}
    out: dict[str, dict] = {}
    for rec in read_jsonl(golden_path):
        pos = by_id.get(rec.get("id")) or {}
        pid = pos.get("position_id") or _position_from_record(rec)
        if not pid:
            continue
        answer = rec.get("answer") or {}
        answers = ([answer["canonical"]] + list(answer.get("aliases") or [])) if answer.get("canonical") else []
        docs = rec.get("supporting_docs") or []
        supporting = sorted(int(d["webpage_id"]) for d in docs)
        draft = (rec.get("provenance") or {}).get("draft") or {}
        if "supporting_ids" in draft:
            source = sorted(int(x) for x in draft.get("supporting_ids") or [])
        else:
            source = [int(d["webpage_id"]) for d in docs[:1]]
        out[pid] = {"position_id": pid, "id": rec.get("id"), "answerable": bool(rec.get("answerable")),
                    "answers": answers, "supporting_ids": supporting, "source_ids": source,
                    "split": rec.get("split"), "question_type": rec.get("question_type"),
                    "region": pos.get("region"), "source": f"golden_set:{rec.get('version')}:{rec.get('id')}"}
    return out


def load_reference(run_dir: Path, cfg: dict, source: str = "auto") -> tuple[dict[str, dict], str]:
    """Эталон по ``position_id`` и его происхождение (``golden_set`` | ``interim``)."""
    golden = _golden_path(cfg)
    use_golden = source == "golden" or (source == "auto" and golden.exists() and golden.stat().st_size > 0)
    if use_golden:
        refs = golden_positions(golden)
        try:
            shown = golden.relative_to(REPO_ROOT)
        except ValueError:
            shown = golden
        return refs, f"golden_set ({shown}; {len(refs)} позиций)"
    subset = read_jsonl(run_dir / "subset.jsonl")
    path = run_dir / "reference_interim.jsonl"
    rows = read_jsonl(path) if path.exists() else build_interim_reference(
        subset, REPO_ROOT / cfg["subset"]["assignments"])
    label = "interim (единогласные ответы трёх аннотаторов: объединение ответов и алиасов, S* — объединение supporting_ids)"
    return {r["position_id"]: r for r in rows}, label


def _timestamp(value) -> datetime | None:
    """Момент ISO 8601 (``created_at`` генерации и оценки); ``None``, если его нет или он не разбирается."""
    if not value:
        return None
    try:
        ts = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except ValueError:
        return None
    return ts if ts.tzinfo else ts.replace(tzinfo=timezone.utc)


def load_judgements(
    path: Path,
    prompt_sha256: str | None = None,
    current_inputs: Mapping[tuple[str, str], str] | None = None,
    generated_at: Mapping[tuple[str, str], str | None] | None = None,
) -> tuple[dict[tuple[str, str], dict[str, dict]], dict[str, set[str]]]:
    r"""Оценки судей: (``position_id``, ``system_id``) → {``judge_id``: строка ``judge.jsonl``} (последняя из
    действующих строк ключа) и ``system_id`` → судьи, оценившие систему. Судьи вне ``JUDGE_IDS`` пропускаются.

    Файл только дописывается, поэтому в нём остаются устаревшие строки, и они отбрасываются (как в
    ``code.eval.run_judge.current_judgments``):

    * ``prompt_sha256`` строки не совпадает с текущим промптом прогона (``judge_meta.json``) — оценка прежним
      промптом, например при калибровке на dev;
    * строка относится к прежней генерации пары (повтор сбоя ``--retry-failed``, дозапуск): ``input_sha256``
      строки не совпадает с входом судьи для последней генерации (``current_inputs``), а если вход построить
      нельзя или в строке его нет — строка старше генерации (``created_at``, ``generated_at``).
    """
    by_key: dict[tuple[str, str], dict[str, dict]] = {}
    judged: dict[str, set[str]] = defaultdict(set)
    if not path.exists():
        return by_key, judged
    skipped = duplicates = other_prompt = stale = 0
    for row in read_jsonl(path):
        jid = row.get("judge_id")
        if jid not in JUDGE_IDS:
            skipped += 1
            continue
        if prompt_sha256 and row.get("prompt_sha256") and row["prompt_sha256"] != prompt_sha256:
            other_prompt += 1
            continue
        key = (row["position_id"], row["system_id"])
        current = (current_inputs or {}).get(key)
        if current is not None and row.get("input_sha256"):
            if row["input_sha256"] != current:
                stale += 1
                continue
        else:
            made, judged_at = _timestamp((generated_at or {}).get(key)), _timestamp(row.get("created_at"))
            if made is not None and judged_at is not None and judged_at < made:
                stale += 1
                continue
        slot = by_key.setdefault(key, {})
        duplicates += jid in slot
        slot[jid] = row
        judged[row["system_id"]].add(jid)
    if skipped or duplicates or other_prompt or stale:
        print(f"  judge.jsonl: пропущено строк других судей {skipped}, другого промпта {other_prompt}, "
              f"прежних генераций {stale}; повторных оценок (взята последняя) {duplicates}")
    return by_key, judged


def judge_input_hashes(generations: Sequence[Mapping], golden_path: str | Path,
                       answer_max_chars: int | None = 8000) -> dict[tuple[str, str], str] | None:
    r"""sha256 входа судьи (``code.eval.judge.JudgeItem.input_sha256``) для каждой генерации — то, с чем сверяется
    ``input_sha256`` строк ``judge.jsonl``; ``None``, если модуль судьи недоступен (тогда сверка по времени).
    Генерации, для которых вход не строится (нет позиции в Golden Set), пропускаются."""
    try:
        from code.eval.judge import build_item
        from code.eval.run_judge import load_reference as judge_reference
    except ImportError:
        print("  code.eval.judge недоступен — актуальность оценок судей сверяется по времени записи")
        return None
    reference = judge_reference(golden_path)
    out: dict[tuple[str, str], str] = {}
    for rec in generations:
        golden = reference.get(rec["position_id"])
        if golden is None:
            continue
        try:
            out[(rec["position_id"], rec["system_id"])] = build_item(rec, golden, answer_max_chars).input_sha256()
        except (KeyError, TypeError, ValueError):
            continue
    return out


def _judge_meta(run_dir: Path) -> dict:
    """Блок судьи прогона (``judge_meta.json``, иначе ``meta.json``.``judge``): текущий промпт и настройки."""
    path = run_dir / "judge_meta.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8")) or {}
    meta = run_dir / "meta.json"
    if meta.exists():
        return (json.loads(meta.read_text(encoding="utf-8")) or {}).get("judge") or {}
    return {}


_REGISTRY: dict[str, dict[str, dict]] = {}


def load_model_registry(path: str | Path = MODELS_CONFIG) -> dict[str, dict]:
    """Реестр моделей ``code/configs/models.yaml`` по ``id`` (пустой, если файла нет)."""
    p = _resolve(path)
    key = str(p)
    if key not in _REGISTRY:
        entries: dict[str, dict] = {}
        if p.exists():
            entries = {m["id"]: m for m in (load_config(p).get("models") or []) if m.get("id")}
        _REGISTRY[key] = entries
    return _REGISTRY[key]


def system_labels(rec: dict, registry: Mapping[str, dict]) -> tuple[str, str, str]:
    """Отображаемое имя, семейство и вид системы: поля записи, затем особые системы, реестр моделей, идентификатор."""
    sid = rec["system_id"]
    special = SPECIAL_SYSTEMS.get(sid)
    entry = registry.get(rec.get("model_id") or "") or {}
    display = rec.get("display") or (special[0] if special else None) or entry.get("display") \
        or rec.get("model_id") or sid
    family = rec.get("family") or (special[1] if special else None) or entry.get("family") or ""
    kind = rec.get("kind") or (special[2] if special else None) or (
        "prod_api" if sid.startswith("sumi__") else "manual" if sid.startswith("ext__") else "openai_compat")
    return display, family, kind


class _FallbackCleaner:
    r"""Замена ``code.eval.answer_clean`` для прежних прогонов, пока модуль недоступен: снимаются только
    цитаты ``[webpage_id]``, отказ — строгое правило ``detect_abstention`` (мягкий детектор не применяется)."""

    @staticmethod
    def clean_answer(text: str) -> str:
        return strip_bracket_citations(text)

    @staticmethod
    def detect_refusal(text: str) -> dict:
        from code.systems.abstention import detect_abstention

        return {"strict": bool(detect_abstention(text)), "soft": False}


def _cleaner():
    """Модуль очистки ответа (импорт при вызове, чтобы тесты могли подменить его)."""
    try:
        return importlib.import_module("code.eval.answer_clean")
    except ImportError:
        print("  code.eval.answer_clean недоступен — только [webpage_id] и строгий отказ")
        return _FallbackCleaner


def failure_kind(rec: dict) -> str | None:
    r"""Вид сбоя генерации: поле ``failure``; для записей без него (прогоны до контракта) — пустой ответ
    (``length_no_answer`` при обрыве по длине, иначе ``empty``)."""
    if "failure" in rec:
        return rec["failure"] or None
    text = rec.get("answer_text")
    if text is None:
        text = rec.get("answer") or ""
    if not str(text).strip():
        return "length_no_answer" if rec.get("finish_reason") == "length" else "empty"
    return None


def n_unresolved(rec: dict) -> int:
    r"""Неразрешённые номера цитат (ссылки на веб-источники и «висящие» номера Sumi) — ложные
    в $\mathrm{CP}_{\mathrm{id}}$."""
    for holder in (rec.get("sumi") or {}, rec.get("raw") or {}, rec):
        for key in ("n_unresolved_citations", "n_unresolved"):
            if holder.get(key) is not None:
                return int(holder[key])
    return 0


def judge_values(rows: Mapping[str, dict], judged_by: set[str], answerable: bool, failed: bool, abstained: bool,
                 em: float | None) -> dict:
    r"""$m_J^{\mathrm{corr}}$ по судьям и жюри для одного ответа (на $G^{\bot}$ — только метки).

    Значение судьи определено, только если у пары есть его строка в ``judge.jsonl`` (судья пишет строку и для
    детерминированного шага), иначе NA: пара ещё не оценена или вне оценённого разбиения. Детерминированные
    правила поверх строки: сбой и отказ (строгий или мягкий) → 0, попадание EM → 1."""
    out = {"m_corr": None, "m_corr_j1": None, "m_corr_j2": None, "judge_flag": "",
           "judge_label_j1": (rows.get("J1") or {}).get("label"), "judge_label_j2": (rows.get("J2") or {}).get("label")}
    if not answerable or not judged_by:
        return out
    values = {}
    for jid in JUDGE_IDS:
        if jid not in judged_by or rows.get(jid) is None:
            values[jid] = None
        elif failed or abstained:
            values[jid] = 0.0
        elif em == 1.0:
            values[jid] = 1.0
        else:
            score = (rows.get(jid) or {}).get("score")
            values[jid] = None if score is None else float(score) / 5
    out["m_corr_j1"], out["m_corr_j2"] = values["J1"], values["J2"]
    known = [v for v in values.values() if v is not None]
    out["m_corr"] = sum(known) / len(known) if known else None
    if len(known) == 1:
        out["judge_flag"] = "only_J1" if values["J1"] is not None else "only_J2"
    elif not known:
        out["judge_flag"] = "no_judge"
    return out


def _server_seconds(rec: dict) -> float | None:
    t = (rec.get("raw") or {}).get("timings") or {}
    if "prompt_ms" in t and "predicted_ms" in t:
        return round((t["prompt_ms"] + t["predicted_ms"]) / 1000, 3)
    return None


def scoring_aliases(ref: Mapping, cleaner=None) -> list[str]:
    """Алиасы эталона для метрик по эталону: на $G^+$ — в тех же очищенных формах, что и у судьи (ADR-033b, п. 3)."""
    if not ref["answerable"]:
        return []
    aliases = list(ref["answers"])
    forms = getattr(cleaner or _cleaner(), "reference_forms", None)
    return list(forms(aliases)) if forms and aliases else aliases


def score_item(rec: dict, ref: dict, judge_rows: Mapping[str, dict] | None = None,
               judged_by: set[str] | frozenset = frozenset(), registry: Mapping[str, dict] | None = None,
               cleaner=None) -> dict:
    """Метрики одной генерации относительно эталона позиции (соглашения — в докстринге модуля)."""
    cleaner = cleaner or _cleaner()
    text = rec.get("answer_text")
    if text is None:
        text = rec.get("answer") or ""
    failure = failure_kind(rec)
    failed = failure is not None
    flags = {"strict": False, "soft": False} if failed else cleaner.detect_refusal(text)
    abstained = bool(flags["strict"] or flags["soft"]) and not failed
    plain = cleaner.clean_answer(text)
    scored = None if (abstained or failed) else plain
    answerable = bool(ref["answerable"])
    aliases = scoring_aliases(ref, cleaner)
    cited = set() if failed else set(rec.get("cited_ids") or [])
    supporting = set(ref["supporting_ids"]) if answerable else set()
    source = set(ref.get("source_ids") or []) if answerable else set()
    unresolved = 0 if failed else n_unresolved(rec)
    em = exact_match(scored, aliases) if answerable else None
    usage = rec.get("usage") or {}
    display, family, kind = system_labels(rec, registry if registry is not None else load_model_registry())
    row = {
        "system_id": rec["system_id"], "model_id": rec.get("model_id"), "mode": rec.get("mode"),
        "display": display, "family": family, "kind": kind,
        "position_id": rec["position_id"], "split": ref.get("split") or rec.get("split"),
        "answerable": int(answerable), "failed": int(failed), "failure_kind": failure,
        "abstained": int(abstained), "refusal_strict": int(bool(flags["strict"])),
        "refusal_soft": int(bool(flags["soft"])),
        "empty_answer": int(not str(text).strip()), "finish_reason": rec.get("finish_reason"),
        "em": em, "f1": token_f1(scored, aliases) if answerable else None,
        "bertscore_f1": None,  # считается батчем в fill_bertscore (флаг --bertscore)
    }
    row |= judge_values(judge_rows or {}, set(judged_by), answerable, failed, abstained, em)
    row |= {
        "cp_id": citation_precision_id(cited, supporting, n_unresolved=unresolved) if answerable else None,
        "cr_id": citation_recall_id(cited, supporting) if answerable else None,
        "cr_id_source": citation_recall_id(cited, source) if answerable and source else None,
        "ar": (0 if failed else int(abstained)) if not answerable else None,
        "one_minus_far": (0 if failed else 1 - int(abstained)) if answerable else None,
        "n_cited": len(cited),
        "n_cited_not_shown": len((rec.get("raw") or {}).get("cited_not_shown") or []),
        "n_unresolved": unresolved,
        "latency_s": rec.get("latency_s"),
        "server_s": _server_seconds(rec),
        "completion_tokens": usage.get("completion_tokens"),
        "model_reported": rec.get("model_reported"),
        "answer_plain": scored,
        "answer_text": text,
    }
    return {k: row[k] for k in PER_ITEM_COLUMNS}


def _hf_revision(model_type: str) -> str | None:
    """Коммит весов энкодера в локальном кэше Hugging Face (``refs/main``), если он там есть."""
    try:
        from huggingface_hub import constants
    except ImportError:
        return None
    ref = Path(constants.HF_HUB_CACHE) / f"models--{model_type.replace('/', '--')}" / "refs" / "main"
    return ref.read_text(encoding="utf-8").strip() if ref.exists() else None


def fill_bertscore(rows: list[dict], refs: Mapping[str, dict], run_dir: Path, cleaner=None, scorer=None) -> dict:
    r"""BERTScore-F1 (docs/metrics.md, §5.3) в строках $G^+$: ответ после очистки, 0 при отказе и сбое.

    Пары (ответ, алиас) считаются один раз: значения копятся в ``bertscore_cache.jsonl`` каталога прогона
    (ключ — sha256 настроек ``bert_score`` и обоих текстов) после каждой части расчёта, поэтому прерванный расчёт
    продолжается с места остановки. Паспорт расчёта — ``bertscore_meta.json``."""
    from code.eval import metrics_reference as mr

    cleaner = cleaner or _cleaner()
    cache_path = run_dir / BERTSCORE_CACHE
    cache: dict[str, float] = {}
    if cache_path.exists():
        for line in cache_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                item = json.loads(line)
                cache[item["key"]] = float(item["f1"])
    known = set(cache)
    targets = [r for r in rows if r["answerable"]]

    def save_chunk(part: Mapping[str, float], done: int, total: int) -> None:
        with open(cache_path, "a", encoding="utf-8") as fh:      # кэш по ходу: прерванный расчёт продолжается
            fh.writelines(json.dumps({"key": k, "f1": v}) + "\n" for k, v in part.items())
        print(f"  BERTScore: {done}/{total} новых пар", flush=True)

    values = mr.bertscore_f1([r["answer_plain"] for r in targets],
                             [scoring_aliases(refs[r["position_id"]], cleaner) for r in targets],
                             scorer=scorer, cache=cache, on_chunk=save_chunk)
    for row, value in zip(targets, values, strict=True):
        row["bertscore_f1"] = value
    new = [k for k in cache if k not in known]
    if scorer is not None:
        passport = {"hash": getattr(scorer, "hash", None), "model_type": getattr(scorer, "model_type", None),
                    "model_revision": None, "device": str(getattr(scorer, "device", None))}
    else:
        passport = {"hash": mr.bertscore_hash(), "model_type": mr.BERTSCORE_MODEL,
                    "model_revision": _hf_revision(mr.BERTSCORE_MODEL), "device": mr.bertscore_device(),
                    "batch_size": int(os.environ.get("BERTSCORE_BATCH_SIZE") or 32)}
    versions = {}
    for pkg in ("bert-score", "transformers", "torch"):
        try:
            from importlib.metadata import version
            versions[pkg] = version(pkg)
        except Exception:  # noqa: BLE001 — пакета нет в окружении
            versions[pkg] = None
    meta = passport | {"packages": versions, "idf": False, "rescale_with_baseline": False,
                       "n_answers": len(targets), "n_pairs_cached": len(cache), "n_pairs_new": len(new),
                       "computed_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    (run_dir / BERTSCORE_META).write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"  BERTScore: {len(targets)} ответов на G+, новых пар {len(new)}, в кэше {len(cache)}")
    return meta


def _fmt(x: float | None, digits: int = 3) -> str:
    return "—" if x is None else f"{x:.{digits}f}"


def _system_sort_key(sid: str) -> tuple[str, str]:
    """Системы одной модели рядом; идентификаторы без ``__`` (например, особые системы) — по самому идентификатору."""
    return (sid.split("__", 1)[1] if "__" in sid else sid, sid)


def summarize(rows: list[dict], B: int, seed: int, significance_level: float) -> list[dict]:
    out = []
    for sid in sorted({r["system_id"] for r in rows}, key=_system_sort_key):
        sub = [r for r in rows if r["system_id"] == sid]
        row = {"system_id": sid, "model_id": sub[0]["model_id"], "mode": sub[0]["mode"],
               "display": sub[0].get("display"), "family": sub[0].get("family"), "kind": sub[0].get("kind"),
               "n": len(sub), "n_pos": sum(r["answerable"] for r in sub),
               "n_neg": sum(1 - r["answerable"] for r in sub)}
        for m in SUMMARY_METRICS:
            ci = bootstrap_mean_ci([r.get(m) for r in sub], B=B, significance_level=significance_level, seed=seed)
            row |= {f"{m}": ci.mean, f"{m}_ci_low": ci.ci_low, f"{m}_ci_high": ci.ci_high, f"{m}_n": ci.n}
        lat = [r["latency_s"] for r in sub if r["latency_s"] is not None]
        srv = [r["server_s"] for r in sub if r["server_s"] is not None]
        n_failed = sum(r.get("failed", 0) for r in sub)
        row |= {
            "latency_median_s": round(statistics.median(lat), 2) if lat else None,
            "server_median_s": round(statistics.median(srv), 2) if srv else None,
            "n_empty_answer": sum(r["empty_answer"] for r in sub),
            "n_finish_length": sum(1 for r in sub if r["finish_reason"] == "length"),
            "n_abstained": sum(r["abstained"] for r in sub),
            "n_refusal_strict": sum(r.get("refusal_strict", 0) for r in sub),
            "n_refusal_soft_only": sum(1 for r in sub if r.get("refusal_soft") and not r.get("refusal_strict")),
            "n_failed": n_failed,
            "failure_share": n_failed / len(sub),
            "flag_failures": int(n_failed / len(sub) > FAILURE_SHARE_FLAG),
            "n_unresolved": sum(r.get("n_unresolved", 0) for r in sub),
            "n_judge_single": sum(1 for r in sub if r.get("judge_flag") in ("only_J1", "only_J2")),
            "n_judge_missing": sum(1 for r in sub if r.get("judge_flag") == "no_judge"),
            "models_reported": ";".join(sorted({r["model_reported"] for r in sub if r["model_reported"]})),
        }
        out.append(row)
    return out


def h3_comparisons(rows: list[dict], B: int, seed: int, significance_level: float) -> list[dict]:
    metrics = ["f1", "em", "one_minus_far"]
    if any(r.get("m_corr") is not None for r in rows):
        metrics.insert(0, "m_corr")
    per: dict[str, dict[str, dict[str, float | None]]] = {}
    for m in metrics:
        per[m] = {}
        for r in rows:
            per[m].setdefault(r["system_id"], {})[r["position_id"]] = r.get(m)
    systems = {r["system_id"] for r in rows}
    pairs = sorted({(s, s.replace("f_rho__", "f_0__", 1)) for s in systems
                    if s.startswith("f_rho__") and s.replace("f_rho__", "f_0__", 1) in systems})
    out = []
    for metric in metrics:
        for row in compare_retrieval_gain(per[metric], metric, pairs, B=B, significance_level=significance_level,
                                          holm=True, seed=seed):
            out.append({"model_id": row["system"].split("__", 1)[1]} | row)
    return out


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    keys = list(rows[0].keys())
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def write_markdown(path: Path, run_id: str, meta: dict, ref_label: str, summary: list[dict], h3: list[dict],
                   expected_per_system: int, B: int, split: str = "all") -> None:
    def ci(row, m, d=3):
        if row[m] is None:
            return "—"
        return f"{row[m]:.{d}f} [{row[m + '_ci_low']:.{d}f}; {row[m + '_ci_high']:.{d}f}]"

    n_models = len({r["model_id"] for r in h3})
    positions = meta.get("subset") or meta.get("positions") or {}  # подвыборка или позиции полного прогона
    max_tokens = ((meta.get("config") or {}).get("generation") or {}).get("max_tokens")
    lines = [
        f"# Прогон {run_id}: {len(summary)} систем, split {split}",
        "",
        f"- Статус прогона: `{meta.get('status')}`; git `{meta.get('git_sha')}`; начало {meta.get('started_at')}, "
        f"окончание {meta.get('finished_at', '—')}; оценка {datetime.now(timezone.utc).isoformat(timespec='seconds')}.",
        f"- Позиции: `{positions.get('path')}` (sha256 `{(positions.get('sha256') or '')[:12]}…`), "
        f"{positions.get('n_by_role') or positions.get('n')}; на split {split} в прогоне {expected_per_system} позиций "
        "эталона.",
        f"- Эталон: {ref_label}.",
        f"- Промпты: {', '.join((meta.get('prompts') or {}).get('versions', {}).keys()) or '—'}; temperature 0, "
        "seed 20260917, "
        f"max_tokens {max_tokens if max_tokens is not None else 'по реестру моделей'}; блок рассуждений отброшен.",
        f"- Интервалы — перцентильный бутстреп 95 %, B = {B}, seed 20260917. Ответ очищен (цитаты, скобки с "
        "оригинальным написанием); отказ — строгий или мягкий детектор; сбой генерации — худшее значение каждой "
        "метрики. Сравнения систем — `make stats`.",
        "",
        "## Системы",
        "",
        "| система | n (G+/G⊥) | m_corr | EM | F1 | BERTScore | CP_id | CR_id | AR | 1−FAR | отказов (строгих / только мягких) | сбоев | "
        "пустых / обрезанных | медиана, с (клиент / сервер) |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in summary:
        lines.append(
            f"| `{r['system_id']}` | {r['n']} ({r['n_pos']}/{r['n_neg']}) | {ci(r, 'm_corr')} | {ci(r, 'em')} | "
            f"{ci(r, 'f1')} | {ci(r, 'bertscore_f1')} | {_fmt(r['cp_id'])} (n={r['cp_id_n']}) | {_fmt(r['cr_id'])} | {_fmt(r['ar'])} | "
            f"{_fmt(r['one_minus_far'])} | {r['n_abstained']} ({r['n_refusal_strict']} / {r['n_refusal_soft_only']}) | "
            f"{r['n_failed']}{' ⚑' if r['flag_failures'] else ''} | {r['n_empty_answer']} / {r['n_finish_length']} | "
            f"{_fmt(r['latency_median_s'], 1)} / {_fmt(r['server_median_s'], 1)} |")
    lines += [
        "",
        "CP_id не определена при Ŝ = ∅ (у f_0 всегда), поэтому n у CP_id — число ответов с цитатами на G+. "
        "AR — доля отказов на G⊥, 1−FAR — доля ответов (не отказов и не сбоев) на G+. "
        f"⚑ — сбоев больше {FAILURE_SHARE_FLAG:.0%}. m_corr — среднее судей J1, J2 (— если судьи не запускались). "
        "BERTScore — F1 по xlm-roberta-large без перемасштабирования (— если не считался: флаг --bertscore).",
        "",
        "## H3: f_ρ против f_0 той же модели",
        "",
        f"| модель | метрика | n | f_ρ | f_0 | δ̄ [95 % ДИ] | критерий | p | p_Holm ({n_models} моделей) | Δ_C |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in h3:
        delta = "—" if r["delta"] is None else f"{r['delta']:+.3f} [{r['ci_low']:+.3f}; {r['ci_high']:+.3f}]"
        lines.append(
            f"| {r['model_id']} | {r['metric']} | {r['n']} | {_fmt(r['mean_x'])} | {_fmt(r['mean_y'])} | {delta} | "
            f"{r['test'] or '—'} | {_fmt(r['p_value'], 4)} | {_fmt(r['p_holm'], 4)}{' *' if r.get('significant') else ''} | "
            f"{_fmt(r['cliffs_delta'])} |")
    lines += [
        "",
        "F1 и m_corr — критерий Уилкоксона знаковых рангов (zero_method=zsplit, двусторонний), EM и 1−FAR — точный "
        f"критерий Мак-Немара; поправка Холма внутри каждой метрики по {n_models} моделям; * — p_Holm < 0.05.",
        "",
        "## Фактические модели (поле model ответа)",
        "",
    ]
    for r in summary:
        lines.append(f"- `{r['system_id']}`: {r['models_reported']}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _public_cell(value) -> str:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "1" if value else "0"
    if isinstance(value, float):
        return repr(value)
    return str(value)


def publish_per_item(rows: Sequence[dict], run_id: str, path: str | Path = PER_ITEM_SCORES) -> Path:
    r"""Поточечные оценки без текстов в ``results/tables/per_item_scores.csv`` (столбцы ``PUBLIC_COLUMNS``).

    Строки этого прогона и систем, оценённых в нём, заменяются; строки других прогонов сохраняются; порядок —
    (``system_id``, ``position_id``), поэтому повторная публикация того же прогона даёт тот же файл."""
    path = _resolve(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    systems = {r["system_id"] for r in rows}
    kept: list[dict] = []
    if path.exists() and path.stat().st_size > 0:
        with open(path, newline="", encoding="utf-8") as fh:
            existing = list(csv.DictReader(fh))
        moved = sorted({r["system_id"] for r in existing if r["system_id"] in systems and r["run_id"] != run_id})
        if moved:
            print(f"  per_item_scores: системы {', '.join(moved)} заменены строками прогона {run_id}")
        kept = [{c: r.get(c, "") for c in PUBLIC_COLUMNS} for r in existing
                if r["run_id"] != run_id and r["system_id"] not in systems]
    new = [{c: _public_cell(run_id if c == "run_id" else r.get(c)) for c in PUBLIC_COLUMNS} for r in rows]
    merged = sorted(kept + new, key=lambda r: (r["system_id"], r["position_id"]))
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(PUBLIC_COLUMNS))
        writer.writeheader()
        writer.writerows(merged)
    return path


def _read_meta(run_dir: Path) -> dict:
    path = run_dir / "meta.json"
    if not path.exists():
        print(f"  нет {path.name}: статус прогона неизвестен")
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def score(run_id: str, config_path: str = "code/configs/run_subset.yaml", reference: str = "auto",
          B: int | None = None, split: str = "all", allow_running: bool = False, publish: bool = False,
          judge_path: str | Path | None = None, runs_dir: str | Path | None = None,
          publish_path: str | Path = PER_ITEM_SCORES, bertscore: bool = False, bertscore_scorer=None) -> Path:
    cfg = load_config(_resolve(config_path))
    run_dir = (_resolve(runs_dir) if runs_dir else REPO_ROOT / "results" / "runs") / run_id
    meta = _read_meta(run_dir)
    if meta.get("status") == "running" and not allow_running:
        raise RunStillRunningError(
            f"{run_id}: статус running — прогон не завершён; дождитесь окончания или укажите --allow-running")
    sc = cfg.get("scoring") or {}
    B = int(B or sc.get("B", 10000))
    seed = int(cfg.get("seed", 20260917))
    level = float(sc.get("significance_level", 0.05))
    refs, ref_label = load_reference(run_dir, cfg, reference)
    gens = load_generations(run_dir / "generations.jsonl")
    judge_file = _resolve(judge_path) if judge_path else run_dir / "judge.jsonl"
    judge_meta = _judge_meta(run_dir)
    current_inputs = None
    if judge_file.exists() and ref_label.startswith("golden_set"):
        max_chars = (judge_meta.get("settings") or {}).get("answer_max_chars", 8000)
        current_inputs = judge_input_hashes(gens, _golden_path(cfg), max_chars)
    judgements, judged_by = load_judgements(
        judge_file, prompt_sha256=judge_meta.get("prompt_sha256"), current_inputs=current_inputs,
        generated_at={(g["position_id"], g["system_id"]): g.get("created_at") for g in gens})
    registry = load_model_registry()
    cleaner = _cleaner()
    rows = [score_item(g, refs[g["position_id"]], judgements.get((g["position_id"], g["system_id"])),
                       judged_by.get(g["system_id"], set()), registry, cleaner)
            for g in gens if g["position_id"] in refs]
    if bertscore:
        fill_bertscore(rows, refs, run_dir, cleaner, scorer=bertscore_scorer)
    rows.sort(key=lambda r: (r["system_id"], r["position_id"]))
    selected = rows if split == "all" else [r for r in rows if r["split"] == split]
    expected = len({r["position_id"] for r in selected})
    summary = summarize(selected, B, seed, level)
    h3 = h3_comparisons(selected, B, seed, level)
    write_csv(run_dir / "per_item.csv", rows)
    write_csv(run_dir / "summary.csv", summary)
    write_csv(run_dir / "h3.csv", h3)
    write_markdown(run_dir / "summary.md", run_id, meta, ref_label, summary, h3, expected, B, split)
    print(f"{run_id}: {len(rows)} оценённых генераций, на split {split} — {len(selected)}; {len(summary)} систем; "
          f"эталон: {ref_label.split(' (')[0]}")
    print(f"  → {run_dir / 'summary.md'}, summary.csv, per_item.csv, h3.csv")
    if publish:
        out = publish_per_item(rows, run_id, publish_path)
        print(f"  → {out} (без текстов ответов)")
    return run_dir


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--config", default="code/configs/run_subset.yaml")
    parser.add_argument("--reference", choices=("auto", "golden", "interim"), default="auto",
                        help="auto — Golden Set v1.0 при наличии, иначе промежуточный эталон")
    parser.add_argument("--B", type=int, help="число бутстреп-повторов (по умолчанию scoring.B)")
    parser.add_argument("--split", choices=("all", "test", "dev"), default="all",
                        help="split сводки и H3 (per_item.csv и публикация — все позиции)")
    parser.add_argument("--allow-running", action="store_true", help="оценить прогон со статусом running")
    parser.add_argument("--judge", help="judge.jsonl (по умолчанию в каталоге прогона)")
    parser.add_argument("--bertscore", action="store_true",
                        help="посчитать BERTScore-F1 (xlm-roberta-large; кэш пар в каталоге прогона)")
    parser.add_argument("--publish", action="store_true",
                        help=f"записать поточечные оценки без текстов в {PER_ITEM_SCORES}")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        score(args.run_id, args.config, args.reference, args.B, split=args.split, allow_running=args.allow_running,
              publish=args.publish, judge_path=args.judge, bertscore=args.bertscore)
    except RunStillRunningError as exc:
        raise SystemExit(str(exc)) from exc
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
