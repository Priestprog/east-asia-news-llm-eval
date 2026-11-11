r"""Построение пула из 300 черновиков эталонной выборки: что сделано и как устроен пул.

Все входы, кроме черновиков первой версии, лежат в репозитории: черновики основного раунда и пилота,
меню кандидатов ``draft-v2``, отобранные документы, состав снимка корпуса. Черновики первой версии
(``draft-v1``, отброшены из-за перекоса типов, ADR-026) хранятся только в закрытом кэше; из них публикуется
сводка по типам ``draft_v1_types.csv`` с sha256 исходного файла в манифесте, и при отсутствии кэша
используется она.

Таблицы в ``results/prelim/``:

* ``pool_types.csv`` — типы вопроса: первая версия, меню кандидатов (позиций, где тип был доступен),
  выбранные черновики основного раунда, пилот и весь пул;
* ``pool_composition.csv`` — доли регионов и годов публикации в снимке корпуса и в пуле;
* ``pool_checks.csv`` — автоматические проверки черновиков (дата в вопросе, дословная цитата, длина цитаты,
  формат даты-якоря, составной вопрос, маркеры правил исключения);
* ``pool_funnel.csv`` — воронка: документы снимка → позиции → кандидаты → черновики → записи → ответы.
"""

from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path

from code import REPO_ROOT
from code.audit.common import read_csv, write_csv
from code.prelim import RESULTS_DIR

TYPES = ("who", "what", "when", "where", "how_many", "which", "yes_no", "list")
V1_CSV = RESULTS_DIR / "draft_v1_types.csv"


def _jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def _v1_types(cfg: dict) -> dict[str, int]:
    src = REPO_ROOT / cfg["pool"]["drafts_v1"]
    if src.exists():
        counts = Counter(r["question_type"] for r in _jsonl(src))
        write_csv([{"question_type": t, "count": counts.get(t, 0)} for t in TYPES], V1_CSV)
    return {r["question_type"]: int(r["count"]) for r in read_csv(V1_CSV)}


def types_table(cfg: dict, main: list[dict], pilot: list[dict]) -> list[dict]:
    pc = cfg["pool"]
    v1 = _v1_types(cfg)
    menu = Counter()
    n_candidates = 0
    for row in _jsonl(REPO_ROOT / pc["candidates"]):
        cands = row.get("candidates") or []
        n_candidates += len(cands)
        for t in {c["question_type"] for c in cands}:
            menu[t] += 1
    sel = Counter(r["question_type"] for r in main)
    pil = Counter(r["question_type"] for r in pilot)
    rows = [{"question_type": t, "draft_v1": v1.get(t, 0), "menu_positions": menu[t], "selected_main": sel[t],
             "pilot": pil[t], "pool": sel[t] + pil[t]} for t in TYPES]
    rows.append({"question_type": "total", "draft_v1": sum(v1.values()), "menu_positions": n_candidates,
                 "selected_main": len(main), "pilot": len(pilot), "pool": len(main) + len(pilot)})
    return rows


def composition_table(cfg: dict, pool_docs: list[dict]) -> list[dict]:
    pc = cfg["pool"]
    region_of = {d: reg for reg, doms in pc["regions"].items() for d in doms}
    corpus_reg, corpus_year = Counter(), Counter()
    with open(REPO_ROOT / pc["corpus_counts"], encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            n = int(r["documents"])
            corpus_reg[region_of.get(r["netloc"], "другие")] += n
            corpus_year[r["month"][:4]] += n
    pool_reg = Counter(d["region"] for d in pool_docs)
    pool_year = Counter(str(d["published_at"])[:4] for d in pool_docs)
    total_c, total_p = sum(corpus_reg.values()), len(pool_docs)
    rows = []
    for dim, cc, pp in (("region", corpus_reg, pool_reg), ("year", corpus_year, pool_year)):
        for value in sorted(set(cc) | set(pp)):
            rows.append({"dimension": dim, "value": value, "corpus_docs": cc.get(value, 0),
                         "corpus_share": round(cc.get(value, 0) / total_c, 6), "pool_n": pp.get(value, 0),
                         "pool_share": round(pp.get(value, 0) / total_p, 6)})
    return rows


CHECKS = (
    ("date_in_question", "дата или период в формулировке вопроса", lambda c: bool(c.get("date_in_question"))),
    ("evidence_in_document", "цитата-свидетельство дословно есть в документе", lambda c: bool(c.get("evidence_in_document"))),
    ("evidence_len_ok", "цитата не длиннее 300 символов", lambda c: bool(c.get("evidence_len_ok"))),
    ("anchor_format_ok", "формат даты-якоря", lambda c: bool(c.get("anchor_format_ok"))),
    ("not_compound", "вопрос не составной", lambda c: not c.get("compound")),
    ("no_markers", "нет маркеров правил E1, E2, E4", lambda c: not c.get("markers")),
)


def checks_table(main: list[dict], pilot: list[dict]) -> list[dict]:
    rows = []
    for key, label, ok in CHECKS:
        rows.append({"check": key, "label": label,
                     "main_pass": sum(ok(r["checks"]) for r in main), "main_n": len(main),
                     "pilot_pass": sum(ok(r["checks"]) for r in pilot), "pilot_n": len(pilot),
                     "pilot_controls_n": sum(r["role"] == "dynamic_control" for r in pilot)})
    return rows


def funnel_table(cfg: dict, main: list[dict], pilot: list[dict], sampled: list[dict]) -> list[dict]:
    pc = cfg["pool"]
    meta = json.loads((REPO_ROOT / pc["corpus_meta"]).read_text(encoding="utf-8"))
    n_candidates = sum(len(r.get("candidates") or []) for r in _jsonl(REPO_ROOT / pc["candidates"]))
    roles = Counter(r["role"] for r in main + pilot)
    rows = [
        {"stage": "snapshot_documents", "label": "документов в снимке корпуса", "count": meta["N"]},
        {"stage": "positions_main", "label": "отобранных позиций (основные)",
         "count": sum(str(s["position_id"]).startswith("p-") for s in sampled)},
        {"stage": "positions_reserve", "label": "резервных позиций (r-)",
         "count": sum(str(s["position_id"]).startswith("r-") for s in sampled)},
        {"stage": "positions_seed_extra", "label": "добранных из seed pool (s-)",
         "count": sum(str(s["position_id"]).startswith("s-") for s in sampled)},
        {"stage": "replacements", "label": "замен документа непригодной позиции",
         "count": sum(bool(s.get("replaced_by")) for s in sampled)},
        {"stage": "candidates_v2", "label": "кандидатов в меню draft-v2", "count": n_candidates},
        {"stage": "drafts_main", "label": "черновиков основного раунда", "count": len(main)},
        {"stage": "drafts_pilot", "label": "черновиков пилота", "count": len(pilot)},
        {"stage": "pool_records", "label": "записей пула в Argilla", "count": len(main) + len(pilot)},
        {"stage": "pool_answerable", "label": "отвечаемых", "count": roles["answerable"]},
        {"stage": "pool_refusal", "label": "кандидатов в G⊥", "count": roles["unanswerable_candidate"]},
        {"stage": "pool_controls", "label": "контрольных динамических", "count": roles["dynamic_control"]},
        {"stage": "answers_needed", "label": "нужно ответов аннотаторов (3 на запись)", "count": 3 * (len(main) + len(pilot))},
    ]
    snap = REPO_ROOT / pc["progress_snapshot"]
    if snap.exists():
        prog = json.loads(snap.read_text(encoding="utf-8"))
        rows += [
            {"stage": "answers_submitted", "label": f"отправленных ответов на {prog['date']}", "count": prog["submitted"]},
            {"stage": "records_complete", "label": f"записей с тремя ответами на {prog['date']}", "count": prog["records_complete"]},
        ]
    return rows


def run(cfg: dict) -> list[Path]:
    pc = cfg["pool"]
    main = _jsonl(REPO_ROOT / pc["drafts_main"])
    pilot = _jsonl(REPO_ROOT / pc["drafts_pilot"])
    sampled = _jsonl(REPO_ROOT / pc["sampled"])
    by_doc = {str(s["webpage_id"]): s for s in sampled}
    pool_docs = [by_doc[str(r["webpage_id"])] for r in main + pilot]
    paths = [
        write_csv(types_table(cfg, main, pilot), RESULTS_DIR / "pool_types.csv"),
        write_csv(composition_table(cfg, pool_docs), RESULTS_DIR / "pool_composition.csv"),
        write_csv(checks_table(main, pilot), RESULTS_DIR / "pool_checks.csv"),
        write_csv(funnel_table(cfg, main, pilot, sampled), RESULTS_DIR / "pool_funnel.csv"),
    ]
    if (REPO_ROOT / pc["drafts_v1"]).exists():
        paths.append(V1_CSV)
    return paths


def inputs(cfg: dict) -> list[tuple[Path, bool]]:
    pc = cfg["pool"]
    out = [(REPO_ROOT / pc[k], True) for k in ("drafts_main", "drafts_pilot", "candidates", "sampled",
                                               "corpus_counts", "corpus_meta")]
    out.append((REPO_ROOT / pc["drafts_v1"], False))
    if (REPO_ROOT / pc["progress_snapshot"]).exists():
        out.append((REPO_ROOT / pc["progress_snapshot"], True))
    return out
