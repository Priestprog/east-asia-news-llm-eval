r"""Разметка на платформе Яндекс Задания: выгрузки заданий → строки ``annotations.jsonl`` и решения экспертов.

Разметка 300 позиций выполнена не в Argilla, а в Яндекс Заданиях: пул основной разметки (по три ответа на
позицию от любых трёх аннотаторов из пула A1–A15) и пул экспертной проверки спорных позиций (четвёртый
человек, решение которого окончательно). Выгрузки лежат в ``data/_private/yatasks/`` и в репозиторий не
входят: в них идентификаторы исполнителей платформы.

Модуль переводит выгрузки в те же строки, что ``argilla_tasks pull`` (контракт ``annotations.jsonl``:
``{"draft_id", "annotator", <поля normalize_response>, "problems"}``), и пишет решения экспертов отдельным
файлом. Идентификаторы исполнителей обезличиваются: аннотаторы — A1…A15 в порядке первого взятого задания
(``created``), эксперты — X1…X5 в том же порядке; исходные идентификаторы в выходные файлы не попадают.

Запуск: ``python -m code.annotation.yatasks`` (цель ``make golden``).
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path
from typing import Sequence

from code import REPO_ROOT
from code.annotation.argilla_tasks import normalize_response, validate_annotation

ASSIGNMENTS = "data/_private/yatasks/markup_yatasks_assignments.json"
EXPERT_ASSIGNMENTS = "data/_private/yatasks/markup_yatasks_expert_assignments.json"
OUT_ANNOTATIONS = "data/golden_set/drafts/annotations.jsonl"
OUT_EXPERT = "data/golden_set/drafts/expert_decisions.jsonl"


def _ts(value: str) -> datetime:
    return datetime.fromisoformat(value)


def minutes(assignment: dict) -> float | None:
    """Время выполнения задания в минутах: ``submitted − created``."""
    if not assignment.get("created") or not assignment.get("submitted"):
        return None
    return round((_ts(assignment["submitted"]) - _ts(assignment["created"])).total_seconds() / 60, 3)


def pseudonyms(assignments: Sequence[dict], prefix: str) -> dict[str, str]:
    """Обезличивание: исполнитель → ``<prefix><номер>`` в порядке первого ``created`` (ничьи — по идентификатору)."""
    first: dict[str, str] = {}
    for a in assignments:
        uid, created = a["user_id"], a["created"]
        if uid not in first or created < first[uid]:
            first[uid] = created
    order = sorted(first, key=lambda u: (first[u], u))
    return {uid: f"{prefix}{i}" for i, uid in enumerate(order, start=1)}


def annotation_row(assignment: dict, annotator: str) -> dict:
    """Одно задание основного пула → строка ``annotations.jsonl``."""
    task = assignment["tasks"][0]["input_values"]
    values = assignment["solutions"][0]["output_values"]
    row = {"draft_id": task["position_id"], "annotator": annotator, **normalize_response(values)}
    row["problems"] = validate_annotation(row)
    row["question_ru"] = task.get("question_ru")
    row["assignment_id"] = assignment["id"]
    row["created"] = assignment.get("created")
    row["submitted"] = assignment.get("submitted")
    row["minutes"] = minutes(assignment)
    return row


def expert_row(assignment: dict, expert: str, annotator_of: dict[str, str]) -> dict:
    """Одно задание экспертного пула → строка ``expert_decisions.jsonl``; ``final`` — итоговая разметка эксперта."""
    task = assignment["tasks"][0]["input_values"]
    values = assignment["solutions"][0]["output_values"]
    final = normalize_response(values)
    final["problems"] = validate_annotation(final)
    return {
        "draft_id": task["position_id"],
        "expert": expert,
        "decision": values.get("decision"),
        "exclusion_reason": (values.get("exclusion_reason") or "").strip() or None,
        "rationale": (values.get("rationale") or "").strip() or None,
        "dispute_reasons": list(task.get("dispute_reasons") or []),
        "reviewed_annotators": [annotator_of.get(m.get("assignment_id"), "?") for m in task.get("markup") or []],
        "question_ru": task.get("question_ru"),
        "assignment_id": assignment["id"],
        "created": assignment.get("created"),
        "submitted": assignment.get("submitted"),
        "minutes": minutes(assignment),
        "final": final,
    }


def convert(assignments: Sequence[dict], expert_assignments: Sequence[dict]) -> tuple[list[dict], list[dict]]:
    """Выгрузки → (строки разметки, решения экспертов), обезличенные и отсортированные."""
    accepted = [a for a in assignments if a.get("status") == "ACCEPTED"]
    names = pseudonyms(accepted, "A")
    rows = [annotation_row(a, names[a["user_id"]]) for a in accepted]
    rows.sort(key=lambda r: (r["draft_id"], int(r["annotator"][1:])))
    annotator_of = {r["assignment_id"]: r["annotator"] for r in rows}
    accepted_x = [a for a in expert_assignments if a.get("status") == "ACCEPTED"]
    experts = pseudonyms(accepted_x, "X")
    decisions = [expert_row(a, experts[a["user_id"]], annotator_of) for a in accepted_x]
    decisions.sort(key=lambda r: r["draft_id"])
    return rows, decisions


def write_jsonl(rows: Sequence[dict], path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    return path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--assignments", default=ASSIGNMENTS)
    parser.add_argument("--expert-assignments", default=EXPERT_ASSIGNMENTS)
    parser.add_argument("--out", default=OUT_ANNOTATIONS)
    parser.add_argument("--out-expert", default=OUT_EXPERT)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    src, src_x = REPO_ROOT / args.assignments, REPO_ROOT / args.expert_assignments
    if not src.exists():
        print(f"{args.assignments}: нет выгрузки (закрытые данные); используется готовый {args.out}")
        return 0
    assignments = json.loads(src.read_text(encoding="utf-8"))
    expert = json.loads(src_x.read_text(encoding="utf-8")) if src_x.exists() else []
    rows, decisions = convert(assignments, expert)
    out = write_jsonl(rows, REPO_ROOT / args.out)
    out_x = write_jsonl(decisions, REPO_ROOT / args.out_expert)
    annotators = sorted({r["annotator"] for r in rows}, key=lambda a: int(a[1:]))
    print(f"{out.relative_to(REPO_ROOT)}: ответов {len(rows)}, позиций {len({r['draft_id'] for r in rows})}, "
          f"аннотаторов {len(annotators)}; с замечаниями проверки: {sum(bool(r['problems']) for r in rows)}")
    print(f"{out_x.relative_to(REPO_ROOT)}: решений экспертов {len(decisions)} "
          f"(включить — {sum(d['decision'] == 'include' for d in decisions)}, "
          f"исключить — {sum(d['decision'] == 'exclude' for d in decisions)})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
