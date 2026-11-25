r"""Сводка жюри для статьи (ADR-033b, пп. 3–4): работа судей, их согласие и воспроизводимость.

Читает оценки прогона, относящиеся к текущим генерациям и текущему промпту (``run_judge.current_judgments``:
sha256 промпта и обрезка ответа — из ``judge_meta.json``), на разбиении ``split``:

* по каждому судье (``judge_id`` = J1, J2): ``n`` — все оценки, ``n_called`` — оценки вызовом модели (без
  детерминированного прохода), ``n_na`` — оценки без метки, ``text_parsed`` и ``text_parsed_share`` — вызовы, ответ
  которых разобран из текста, потому что сервер отказался отвечать по JSON-схеме (``response_format = none``);
* воспроизводимость (повторная оценка seeded-выборки, ``judge_reliability.jsonl``) — с основной оценкой той же пары
  с тем же входом: ``rel_n``, ``rel_identical_label_share``, ``rel_cohen_kappa``, ``rel_identical_score_share``,
  ``rel_spearman_r`` (``judge.agreement_report``);
* согласие J1 и J2 (``judge_id`` = ``jury``) по задачам ``correctness`` ($G^+$) и ``abstention`` ($G^{\bot}$):
  ``<задача>_n``, ``<задача>_identical_label_share``, ``<задача>_cohen_kappa``, ``<задача>_spearman_r``,
  ``<задача>_mean_abs_score_diff`` (``judge.jury_agreement``; пары, оценённые обоими судьями вызовом).

В таблицу попадают только агрегаты, без текстов: ``results/tables/judge_summary.csv`` (столбцы ``judge_id``,
``quantity``, ``value``); ``code.eval.make_tables`` переносит их в ``numbers.tex`` как
``\resnum{judge/<judge_id>/<quantity>}`` (доли — в процентах, $\kappa$ и $r_S$ — с двумя знаками).

Запуск: ``python -m code.eval.judge_summary [--run-id full-v1.0] [--split test]`` (цель ``make judge-summary``).
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Mapping, Sequence

from code import REPO_ROOT

JUDGES = ("J1", "J2")
JURY_ID = "jury"
TASKS = ("correctness", "abstention")
OUTPUT = Path("results/tables/judge_summary.csv")
FIELDS = ("judge_id", "quantity", "value")
AGREEMENT_KEYS = ("n", "identical_label_share", "cohen_kappa", "spearman_r", "mean_abs_score_diff")
RELIABILITY_KEYS = ("n", "identical_label_share", "cohen_kappa", "identical_score_share", "spearman_r")


def _round(value):
    return round(value, 6) if isinstance(value, float) else value


def summarize(current: Mapping[tuple[str, str, str], Mapping], reruns: Mapping[tuple[str, str, str], Mapping],
              split: str = "test", judges: Sequence[str] = JUDGES) -> list[dict]:
    """Строки ``judge_id, quantity, value`` (см. докстринг модуля). ``current`` — действующие оценки по ключу
    (``position_id``, ``system_id``, ``judge_id``), ``reruns`` — повторные оценки по тому же ключу."""
    from code.eval.judge import agreement_report, jury_agreement

    rows = [r for r in current.values() if r.get("split") == split]
    out: list[dict] = []

    def put(judge_id: str, quantity: str, value) -> None:
        out.append({"judge_id": judge_id, "quantity": quantity, "value": _round(value)})

    for jid in judges:
        own = [r for r in rows if r.get("judge_id") == jid]
        called = [r for r in own if not r.get("deterministic")]
        parsed = sum(1 for r in called if r.get("response_format") == "none")
        put(jid, "n", len(own))
        put(jid, "n_called", len(called))
        put(jid, "n_na", sum(1 for r in own if r.get("label") is None))
        put(jid, "text_parsed", parsed)
        put(jid, "text_parsed_share", parsed / len(called) if called else None)
        first, second = [], []
        for key, again in sorted(reruns.items()):
            orig = current.get(key)
            if key[2] != jid or orig is None or orig.get("split") != split:
                continue
            if orig.get("input_sha256") != again.get("input_sha256"):
                continue
            first.append(orig)
            second.append(again)
        report = agreement_report(first, second)
        for k in RELIABILITY_KEYS:
            put(jid, f"rel_{k}", report.get(k))
    jury = jury_agreement(rows, list(judges))
    for task in TASKS:
        block = jury.get(task) or {}
        for k in AGREEMENT_KEYS:
            put(JURY_ID, f"{task}_{k}", block.get(k))
    return out


def write_csv(rows: Sequence[Mapping], path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=FIELDS, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: "" if row[k] is None else row[k] for k in FIELDS})
    return path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run-id", default="full-v1.0")
    parser.add_argument("--split", default="test", help="разбиение (test — основной отчёт)")
    parser.add_argument("--out", default=str(OUTPUT))
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    from code.eval import run_judge as rj

    args = build_parser().parse_args(argv)
    run_dir = REPO_ROOT / "results" / "runs" / args.run_id
    meta = json.loads((run_dir / rj.JUDGE_META_FILE).read_text(encoding="utf-8"))
    current = rj.current_judgments(run_dir)
    reruns = rj.load_judgments(run_dir / rj.RELIABILITY_FILE, meta.get("prompt_sha256"))
    rows = summarize(current, reruns, split=args.split)
    out = Path(args.out)
    path = write_csv(rows, out if out.is_absolute() else REPO_ROOT / out)
    for row in rows:
        print(f"  {row['judge_id']}: {row['quantity']} = {row['value']}")
    print(f"  → {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
