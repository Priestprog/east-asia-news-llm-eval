r"""Сводка жюри для статьи (ADR-033b, пп. 3–4): работа судей, их согласие и воспроизводимость.

Читает оценки прогона, относящиеся к текущим генерациям и текущему промпту (``run_judge.current_judgments``:
sha256 промпта и обрезка ответа — из ``judge_meta.json``), на разбиении ``split``:

* по каждому судье (``judge_id`` = J1, J2): ``n`` — все оценки, ``n_called`` — оценки вызовом модели (без
  детерминированного прохода), ``n_na`` — оценки без метки, ``text_parsed`` и ``text_parsed_share`` — вызовы, ответ
  которых разобран из текста, потому что сервер отказался отвечать по JSON-схеме (``response_format = none``);
* воспроизводимость — повторная оценка (``judge_reliability.jsonl``) пар текущей seeded-выборки (``current_sample``:
  та же выборка, что строит ``run_judge --reliability`` по всем системам разбиения) против основной оценки той же
  пары с тем же входом: ``rel_n``, ``rel_identical_label_share``, ``rel_cohen_kappa``, ``rel_identical_score_share``,
  ``rel_spearman_r`` (``judge.agreement_report``); ``rel_n_sample`` — размер выборки, ``rel_n_missing`` — пары
  выборки без пригодной повторной оценки (её нет, у неё другой вход судьи или у пары нет действующей основной
  оценки), ``rel_share`` = ``rel_n`` / ``n_called``. Повторные оценки пар вне текущей выборки (прежних выборок,
  построенных до добавления систем или генераций) не учитываются;
* согласие J1 и J2 (``judge_id`` = ``jury``) по задачам ``correctness`` ($G^+$) и ``abstention`` ($G^{\bot}$):
  ``<задача>_n``, ``<задача>_identical_label_share``, ``<задача>_cohen_kappa``, ``<задача>_spearman_r``,
  ``<задача>_mean_abs_score_diff`` (``judge.jury_agreement``; пары, оценённые обоими судьями вызовом).

Если sha256 текущей выборки не совпадает с ``reliability.sample_sha256`` в ``judge_meta.json`` или у судьи есть пары
выборки без пригодной повторной оценки, печатается предупреждение: повторную оценку нужно запустить для всех систем
и обоих судей (``make judge-reliability`` с пустым ``JUDGE_ARGS``). Таблица записывается и в этом случае.

В таблицу попадают только агрегаты, без текстов: ``results/tables/judge_summary.csv`` (столбцы ``judge_id``,
``quantity``, ``value``); ``code.eval.make_tables`` переносит их в ``numbers.tex`` как
``\resnum{judge/<judge_id>/<quantity>}`` (доли — в процентах, $\kappa$ и $r_S$ — с двумя знаками).

Запуск: ``python -m code.eval.judge_summary [--run-id full-v1.0] [--split test] [--judge-config …]``
(цель ``make judge-summary``).
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from code import REPO_ROOT, load_config

JUDGES = ("J1", "J2")
JURY_ID = "jury"
TASKS = ("correctness", "abstention")
OUTPUT = Path("results/tables/judge_summary.csv")
JUDGE_CONFIG = Path("code/configs/judge.yaml")
GOLDEN = "data/golden_set/v1.0/golden_set.jsonl"
FIELDS = ("judge_id", "quantity", "value")
AGREEMENT_KEYS = ("n", "identical_label_share", "cohen_kappa", "spearman_r", "mean_abs_score_diff")
RELIABILITY_KEYS = ("n", "identical_label_share", "cohen_kappa", "identical_score_share", "spearman_r")


def _round(value):
    return round(value, 6) if isinstance(value, float) else value


def summarize(current: Mapping[tuple[str, str, str], Mapping], reruns: Mapping[tuple[str, str, str], Mapping],
              split: str = "test", judges: Sequence[str] = JUDGES,
              sample_keys: Iterable[tuple[str, str]] | None = None) -> list[dict]:
    """Строки ``judge_id, quantity, value`` (см. докстринг модуля). ``current`` — действующие оценки по ключу
    (``position_id``, ``system_id``, ``judge_id``), ``reruns`` — повторные оценки по тому же ключу.

    ``sample_keys`` — пары (``position_id``, ``system_id``) текущей выборки повторной оценки (``current_sample``):
    воспроизводимость считается только по ним, и у каждого судьи добавляются ``rel_n_sample``, ``rel_n_missing`` и
    ``rel_share``. ``None`` — по всем повторным оценкам, у которых есть действующая основная оценка с тем же входом,
    без этих трёх величин."""
    from code.eval.judge import agreement_report, jury_agreement

    sample = None if sample_keys is None else {tuple(key) for key in sample_keys}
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
            if sample is not None and key[:2] not in sample:
                continue
            if orig.get("input_sha256") != again.get("input_sha256"):
                continue
            first.append(orig)
            second.append(again)
        report = agreement_report(first, second)
        for k in RELIABILITY_KEYS:
            put(jid, f"rel_{k}", report.get(k))
        if sample is not None:
            put(jid, "rel_n_sample", len(sample))
            put(jid, "rel_n_missing", len(sample) - len(first))      # пара с NA — не пропуск, хотя в rel_n не входит
            put(jid, "rel_share", report["n"] / len(called) if called else None)
    jury = jury_agreement(rows, list(judges))
    for task in TASKS:
        block = jury.get(task) or {}
        for k in AGREEMENT_KEYS:
            put(JURY_ID, f"{task}_{k}", block.get(k))
    return out


def current_sample(run_dir: str | Path, split: str, judge_config: Mapping[str, Any], meta: Mapping[str, Any],
                   golden_path: str | Path = GOLDEN) -> list:
    """Текущая seeded-выборка повторной оценки на разбиении ``split`` (список ``JudgeItem``) — та же, что строит
    ``run_judge.run(..., reliability=True)`` без ограничений (``make judge-reliability`` с пустым ``JUDGE_ARGS``):
    последние генерации прогона с позицией в Golden Set этого разбиения, все системы, без ``limit``; вход судьи — с
    обрезкой ответа ``settings.answer_max_chars`` из ``judge_meta.json`` (как в ``run_judge.current_judgments``);
    доля и seed — из раздела ``reliability`` конфигурации судьи. Блок ``reliability`` из ``judge_meta.json`` не
    используется: он описывает последний запуск, а тот мог быть ограничен системами или разбиением."""
    from code.eval import run_judge as rj

    settings = meta.get("settings") or {}
    answer_max_chars = settings["answer_max_chars"] if "answer_max_chars" in settings else 8000
    items, _ = rj.select_items(rj.load_generations(run_dir), rj.load_reference(rj._path(golden_path)), split,
                               systems=None, limit=None, answer_max_chars=answer_max_chars)
    rel_cfg = judge_config.get("reliability") or {}
    fraction = float(rel_cfg.get("fraction", 0.1))
    seed = int(rel_cfg.get("seed", judge_config.get("seed", 20260917)))
    return rj.reliability_sample(items, fraction, seed)


def stale_reasons(rows: Sequence[Mapping], sample_sha256: str, recorded_sha256: str | None) -> list[str]:
    """Почему воспроизводимость в сводке не охватывает текущую выборку (пустой список — охватывает): sha256 текущей
    выборки (``run_judge._sample_sha256``) не совпадает с ``reliability.sample_sha256`` из ``judge_meta.json`` (если
    он записан) или у судьи есть пары выборки без пригодной повторной оценки (``rel_n_missing`` > 0)."""
    reasons = []
    if recorded_sha256 and recorded_sha256 != sample_sha256:
        reasons.append(f"sha256 текущей выборки {sample_sha256[:12]}… не совпадает с judge_meta.json "
                       f"({recorded_sha256[:12]}…): последняя повторная оценка шла по другой выборке — с тех пор "
                       "изменился состав пар (системы, генерации) или запуск был ограничен --systems / --split")
    values = {(r["judge_id"], r["quantity"]): r["value"] for r in rows}
    for row in rows:
        if row["quantity"] == "rel_n_missing" and row["value"]:
            jid = row["judge_id"]
            reasons.append(f"{jid}: у {row['value']} из {values.get((jid, 'rel_n_sample'))} пар выборки нет "
                           "пригодной повторной оценки (нет строки в judge_reliability.jsonl, другой вход судьи или "
                           "нет действующей основной оценки)")
    return reasons


def print_stale_warning(reasons: Sequence[str]) -> None:
    """Громкое предупреждение в stderr: воспроизводимость (``rel_*``) посчитана не по всей текущей выборке. Сначала
    сбрасывается stdout, чтобы при выводе в файл или конвейер предупреждение шло после строк сводки."""
    sys.stdout.flush()
    bar = "!" * 100
    lines = [bar, "ПРЕДУПРЕЖДЕНИЕ: воспроизводимость судей (rel_*) не соответствует текущей выборке повторной оценки",
             *(f"  - {reason}" for reason in reasons),
             "  Повторите оценку для всех систем и обоих судей: make judge-reliability JUDGE_ARGS= "
             "(без --judges, --systems, --limit), затем make judge-summary.",
             "  Таблица записана, но rel_* в ней посчитаны только по парам выборки, у которых есть повторная оценка.",
             bar]
    print("\n".join(lines), file=sys.stderr, flush=True)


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
    parser.add_argument("--judge-config", default=str(JUDGE_CONFIG),
                        help="конфигурация судьи: доля и seed выборки повторной оценки (раздел reliability)")
    parser.add_argument("--out", default=str(OUTPUT))
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    from code.eval import run_judge as rj

    args = build_parser().parse_args(argv)
    run_dir = REPO_ROOT / "results" / "runs" / args.run_id
    meta = json.loads((run_dir / rj.JUDGE_META_FILE).read_text(encoding="utf-8"))
    current = rj.current_judgments(run_dir, GOLDEN)
    reruns = rj.load_judgments(run_dir / rj.RELIABILITY_FILE, meta.get("prompt_sha256"))
    sample = current_sample(run_dir, args.split, load_config(REPO_ROOT / args.judge_config), meta)
    rows = summarize(current, reruns, split=args.split, sample_keys={(it.position_id, it.system_id) for it in sample})
    out = Path(args.out)
    path = write_csv(rows, out if out.is_absolute() else REPO_ROOT / out)
    for row in rows:
        print(f"  {row['judge_id']}: {row['quantity']} = {row['value']}")
    print(f"  → {path}")
    sample_sha256 = rj._sample_sha256(sample)
    recorded = (meta.get("reliability") or {}).get("sample_sha256")
    print(f"  выборка повторной оценки ({args.split}): {len(sample)} пар, sha256 {sample_sha256[:12]}… "
          f"(в judge_meta.json: {recorded[:12] + '…' if recorded else 'нет'})")
    reasons = stale_reasons(rows, sample_sha256, recorded)
    if reasons:
        print_stale_warning(reasons)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
