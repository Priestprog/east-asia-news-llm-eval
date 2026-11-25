r"""Диагностика строк Sumi (ADR-033a, п. 2): веб-выдача, переводчик запроса и ссылки ответа.

По записям ``generations.jsonl`` прогона (последняя запись на пару «позиция, система») на разбиении ``split``:

* для каждой строки Sumi — число ответов ``n``, ответов со статусом ``ok`` (``n_ok``), ответов с непустой
  веб-выдачей (``n_web > 0``: ``web_nonempty`` и доля ``web_nonempty_share``), среднее число веб-страниц
  ``mean_n_web``, ответов хотя бы с одной неразрешённой ссылкой (``unresolved`` и доля ``unresolved_share``);
* для пары строк (``system_id = sumi``) — число вопросов с ответами обеих строк ``n_pairs`` и число и доля вопросов,
  у которых переведённый бэкендом запрос в двух режимах различается: как строка (``query_differ``,
  ``query_differ_share``) и после удаления пробелов и знаков препинания без учёта регистра (``query_differ_norm``,
  ``query_differ_norm_share``); пары, где запроса нет хотя бы у одной строки, — ``query_missing``. Переводчик Sumi
  работает при temperature 0,7, и снаружи она не задаётся (docs/systems.md, §2).

В таблицу попадают только счётчики, без переведённых запросов и текстов: ``results/tables/sumi_diagnostics.csv``
(столбцы ``system_id``, ``quantity``, ``value``); ``code.eval.make_tables`` переносит их в ``numbers.tex`` как
``\resnum{diag/<system_id>/<quantity>}`` (доли — в процентах).

Запуск: ``python -m code.eval.sumi_diagnostics [--run-id full-v1.0] [--split test]`` (цель ``make sumi-diag``).
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path
from typing import Iterable, Mapping, Sequence

from code import REPO_ROOT

SYSTEMS = ("sumi__corpus", "sumi__web")
PAIR_ID = "sumi"
OUTPUT = Path("results/tables/sumi_diagnostics.csv")
FIELDS = ("system_id", "quantity", "value")
_NOISE = re.compile(r"[\W_]+", re.UNICODE)


def latest_records(records: Iterable[Mapping], systems: Sequence[str] = SYSTEMS) -> dict[tuple[str, str], Mapping]:
    """Последняя запись на пару (``position_id``, ``system_id``) среди строк ``systems``."""
    out: dict[tuple[str, str], Mapping] = {}
    for rec in records:
        if rec.get("system_id") in systems:
            out[(rec["position_id"], rec["system_id"])] = rec
    return out


def normalize_query(text: str) -> str:
    """Запрос без пробелов и знаков препинания, без учёта регистра: различие только в них не считается."""
    return _NOISE.sub("", text).casefold()


def _share(k: int, n: int) -> float | None:
    return round(k / n, 6) if n else None


def diagnostics(records: Iterable[Mapping], split: str = "test") -> list[dict]:
    """Строки ``system_id, quantity, value`` (см. докстринг модуля)."""
    latest = {key: rec for key, rec in latest_records(records).items() if rec.get("split") == split}
    rows: list[dict] = []

    def put(system_id: str, quantity: str, value) -> None:
        rows.append({"system_id": system_id, "quantity": quantity, "value": value})

    for sid in SYSTEMS:
        recs = [rec for (_, s), rec in sorted(latest.items()) if s == sid]
        info = [rec.get("sumi") or {} for rec in recs]
        n = len(recs)
        n_web = [int(i.get("n_web") or 0) for i in info]
        web = sum(1 for x in n_web if x > 0)
        unresolved = sum(1 for i in info if int(i.get("n_unresolved_citations") or 0) > 0)
        put(sid, "n", n)
        put(sid, "n_ok", sum(1 for i in info if i.get("status") == "ok"))
        put(sid, "web_nonempty", web)
        put(sid, "web_nonempty_share", _share(web, n))
        put(sid, "mean_n_web", round(sum(n_web) / n, 6) if n else None)
        put(sid, "unresolved", unresolved)
        put(sid, "unresolved_share", _share(unresolved, n))
    positions = sorted({pid for pid, _ in latest})
    pairs = [(latest[(pid, SYSTEMS[0])], latest[(pid, SYSTEMS[1])]) for pid in positions
             if (pid, SYSTEMS[0]) in latest and (pid, SYSTEMS[1]) in latest]
    queries = [((a.get("sumi") or {}).get("translated_query"), (b.get("sumi") or {}).get("translated_query"))
               for a, b in pairs]
    complete = [(qa, qb) for qa, qb in queries if qa is not None and qb is not None]
    differ = sum(1 for qa, qb in complete if qa != qb)
    differ_norm = sum(1 for qa, qb in complete if normalize_query(qa) != normalize_query(qb))
    put(PAIR_ID, "n_pairs", len(pairs))
    put(PAIR_ID, "query_missing", len(pairs) - len(complete))
    put(PAIR_ID, "query_differ", differ)
    put(PAIR_ID, "query_differ_share", _share(differ, len(complete)))
    put(PAIR_ID, "query_differ_norm", differ_norm)
    put(PAIR_ID, "query_differ_norm_share", _share(differ_norm, len(complete)))
    return rows


def read_jsonl(path: Path) -> Iterable[dict]:
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                yield json.loads(line)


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
    parser.add_argument("--split", default="test", help="разбиение (test — главная таблица)")
    parser.add_argument("--out", default=str(OUTPUT))
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    gens = REPO_ROOT / "results" / "runs" / args.run_id / "generations.jsonl"
    rows = diagnostics(read_jsonl(gens), split=args.split)
    out = Path(args.out)
    path = write_csv(rows, out if out.is_absolute() else REPO_ROOT / out)
    for row in rows:
        print(f"  {row['system_id']}: {row['quantity']} = {row['value']}")
    print(f"  → {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
