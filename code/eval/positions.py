r"""Позиции полного прогона и подвыборка $G_h$ для проверки ответов людьми (ADR-033a, пп. 6–7).

Вход — Golden Set v1.0 (``golden_set.jsonl``) и соответствие ``id`` → ``position_id``, ``region``
(``positions.jsonl`` рядом с ним). Выход:

* ``results/subsets/full-v1.0.jsonl`` — по строке на запись v1.0 (286): ``position_id, id, split,
  role`` (``answerable`` | ``unanswerable``), ``question_ru, question_type, region, gh, gh_wave, order``;
* ``results/subsets/gh-v1.jsonl`` — 100 позиций $G_h$: ``position_id, id, question_type, region, gh_wave``.

Оба файла публичны: в них только вопросы и метки, тексты корпуса не входят.

**Подвыборка $G_h$.** Пул — $G^+$ test-разбиения (235 записей), страты — ``question_type``. Размер страты
в $G_h$ ($n = 100$) — пропорциональное распределение методом наибольших остатков (Гамильтона):
$n_t = \lfloor n N_t / N \rfloor$, оставшиеся места — стратам с наибольшей дробной частью квоты
$n N_t / N$ (при равенстве — большей страте, затем по имени типа). Квоты считаются в рациональных числах.
Внутри страты записи упорядочены по ``id`` и переставлены генератором
``numpy.random.default_rng(20261122)`` (страты — по имени типа, по одной перестановке на страту);
в $G_h$ входят первые $n_t$ записей перестановки. Волна 1 — 60 из 100 с той же стратификацией:
$w_t$ — наибольшие остатки от $60\, n_t / 100$, в волну входят первые $w_t$ записей страты $G_h$;
волна 2 — остальные 40.

**Порядок прогона** (``order`` = 1, 2, …): волна 1, волна 2, затем остальные позиции — сначала test,
потом dev, внутри разбиения роли перемешаны равномерно. Записи вне $G_h$ каждой пары (разбиение, роль)
переставлены тем же генератором (после перестановок страт): test-$G^+$, test-$G^{\bot}$, dev-$G^+$,
dev-$G^{\bot}$. Перемешивание групп (типов вопроса внутри волны, ролей внутри разбиения) —
детерминированное «по наибольшему отставанию»: на шаге $i$ берётся группа с наибольшей разностью
$i N_g / N - k_g$ ($k_g$ — уже взято из группы), поэтому любой префикс списка близок к пропорциям
групп. Прерванный прогон поэтому покрывает сначала $G_h$, а затем test-разбиение без перекоса ролей.

Запуск: ``python -m code.eval.positions`` (перезапись файлов с другим содержимым — только с ``--force``).
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from fractions import Fraction
from pathlib import Path
from typing import Mapping, Sequence

from code import REPO_ROOT

GH_SEED = 20261122
GH_SIZE = 100
GH_WAVE1 = 60
GOLDEN_SET = "data/golden_set/v1.0/golden_set.jsonl"
POSITIONS_OUT = "results/subsets/full-v1.0.jsonl"
GH_OUT = "results/subsets/gh-v1.jsonl"
POSITION_FIELDS: tuple[str, ...] = ("position_id", "id", "split", "role", "question_ru", "question_type", "region",
                                    "gh", "gh_wave", "order")
GH_FIELDS: tuple[str, ...] = ("position_id", "id", "question_type", "region", "gh_wave")


def largest_remainder(counts: Mapping[str, int], total: int) -> dict[str, int]:
    r"""Пропорциональное распределение ``total`` мест по стратам с размерами ``counts`` (метод Гамильтона).

    $n_t = \lfloor q_t \rfloor$, $q_t = \mathrm{total} \cdot N_t / \sum N$; оставшиеся места получают страты
    с наибольшей дробной частью $q_t$, при равенстве — большая страта, затем меньшее имя.
    """
    size = sum(counts.values())
    if total < 0 or total > size:
        raise ValueError(f"нельзя распределить {total} мест по стратам общим размером {size}")
    if total == 0:
        return {k: 0 for k in counts}
    quotas = {k: Fraction(total * n, size) for k, n in counts.items()}
    alloc = {k: int(q) for k, q in quotas.items()}
    rest = total - sum(alloc.values())
    order = sorted(counts, key=lambda k: (-(quotas[k] - alloc[k]), -counts[k], k))
    for k in order[:rest]:
        alloc[k] += 1
    return alloc


def interleave(groups: Mapping[str, Sequence]) -> list:
    r"""Сливает группы так, чтобы каждый префикс был близок к их пропорциям.

    На шаге $i = 1, \dots, N$ берётся очередной элемент группы с наибольшим отставанием
    $i N_g / N - k_g$; при равенстве — большая группа, затем меньшее имя. Порядок внутри группы сохраняется.
    """
    total = sum(len(v) for v in groups.values())
    taken = {k: 0 for k in groups}
    out = []
    for i in range(1, total + 1):
        open_groups = [k for k in groups if taken[k] < len(groups[k])]
        best = min(open_groups, key=lambda k: (-(Fraction(i * len(groups[k]), total) - taken[k]), -len(groups[k]), k))
        out.append(groups[best][taken[best]])
        taken[best] += 1
    return out


def read_jsonl(path: str | Path) -> list[dict]:
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def load_records(golden_path: str | Path) -> list[dict]:
    """Записи v1.0 с ``position_id`` и ``region`` из ``positions.jsonl`` рядом с выборкой."""
    golden_path = Path(golden_path)
    mapping = {r["id"]: r for r in read_jsonl(golden_path.with_name("positions.jsonl"))}
    out = []
    for rec in read_jsonl(golden_path):
        pos = mapping.get(rec["id"])
        if pos is None:
            raise KeyError(f"{rec['id']}: нет в positions.jsonl")
        question = rec.get("question")
        out.append({
            "position_id": pos["position_id"],
            "id": rec["id"],
            "split": rec["split"],
            "role": "answerable" if rec.get("answerable") else "unanswerable",
            "question_ru": (question.get("ru") if isinstance(question, dict) else question).strip(),
            "question_type": rec.get("question_type"),
            "region": pos.get("region"),
        })
    return out


def build_positions(records: Sequence[dict], seed: int = GH_SEED, n_gh: int = GH_SIZE,
                    n_wave1: int = GH_WAVE1) -> list[dict]:
    """Строки ``full-v1.0.jsonl`` в порядке прогона (см. докстринг модуля)."""
    import numpy as np

    rng = np.random.default_rng(seed)
    by_id = {r["id"]: dict(r) for r in records}
    pool: dict[str, list[str]] = defaultdict(list)
    for r in sorted(records, key=lambda r: r["id"]):
        if r["split"] == "test" and r["role"] == "answerable":
            pool[r["question_type"]].append(r["id"])
    alloc = largest_remainder({t: len(ids) for t, ids in pool.items()}, n_gh)
    permuted = {t: [pool[t][i] for i in rng.permutation(len(pool[t]))] for t in sorted(pool)}
    chosen = {t: permuted[t][:alloc[t]] for t in sorted(pool)}
    wave_alloc = largest_remainder({t: len(ids) for t, ids in chosen.items()}, n_wave1)
    wave1 = interleave({t: chosen[t][:wave_alloc[t]] for t in sorted(chosen)})
    wave2 = interleave({t: chosen[t][wave_alloc[t]:] for t in sorted(chosen)})
    in_gh = set(wave1) | set(wave2)

    rest: list[str] = []
    for split in ("test", "dev"):
        groups = {}
        for role in ("answerable", "unanswerable"):
            ids = sorted(r["id"] for r in records if r["split"] == split and r["role"] == role and r["id"] not in in_gh)
            groups[role] = [ids[i] for i in rng.permutation(len(ids))]
        rest += interleave(groups)
    other = sorted(r["id"] for r in records if r["split"] not in ("test", "dev"))
    if other:
        raise ValueError(f"записи вне разбиений test/dev: {other[:5]}")

    rows = []
    for order, rid in enumerate(wave1 + wave2 + rest, start=1):
        row = by_id[rid]
        wave = 1 if rid in wave1 else 2 if rid in in_gh else None
        row.update({"gh": wave is not None, "gh_wave": wave, "order": order})
        rows.append({k: row[k] for k in POSITION_FIELDS})
    if len(rows) != len(records) or len({r["position_id"] for r in rows}) != len(rows):
        raise AssertionError("позиции потеряны или повторяются")
    return rows


def gh_rows(positions: Sequence[dict]) -> list[dict]:
    """Строки ``gh-v1.jsonl``: позиции $G_h$ в порядке прогона."""
    return [{k: r[k] for k in GH_FIELDS} for r in sorted(positions, key=lambda r: r["order"]) if r["gh"]]


def allocation_table(positions: Sequence[dict]) -> list[dict]:
    """Сводка по типам вопроса: пул test-$G^+$, $G_h$, волна 1, волна 2."""
    table: dict[str, dict] = defaultdict(lambda: {"pool": 0, "gh": 0, "wave1": 0, "wave2": 0})
    for r in positions:
        if r["split"] == "test" and r["role"] == "answerable":
            row = table[r["question_type"]]
            row["pool"] += 1
            row["gh"] += int(r["gh"])
            row["wave1"] += int(r["gh_wave"] == 1)
            row["wave2"] += int(r["gh_wave"] == 2)
    return [{"question_type": t} | table[t] for t in sorted(table)]


def _jsonl_text(rows: Sequence[dict]) -> str:
    return "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)


def write_if_changed(path: Path, rows: Sequence[dict], force: bool = False) -> str:
    """Пишет JSONL; существующий файл с другим содержимым перезаписывается только при ``force``."""
    text = _jsonl_text(rows)
    if path.exists() and path.read_text(encoding="utf-8") != text and not force:
        raise FileExistsError(f"{path} уже есть и отличается (выборка зафиксирована в ADR-033a); "
                              "перезапись — только с --force")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--golden-set", default=GOLDEN_SET)
    parser.add_argument("--out", default=POSITIONS_OUT)
    parser.add_argument("--gh-out", default=GH_OUT)
    parser.add_argument("--seed", type=int, default=GH_SEED)
    parser.add_argument("--n-gh", type=int, default=GH_SIZE)
    parser.add_argument("--n-wave1", type=int, default=GH_WAVE1)
    parser.add_argument("--force", action="store_true", help="перезаписать файлы с другим содержимым")
    args = parser.parse_args(argv)

    rows = build_positions(load_records(REPO_ROOT / args.golden_set), seed=args.seed, n_gh=args.n_gh,
                           n_wave1=args.n_wave1)
    sha_full = write_if_changed(REPO_ROOT / args.out, rows, force=args.force)
    sha_gh = write_if_changed(REPO_ROOT / args.gh_out, gh_rows(rows), force=args.force)
    print(f"{args.out}: {len(rows)} позиций, sha256 {sha_full}")
    print(f"{args.gh_out}: {sum(r['gh'] for r in rows)} позиций G_h, sha256 {sha_gh}")
    print("тип вопроса      пул  G_h  волна 1  волна 2")
    for t in allocation_table(rows):
        print(f"{t['question_type']:<14} {t['pool']:>5} {t['gh']:>4} {t['wave1']:>8} {t['wave2']:>8}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
