r"""Подвыборка вопросов и эталон для предварительного прогона открытых систем (``make run-subset``).

Подвыборка строится по выгрузке заданий разметки (300 позиций × 3 аннотатора): берутся позиции,
где все три аннотатора отметили вопрос статическим (``invariance`` ≠ ``exclude``, список
исключений E1–E5 пуст) и единогласны по ``answerable``; из позиций 1/1/1 ($G^+$) и 0/0/0
($G^{\bot}$) отдельно выбирается по ``n`` записей генератором ``numpy.random.default_rng(seed)``
из отсортированного списка ``position_id``. Вопрос — черновик ``question_ru`` (аннотаторы его не правят).

Эталон для метрик:

* Golden Set v1.0, если файл уже собран: сопоставление по ``position_id``, записи подвыборки вне
  v1.0 отбрасываются, $G^+$/$G^{\bot}$ — по полю ``answerable`` v1.0;
* иначе промежуточный эталон по единогласным ответам: $A^*$ — объединение канонических ответов и
  алиасов трёх аннотаторов, $S^*$ — объединение их ``supporting_ids``.
"""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from pathlib import Path


def _lines(value: str | list | None) -> list[str]:
    if value is None:
        return []
    items = value if isinstance(value, list) else str(value).split("\n")
    return [str(v).strip() for v in items if str(v).strip()]


def load_assignments(path: str | Path) -> dict[str, dict]:
    """``position_id`` → ``{"question_ru": ..., "outputs": [output_values × 3]}`` из выгрузки заданий."""
    items = json.loads(Path(path).read_text(encoding="utf-8"))
    by_pos: dict[str, dict] = defaultdict(lambda: {"question_ru": None, "outputs": []})
    for item in items:
        task = item["tasks"][0]["input_values"]
        rec = by_pos[task["position_id"]]
        rec["question_ru"] = task["question_ru"]
        rec["outputs"].append(item["solutions"][0]["output_values"])
    return dict(by_pos)


def unanimous_role(outputs: list[dict]) -> str | None:
    """``answerable`` / ``unanswerable`` при единогласии трёх аннотаторов по статичности и отвечаемости, иначе ``None``."""
    if len(outputs) != 3:
        return None
    if any(o.get("invariance") == "exclude" or o.get("excl") for o in outputs):
        return None
    labels = {o.get("answerable") for o in outputs}
    if labels == {"1"}:
        return "answerable"
    if labels == {"0"}:
        return "unanswerable"
    return None


def interim_reference(outputs: list[dict]) -> dict:
    r"""Промежуточный эталон позиции: $A^*$ — канонические ответы и алиасы трёх аннотаторов, $S^*$ — объединение ``supporting_ids``."""
    answers: list[str] = []
    supporting: set[int] = set()
    for o in outputs:
        for a in _lines(o.get("answer")) + _lines(o.get("aliases")):
            if a not in answers:
                answers.append(a)
        supporting |= {int(x) for x in _lines(o.get("supporting_ids")) if x.isdigit()}
    return {"answers": answers, "supporting_ids": sorted(supporting)}


def build_subset(assignments_path: str | Path, n_answerable: int, n_unanswerable: int, seed: int) -> list[dict]:
    """Seeded-подвыборка: ``n_answerable`` позиций $G^+$ и ``n_unanswerable`` позиций $G^{\\bot}$ (единогласных)."""
    import numpy as np

    by_pos = load_assignments(assignments_path)
    pools: dict[str, list[str]] = {"answerable": [], "unanswerable": []}
    for pid in sorted(by_pos):
        role = unanimous_role(by_pos[pid]["outputs"])
        if role:
            pools[role].append(pid)
    rng = np.random.default_rng(seed)
    chosen: list[dict] = []
    for role, n in (("answerable", n_answerable), ("unanswerable", n_unanswerable)):
        pool = pools[role]
        if n > len(pool):
            raise ValueError(f"{role}: запрошено {n}, доступно {len(pool)}")
        picked = sorted(rng.choice(pool, size=n, replace=False).tolist())
        chosen += [{"position_id": pid, "role": role, "question_ru": by_pos[pid]["question_ru"],
                    "pool_size": len(pool)} for pid in picked]
    return chosen


def write_jsonl(path: str | Path, rows: list[dict]) -> str:
    """Пишет JSONL и возвращает sha256 файла."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    path.write_text(text, encoding="utf-8")
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def read_jsonl(path: str | Path) -> list[dict]:
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def file_sha256(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def build_interim_reference(subset: list[dict], assignments_path: str | Path) -> list[dict]:
    """Промежуточный эталон для позиций подвыборки (до заморозки Golden Set v1.0)."""
    by_pos = load_assignments(assignments_path)
    rows = []
    for item in subset:
        ref = interim_reference(by_pos[item["position_id"]]["outputs"])
        answerable = item["role"] == "answerable"
        rows.append({"position_id": item["position_id"], "answerable": answerable,
                     "answers": ref["answers"] if answerable else [],
                     "supporting_ids": ref["supporting_ids"] if answerable else [],
                     "source": "interim_unanimous_annotators"})
    return rows


def _golden_position_id(rec: dict) -> str | None:
    for value in (rec.get("position_id"), (rec.get("provenance") or {}).get("position_id"), rec.get("id")):
        if isinstance(value, str) and value[:2] in {"p-", "r-", "s-"}:
            return value
    return None


def golden_reference(golden_path: str | Path, subset: list[dict]) -> list[dict]:
    r"""Эталон из Golden Set v1.0 по ``position_id``: соответствие ``id`` → ``position_id`` из ``positions.jsonl``
    рядом с выборкой, иначе поля ``position_id``, ``provenance.position_id``, ``id``; запасной ключ — точный текст
    вопроса. Позиции подвыборки вне v1.0 отбрасываются."""
    records = read_jsonl(golden_path)
    positions_file = Path(golden_path).with_name("positions.jsonl")  # id записи → position_id (сборка v1.0)
    id_to_pid = {r["id"]: r["position_id"] for r in read_jsonl(positions_file)} if positions_file.exists() else {}
    by_pid: dict[str, dict] = {}
    by_question: dict[str, dict] = {}
    for rec in records:
        pid = id_to_pid.get(rec.get("id")) or _golden_position_id(rec)
        if pid:
            by_pid[pid] = rec
        q = (rec.get("question") or {}).get("ru")
        if q:
            by_question[q.strip()] = rec
    rows = []
    for item in subset:
        rec = by_pid.get(item["position_id"]) or by_question.get(item["question_ru"].strip())
        if rec is None:
            continue
        answer = rec.get("answer") or {}
        answers = [answer["canonical"]] + list(answer.get("aliases") or []) if answer else []
        rows.append({"position_id": item["position_id"], "answerable": bool(rec.get("answerable")),
                     "answers": answers,
                     "supporting_ids": sorted(int(d["webpage_id"]) for d in rec.get("supporting_docs") or []),
                     "source": f"golden_set:{rec.get('version')}:{rec.get('id')}"})
    return rows
