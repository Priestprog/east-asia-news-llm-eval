r"""Сведение разметки трёх аннотаторов в итоговую запись (ADR-027) с решением эксперта по спорным позициям.

Правило включения (протокол разметки, §5): элемент входит в $G$, только если все $R = 3$ аннотатора согласны
по ключевым меткам:

* инвариантность — $\widehat{\mathrm{Inv}}(q) = \mathbb{I}[\sum_{r=1}^{R} z_r(q) = R]$;
* отвечаемость — все 1 (кандидат в $G^+$) или все 0 (кандидат в $G^{\bot}$).

Остальные метки берутся по большинству:

* ``question_type``, ``label``, ``category``, ``difficulty`` — мода; при трёх разных значениях элемент
  исключается.

Ответ (только $G^+$):

* нужны хотя бы два аннотатора, чьи канонические ответы совпадают — попарный токенный F1 $\ge 0.8$
  после нормализации (``agreement.answer_f1``: нижний регистр, без пунктуации, леммы; максимум по алиасам);
* канонический ответ — версия из совпавшей пары с наиболее полным списком алиасов;
* алиасы — объединение по всем трём аннотаторам;
* $S^*$ и evidence span — объединение версий совпавших аннотаторов ($S^*$); evidence span и дата-якорь при
  трёх разных значениях — от аннотатора, чей канонический ответ взят.

Контрольные динамические вопросы пилота (роль ``dynamic_control`` в черновиках: p-005, p-020, p-035, p-039,
p-058) — диагностика фильтра по построению: они исключаются из $G$ при любых голосах и решении эксперта
(причина ``control``); исход, который дал бы фильтр, сохраняется в ``control_outcome`` — включение контрольного
вопроса фильтром есть промах фильтра.

Спорные позиции (не единогласная инвариантность или отвечаемость) разметка на Яндекс Заданиях передавала
эксперту — четвёртому человеку, решение которого окончательно: «включить» — итоговые поля берутся из разметки
эксперта, «исключить» — позиция исключается с его причиной. Позиция с решением эксперта сводится по эксперту,
остальные — по правилу выше; иначе элемент исключается с указанием причины. Других решений вне правила и
ручных правок итоговых меток нет.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from itertools import combinations
from pathlib import Path
from typing import Sequence

from code import REPO_ROOT

MAJORITY_FIELDS = ("question_type", "label", "category", "difficulty")
F1_MIN = 0.8

# Причины исключения (поле ``reason`` итоговой записи)
EXCLUDED_BY_ANNOTATORS = "excluded_by_annotators"      # все трое: «меняется, исключить» (E1–E5)
INVARIANCE_DISAGREEMENT = "invariance_disagreement"    # нет единогласия по инвариантности
ANSWERABLE_DISAGREEMENT = "answerable_disagreement"    # нет единогласия по отвечаемости
LABEL_DISAGREEMENT = "label_disagreement"              # нет моды у question_type / label / category / difficulty
ANSWER_DISAGREEMENT = "answer_disagreement"            # нет пары с F1 ≥ 0.8
EXPERT_EXCLUDE = "expert_exclude"                      # спорная позиция, эксперт исключил
INCOMPLETE = "incomplete"                              # меньше трёх ответов
CONTROL = "control"                                    # контрольный динамический вопрос (диагностика фильтра)
DRAFTS = ("data/golden_set/v0.1-pilot/drafts.jsonl", "data/golden_set/drafts/drafts.jsonl")


def mode(values: Sequence) -> object | None:
    """Значение большинства (хотя бы два совпадения) среди непустых; ``None`` — большинства нет."""
    counts = Counter(v for v in values if v is not None)
    if not counts:
        return None
    value, c = counts.most_common(1)[0]
    return value if c >= 2 else None


def answer_variants(vote: dict) -> list[str]:
    """«Ответ + алиасы» аннотатора; пустой список, если ответа нет."""
    if not vote.get("answer_canonical_fixed"):
        return []
    return [vote["answer_canonical_fixed"], *(vote.get("answer_aliases_fixed") or [])]


def pair_f1(votes: Sequence[dict]) -> list[tuple[int, int, float]]:
    """Попарный F1 ответов ``(i, j, F1)`` по всем парам, у которых ответ есть у обоих."""
    from code.annotation.agreement import answer_f1

    out = []
    for i, j in combinations(range(len(votes)), 2):
        f = answer_f1(answer_variants(votes[i]), answer_variants(votes[j]))
        if f is not None:
            out.append((i, j, f))
    return out


def include_item(votes: Sequence[dict], f1_min: float = F1_MIN) -> tuple[bool, str]:
    """Решение по одному элементу: ``(включить, причина исключения или "")`` по правилу модуля."""
    if len(votes) < 3:
        return False, INCOMPLETE
    z = [v.get("time_invariant") for v in votes]
    if all(x == 0 for x in z):
        return False, EXCLUDED_BY_ANNOTATORS
    if not all(x == 1 for x in z):
        return False, INVARIANCE_DISAGREEMENT
    ans = {v.get("answerable") for v in votes}
    if len(ans) != 1 or ans - {0, 1}:
        return False, ANSWERABLE_DISAGREEMENT
    for field in MAJORITY_FIELDS:
        if mode([v.get(field) for v in votes]) is None:
            return False, f"{LABEL_DISAGREEMENT}:{field}"
    if ans == {1} and merge_answers(votes, f1_min) is None:
        return False, ANSWER_DISAGREEMENT
    return True, ""


def merge_answers(votes: Sequence[dict], f1_min: float = F1_MIN) -> dict | None:
    """Канонический ответ и алиасы по совпавшей паре аннотаторов; ``None`` — совпавших ответов нет.

    Совпавшая пара — с наибольшим F1 среди пар с F1 $\\ge$ ``f1_min`` (ничья — первая по порядку); из неё
    берётся версия с более полным списком алиасов. Алиасы — объединение по всем аннотаторам без канонического.
    """
    pairs = [p for p in pair_f1(votes) if p[2] >= f1_min]
    if not pairs:
        return None
    i, j, f = max(pairs, key=lambda p: p[2])
    src = i if len(votes[i].get("answer_aliases_fixed") or []) >= len(votes[j].get("answer_aliases_fixed") or []) else j
    canonical = votes[src]["answer_canonical_fixed"]
    aliases, seen = [], {canonical}
    for v in [votes[src]] + [v for k, v in enumerate(votes) if k != src]:
        for a in v.get("answer_aliases_fixed") or []:
            if a not in seen:
                seen.add(a)
                aliases.append(a)
    return {"canonical": canonical, "aliases": aliases, "source": src, "agreeing": [i, j], "f1": f}


def merge_supporting(votes: Sequence[dict], agreeing: Sequence[int], source: int | None = None) -> dict:
    """$S^*$ и evidence span включённого элемента — объединение версий совпавших аннотаторов.

    $S^*$ — объединение ``supporting_ids`` в порядке появления (сначала аннотатор ``source``);
    evidence span — от ``source``, при пропуске — от другого совпавшего аннотатора.
    """
    order = ([source] if source is not None else []) + [k for k in agreeing if k != source]
    ids: list[int] = []
    for k in order:
        for w in votes[k].get("supporting_ids") or []:
            if w not in ids:
                ids.append(w)
    span = {}
    for key in ("evidence_span_ru", "evidence_span_zh"):
        span[key] = next((votes[k].get(key) for k in order if votes[k].get(key)), None)
    return {"supporting_ids": ids, **span}


def _by_mode_or(votes: Sequence[dict], field: str, fallback: int | None) -> object | None:
    value = mode([v.get(field) for v in votes])
    if value is None and fallback is not None:
        value = votes[fallback].get(field)
    return value


def aggregate_item(votes: Sequence[dict], expert: dict | None = None, f1_min: float = F1_MIN) -> dict:
    """Итоговая запись одной позиции: решение, причина, итоговые поля (у включённых) и следы голосования."""
    votes = list(votes)
    out: dict = {
        "draft_id": votes[0]["draft_id"] if votes else (expert or {}).get("draft_id"),
        "annotators": [v["annotator"] for v in votes],
        "votes": [v.get("time_invariant") for v in votes],
        "answerable_votes": [v.get("answerable") for v in votes],
        "exclusion_rules": [v.get("exclusion_rules") or [] for v in votes],
        "pair_f1": [[votes[i]["annotator"], votes[j]["annotator"], round(f, 4)] for i, j, f in pair_f1(votes)],
        "adjudicated": expert is not None,
        "expert": expert.get("expert") if expert else None,
        "submitted": max([v.get("submitted") or "" for v in votes] + [(expert or {}).get("submitted") or ""]) or None,
    }
    if expert is not None:
        if expert.get("decision") != "include":
            out.update(included=False, reason=EXPERT_EXCLUDE, detail=expert.get("exclusion_reason"))
            return out
        f = expert["final"]
        answerable = f.get("answerable")
        out.update(included=True, reason="", detail=None, answerable=answerable,
                   time_invariance_label=f.get("label"), anchor_date=f.get("anchor_date"),
                   question_type=f.get("question_type"), category=f.get("category"),
                   difficulty=f.get("difficulty"), answer_type=f.get("answer_type"),
                   requires_multi_doc=bool(f.get("requires_multi_doc")) if answerable == 1 else False,
                   answer_canonical=f.get("answer_canonical_fixed") if answerable == 1 else None,
                   answer_aliases=list(f.get("answer_aliases_fixed") or []) if answerable == 1 else [],
                   supporting_ids=list(f.get("supporting_ids") or []) if answerable == 1 else [],
                   evidence_span_ru=f.get("evidence_span_ru") if answerable == 1 else None,
                   evidence_span_zh=f.get("evidence_span_zh") if answerable == 1 else None,
                   answer_source="expert")
        return out

    ok, reason = include_item(votes, f1_min)
    if not ok:
        detail = None
        if reason == EXCLUDED_BY_ANNOTATORS:
            rules = Counter(r for v in votes for r in (v.get("exclusion_rules") or []))
            detail = ",".join(sorted(rules)) or None
        out.update(included=False, reason=reason, detail=detail)
        return out

    answerable = votes[0]["answerable"]
    fields = {f: mode([v.get(f) for v in votes]) for f in MAJORITY_FIELDS}
    if answerable == 1:
        ans = merge_answers(votes, f1_min)
        assert ans is not None
        src, agreeing = ans["source"], ans["agreeing"]
        sup = merge_supporting(votes, agreeing, src)
        multi = mode([v.get("requires_multi_doc") for v in votes])
        out.update(answer_canonical=ans["canonical"], answer_aliases=ans["aliases"],
                   answer_source=votes[src]["annotator"], answer_pair=[votes[k]["annotator"] for k in agreeing],
                   answer_pair_f1=round(ans["f1"], 4), requires_multi_doc=bool(multi), **sup)
    else:
        src = None
        out.update(answer_canonical=None, answer_aliases=[], answer_source=None, supporting_ids=[],
                   evidence_span_ru=None, evidence_span_zh=None, requires_multi_doc=False)
    out.update(included=True, reason="", detail=None, answerable=answerable,
               time_invariance_label=fields["label"], question_type=fields["question_type"],
               category=fields["category"], difficulty=fields["difficulty"],
               anchor_date=_by_mode_or(votes, "anchor_date", src if src is not None else 0),
               answer_type=_by_mode_or(votes, "answer_type", src if src is not None else 0))
    return out


def aggregate(annotations: Sequence[dict], expert_decisions: Sequence[dict] = (), f1_min: float = F1_MIN,
              controls: Sequence[str] = ()) -> list[dict]:
    """Все позиции: строки разметки (по три на позицию) и решения экспертов → итоговые записи по ``draft_id``.

    Позиции из ``controls`` исключаются с причиной ``control``; решение фильтра по ним — в ``control_outcome``.
    """
    controls = set(controls)
    by_unit: dict[str, list[dict]] = {}
    for a in annotations:
        by_unit.setdefault(a["draft_id"], []).append(a)
    experts = {d["draft_id"]: d for d in expert_decisions}
    out = []
    for unit in sorted(set(by_unit) | set(experts)):
        votes = sorted(by_unit.get(unit, []), key=lambda v: (len(v["annotator"]), v["annotator"]))
        item = aggregate_item(votes, experts.get(unit), f1_min)
        if unit in controls:
            item["control_outcome"] = {"included_by_filter": item["included"], "reason": item["reason"] or None}
            item.update(included=False, reason=CONTROL,
                        detail="промах фильтра: прошёл бы в выборку" if item["included"] else "исключён фильтром")
        out.append(item)
    return out


def control_positions(root: Path = REPO_ROOT) -> list[str]:
    """Позиции контрольных динамических вопросов (роль ``dynamic_control`` в черновиках)."""
    return sorted(d["position_id"] for path in DRAFTS for d in read_jsonl(root / path)
                  if d.get("role") == "dynamic_control")


def read_jsonl(path: str | Path) -> list[dict]:
    p = Path(path)
    if not p.exists():
        return []
    return [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default="code/configs/annotation_main.yaml")
    parser.add_argument("--annotations", default="data/golden_set/drafts/annotations.jsonl")
    parser.add_argument("--expert", default="data/golden_set/drafts/expert_decisions.jsonl")
    parser.add_argument("--out", default="data/golden_set/drafts/annotations_final.jsonl")
    parser.add_argument("--f1-min", type=float, default=F1_MIN)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    rows = aggregate(read_jsonl(REPO_ROOT / args.annotations), read_jsonl(REPO_ROOT / args.expert), args.f1_min,
                     controls=control_positions())
    out = REPO_ROOT / args.out
    out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    inc = [r for r in rows if r["included"]]
    reasons = Counter(r["reason"] for r in rows if not r["included"])
    print(f"{out.relative_to(REPO_ROOT)}: позиций {len(rows)}, включено {len(inc)} "
          f"(G+ {sum(r['answerable'] == 1 for r in inc)}, G⊥ {sum(r['answerable'] == 0 for r in inc)}; "
          f"по решению эксперта {sum(r['adjudicated'] for r in inc)}), исключено {len(rows) - len(inc)}: "
          + ", ".join(f"{k} — {v}" for k, v in sorted(reasons.items())))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
