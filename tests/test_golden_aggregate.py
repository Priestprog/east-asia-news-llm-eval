"""Правило включения в эталонную выборку (протокол разметки, §5) и решение эксперта по спорным позициям."""

import pytest

from code.annotation import aggregate as ag
from code.annotation.build_golden_set import assign_split, unanimous_time_invariance
from code.annotation.golden_report import alpha_from_counts, kappa_from_counts, pi_g_adjudicated
from code.annotation.yatasks import pseudonyms


def vote(annotator, *, z=1, answerable=1, answer="Пекин", aliases=(), ids=(101,), qt="where", label="never_changing",
         category="politics", difficulty="easy", anchor="2020-01", unit="p-001", rules=()):
    static = z == 1
    return {"draft_id": unit, "annotator": annotator, "time_invariant": z, "exclusion_rules": list(rules),
            "answerable": answerable if static else None, "label": label if static else None,
            "anchor_date": anchor if static else None, "question_type": qt if static else None,
            "category": category if static else None, "difficulty": difficulty if static else None,
            "answer_canonical_fixed": answer if static and answerable == 1 else None,
            "answer_aliases_fixed": list(aliases) if static and answerable == 1 else [],
            "answer_type": "location" if static else None, "evidence_span_ru": "фрагмент" if static else None,
            "evidence_span_zh": "片段" if static else None,
            "supporting_ids": list(ids) if static and answerable == 1 else [], "supporting_ids_invalid": [],
            "requires_multi_doc": False if static else None, "comment": None, "submitted": "2026-11-04T10:00:00"}


def test_unanimous_include_merges_answer_and_support():
    votes = [vote("A1", aliases=["北京"], ids=[101]), vote("A2", aliases=["北京", "Beijing"], ids=[101, 202]),
             vote("A3", answer="Шанхай", aliases=["Бэйцзин"], ids=[303], difficulty="medium")]
    assert ag.include_item(votes) == (True, "")
    out = ag.aggregate_item(votes)
    assert out["included"] and out["answerable"] == 1 and not out["adjudicated"]
    assert out["answer_canonical"] == "Пекин"
    assert out["answer_source"] == "A2"                      # из совпавшей пары — версия с большим числом алиасов
    assert out["answer_aliases"] == ["北京", "Beijing", "Бэйцзин"]  # алиасы всех трёх; чужой канонический — нет
    assert out["supporting_ids"] == [101, 202]               # S* — только совпавшая пара
    assert out["difficulty"] == "easy"                       # мода


def test_two_to_one_without_expert_is_excluded():
    votes = [vote("A1"), vote("A2"), vote("A3", z=0, rules=["E3"])]
    assert ag.include_item(votes) == (False, ag.INVARIANCE_DISAGREEMENT)
    assert not ag.aggregate_item(votes)["included"]


def test_two_to_one_follows_expert_decision():
    votes = [vote("A1"), vote("A2"), vote("A3", z=0, rules=["E3"])]
    final = {**vote("X1", answer="Пекин, столица", ids=[101, 404]), "label": "slow_changing_anchored"}
    include = ag.aggregate_item(votes, {"draft_id": "p-001", "expert": "X1", "decision": "include", "final": final})
    assert include["included"] and include["adjudicated"] and include["expert"] == "X1"
    assert include["answer_canonical"] == "Пекин, столица" and include["supporting_ids"] == [101, 404]
    assert include["time_invariance_label"] == "slow_changing_anchored"
    assert include["votes"] == [1, 1, 0]
    exclude = ag.aggregate_item(votes, {"draft_id": "p-001", "expert": "X2", "decision": "exclude",
                                        "exclusion_reason": "неоднозначный ответ", "final": final})
    assert not exclude["included"] and exclude["reason"] == ag.EXPERT_EXCLUDE
    assert exclude["detail"] == "неоднозначный ответ"


def test_answer_disagreement_is_excluded():
    votes = [vote("A1", answer="Пекин"), vote("A2", answer="Шанхай"), vote("A3", answer="Гуанчжоу")]
    assert ag.include_item(votes) == (False, ag.ANSWER_DISAGREEMENT)
    assert ag.merge_answers(votes) is None


def test_unanimous_unanswerable_goes_to_g_bot():
    votes = [vote(a, answerable=0) for a in ("A1", "A2", "A3")]
    assert ag.include_item(votes) == (True, "")
    out = ag.aggregate_item(votes)
    assert out["included"] and out["answerable"] == 0
    assert out["answer_canonical"] is None and out["supporting_ids"] == [] and out["requires_multi_doc"] is False


def test_answerable_disagreement_and_label_without_mode():
    assert ag.include_item([vote("A1"), vote("A2"), vote("A3", answerable=0)]) == (False, ag.ANSWERABLE_DISAGREEMENT)
    votes = [vote("A1", qt="who"), vote("A2", qt="what"), vote("A3", qt="where")]
    assert ag.include_item(votes) == (False, f"{ag.LABEL_DISAGREEMENT}:question_type")


def test_excluded_by_all_and_controls():
    votes = [vote(a, z=0, rules=["E1"]) for a in ("A1", "A2", "A3")]
    assert ag.include_item(votes) == (False, ag.EXCLUDED_BY_ANNOTATORS)
    rows = [vote(a, unit="p-005") for a in ("A1", "A2", "A3")] + [vote(a, unit="p-006") for a in ("A1", "A2", "A3")]
    out = {r["draft_id"]: r for r in ag.aggregate(rows, controls=["p-005"])}
    assert not out["p-005"]["included"] and out["p-005"]["reason"] == ag.CONTROL
    assert out["p-005"]["control_outcome"]["included_by_filter"] is True   # промах фильтра фиксируется
    assert out["p-006"]["included"]


def test_split_is_stratified_and_seeded():
    items = [{"id": f"gs-{i:04d}", "answerable": i % 10 != 0} for i in range(1, 101)]
    a, b = assign_split(items, 30, 7), assign_split(items, 30, 7)
    assert a == b
    dev = [r for r in a if r["split"] == "dev"]
    assert len(dev) == 30 and sum(not r["answerable"] for r in dev) == 3
    assert unanimous_time_invariance([1, 1, 1]) == 1 and unanimous_time_invariance([1, 0, 1]) == 0


def test_vectorized_agreement_matches_reference():
    from code.annotation.agreement import fleiss_kappa, krippendorff_alpha

    labels = [[1, 1, None, 0, 1], [1, 0, 1, None, 1], [None, 1, 1, 0, 0], [1, None, 0, 0, 1]]
    units = list(zip(*labels))
    values = [0, 1]
    import numpy as np

    c = np.array([[sum(v == x for v in u if v is not None) for x in values] for u in units], dtype=float)
    assert alpha_from_counts(c)[0] == pytest.approx(krippendorff_alpha(labels))
    assert kappa_from_counts(c)[0] == pytest.approx(fleiss_kappa(labels))


def test_pi_g_adjudicated_formula_and_pseudonyms():
    pi, eps, beta = 0.2, 0.1, 0.05
    g1 = eps**3 + 3 * eps**2 * (1 - eps) * eps
    g0 = (1 - beta) ** 3 + 3 * beta * (1 - beta) ** 2 * (1 - beta)
    assert pi_g_adjudicated(pi, eps, beta) == pytest.approx(pi * g1 / (pi * g1 + (1 - pi) * g0))
    names = pseudonyms([{"user_id": "u2", "created": "2026-11-02T10:00"}, {"user_id": "u1", "created": "2026-11-03T10:00"},
                        {"user_id": "u2", "created": "2026-11-01T09:00"}], "A")
    assert names == {"u2": "A1", "u1": "A2"}
