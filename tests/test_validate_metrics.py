"""Валидация метрик по человеческим оценкам: Спирмен со связями и NA, кластерный бутстреп, потолок, α Криппендорфа,
κ Коэна, проверка по половинам, согласованность внутри вопроса, отказы, H4 и H5 на данных с известной структурой."""

import csv
import json
import math

import numpy as np
import pytest
import yaml
from scipy import stats

from code.annotation.agreement import _K2011, krippendorff_alpha
from code.eval import validate_metrics as vm

SYSTEMS = ["s1", "s2", "s3", "s4"]
TRUE_LABEL = {1.0: "верно", 0.5: "частично", 0.0: "неверно"}
JUDGE_LABEL = {1.0: "correct", 0.5: "partial", 0.0: "incorrect"}


def synthetic(n_questions=60, seed=1, flip=0.15, noise=0.15, judge_bias=None):
    """Истинная правильность t ∈ {0, 0.5, 1}; три исполнителя из пула H1–H9 ошибаются с вероятностью ``flip``;
    «хорошая» метрика — t + шум, «плохая» — случайна; судьи ставят метку по t (со сдвигом ``judge_bias`` системы)."""
    rng = np.random.default_rng(seed)
    ratings, per_item, gh = [], [], []
    for q in range(n_questions):
        pid = f"p-{q:03d}"
        gh.append({"position_id": pid, "question_type": ["who", "when", "where"][q % 3],
                   "gh_wave": 1 if q < 0.6 * n_questions else 2})
        for k, system in enumerate(SYSTEMS):
            t = float(rng.choice([0.0, 0.5, 1.0]))
            for r in range(3):
                label = TRUE_LABEL[t] if rng.random() > flip else str(rng.choice(vm.LABELS))
                rater = f"H{((q * 4 + k) * 3 + r) % 9 + 1}"
                ratings.append({"position_id": pid, "system_id": system, "rater": rater, "label": label,
                                "score": vm.SCORE[label], "comment_present": 0})
            shift = (judge_bias or {}).get(system, 0.0)
            judged = float(np.clip(t + shift, 0, 1))
            judged = min(JUDGE_LABEL, key=lambda v: abs(v - judged))
            per_item.append({"position_id": pid, "system_id": system,
                             "m_corr": float(np.clip(t + rng.normal(0, noise), 0, 1)), "m_corr_j1": t,
                             "m_corr_j2": float(np.clip(t + rng.normal(0, noise), 0, 1)),
                             "f1": float(rng.random()), "em": 0.0, "failed": 0, "refusal_strict": 0,
                             "refusal_soft": 0, "judge_label_j1": JUDGE_LABEL[judged],
                             "judge_label_j2": JUDGE_LABEL[judged]})
    return ratings, per_item, gh


CANDIDATES = {"judge_corr": "m_corr", "judge_corr_j1": "m_corr_j1", "judge_corr_j2": "m_corr_j2", "f1": "f1",
              "em": "em", "bertscore_f1": "bertscore_f1"}
JUDGES = {"J1": "judge_label_j1", "J2": "judge_label_j2"}


def pairs_of(ratings, per_item, gh, auto=()):
    return vm.build_pairs(ratings, auto, per_item, [], gh, SYSTEMS, CANDIDATES, JUDGES)


# --- Спирмен ------------------------------------------------------------------------------------

def test_spearman_matches_scipy_with_ties_and_multiplicities():
    rng = np.random.default_rng(0)
    x = rng.integers(0, 4, 50).astype(float)                    # много связей
    y = np.round(rng.random(50) * 3) / 2
    assert vm.spearman(x, y) == pytest.approx(stats.spearmanr(x, y).statistic, abs=1e-12)
    w = rng.integers(0, 4, (6, 50)).astype(float)
    expected = [stats.spearmanr(np.repeat(x, row.astype(int)), np.repeat(y, row.astype(int))).statistic for row in w]
    assert np.allclose(vm.weighted_spearman(x, y, w), expected)
    assert math.isnan(vm.spearman([1, 1, 1, 1], [0, 1, 2, 3]))  # постоянная величина — r_S не определён


def test_spearman_with_ci_na_constant_and_determinism():
    ratings, per_item, gh = synthetic()
    pairs = pairs_of(ratings, per_item, gh)
    human = [p.h_mean for p in pairs]
    clusters = [p.position_id for p in pairs]
    good = [p.metrics["judge_corr"] for p in pairs]
    good[:5] = [None, float("nan"), None, None, None]           # NA исключаются
    res = vm.spearman_with_ci(good, human, clusters, B=1000, seed=7, metric="judge_corr")
    assert res.n == len(pairs) - 5 and res.passed
    assert res.n_questions == 59                                 # у p-000 не осталось ни одной пары
    assert res.ci_low < res.r_s < res.ci_high and res.ci_low > 0.5
    assert res == vm.spearman_with_ci(good, human, clusters, B=1000, seed=7, metric="judge_corr")
    bad = vm.spearman_with_ci([p.metrics["f1"] for p in pairs], human, clusters, B=1000, seed=7)
    assert not bad.passed and bad.ci_low < 0 < bad.ci_high       # случайная метрика
    const = vm.spearman_with_ci([0.0] * len(pairs), human, clusters, B=200)
    assert math.isnan(const.r_s) and not const.passed and const.n_boot == 0


def test_cluster_bootstrap_resamples_questions():
    w = vm.cluster_weights(["q1", "q1", "q2", "q3", "q3", "q3"], B=50, seed=3)
    assert w.shape == (50, 6)
    assert np.array_equal(w[:, 0], w[:, 1]) and np.array_equal(w[:, 3], w[:, 5])   # пары вопроса — вместе
    assert np.allclose(w[:, [0, 2, 3]].sum(axis=1), 3)          # сумма кратностей вопросов = число вопросов


# --- согласие -----------------------------------------------------------------------------------

def test_krippendorff_reference_example():
    units = [[row[j] for row in _K2011 if row[j] is not None] for j in range(12)]
    counts = vm.unit_counts(units, [1, 2, 3, 4, 5])
    for level, expected in (("nominal", 0.743), ("ordinal", 0.815), ("interval", 0.849)):
        alpha = vm.alpha_from_counts(counts, level=level, values=[1, 2, 3, 4, 5])[0]
        assert alpha == pytest.approx(expected, abs=5e-4)
        assert alpha == pytest.approx(krippendorff_alpha(_K2011, level=level), abs=1e-9)
    weights = np.array([[2, 0, 1, 3, 1, 1, 0, 2, 1, 1, 1, 1]], dtype=float)
    duplicated = np.repeat(counts, weights[0].astype(int), axis=0)
    for level in ("nominal", "ordinal"):                        # веса единиц = повтор единиц
        assert vm.alpha_from_counts(counts, weights, level=level)[0] == pytest.approx(
            vm.alpha_from_counts(duplicated, level=level)[0])


def test_observed_agreement_and_kappa_hand_examples():
    counts = vm.unit_counts([["a", "a", "b"], ["a", "a"], ["b"]], ["a", "b"])
    assert vm.observed_agreement(counts)[0] == pytest.approx((2 + 2) / (6 + 2))   # единица с одной меткой — вне
    a, b = [0, 0, 1, 1, 2, 2], [0, 1, 1, 1, 2, 0]
    assert vm.cohen_kappa(a, b, 3)[0] == pytest.approx(0.5)     # p_o = 2/3, p_e = 1/3
    assert vm.cohen_kappa(a, b, 3, weighting="linear")[0] == pytest.approx(0.4)


def test_agreement_rows_match_package_on_synthetic():
    ratings, per_item, gh = synthetic(n_questions=30)
    rows = vm.agreement_rows(pairs_of(ratings, per_item, gh), "all", B=300, ci_level=0.95, seed=1)
    by_scale = {r["scale"]: r for r in rows}
    assert set(by_scale) == {"ordinal3", "nominal4"} and by_scale["ordinal3"]["raters"] == 9
    assert by_scale["ordinal3"]["units"] == 120 and by_scale["ordinal3"]["labels"] == 360
    for r in rows:
        assert r["alpha_ci_low"] <= r["alpha"] <= r["alpha_ci_high"]
        assert 0 < r["observed_agreement"] < 1


# --- потолок, половины, согласованность ---------------------------------------------------------

def test_human_ceiling_leave_one_label_out():
    ratings, per_item, gh = synthetic(flip=0.25)
    pairs = pairs_of(ratings, per_item, gh)
    scores = [p.scores for p in pairs]
    clusters = [p.position_id for p in pairs]
    good = vm.human_ceiling(scores, [p.metrics["judge_corr_j1"] for p in pairs], clusters, B=500, draws=50)
    bad = vm.human_ceiling(scores, [p.metrics["f1"] for p in pairs], clusters, B=500, draws=50)
    assert 0.3 < good.ceiling < 1 and good.ceiling == pytest.approx(bad.ceiling)   # потолок не зависит от метрики
    assert good.metric_r_s > good.ceiling                       # истинная правильность лучше одного исполнителя
    assert bad.gap < 0 and bad.gap_ci_high < 0
    assert good.ceiling_ci_low < good.ceiling < good.ceiling_ci_high and good.n == 240
    one_label = vm.human_ceiling([[1.0]] * 5, [0.1, 0.2, 0.3, 0.4, 0.5], list("abcde"), B=50)
    assert one_label.n == 0 and math.isnan(one_label.ceiling)   # пары с одной меткой не участвуют


def test_split_half_and_concordance():
    ratings, per_item, gh = synthetic()
    pairs = pairs_of(ratings, per_item, gh)
    human, clusters = [p.h_mean for p in pairs], [p.position_id for p in pairs]
    strata = {p.position_id: p.question_type for p in pairs}
    good = [p.metrics["judge_corr"] for p in pairs]
    res = vm.split_half(good, human, clusters, strata, n_splits=200, seed=5)
    assert res["both_pass"] and res["replication_rate"] > 0.9 and res["n_questions"] == 60
    assert res == vm.split_half(good, human, clusters, strata, n_splits=200, seed=5)
    bad = vm.split_half([p.metrics["f1"] for p in pairs], human, clusters, strata, n_splits=200, seed=5)
    assert not bad["both_pass"] and bad["both_pass_share"] < 0.05

    table, keys = vm.concordance_table([1.0, 0.5, 0.0, 0.3], [1.0, 0.0, 0.5, 0.3], ["q", "q", "q", "r"])
    assert keys == ["q", "r"] and table[0].tolist() == [2, 1, 0, 0, 0] and table[1].sum() == 0
    conc = vm.within_question_concordance([1.0, 0.5, 0.0, 1.0, 1.0], [1.0, 0.0, 0.5, 0.5, 0.0],
                                          ["q", "q", "q", "r", "r"], B=100)
    assert conc["concordance"] == pytest.approx(2 / 3) and conc["gamma"] == pytest.approx(1 / 3)
    assert conc["tied_metric_only"] == 1 and conc["system_pairs"] == 4


# --- пары, отказы, судья ------------------------------------------------------------------------

def label_rows(pid, system, labels):
    return [{"position_id": pid, "system_id": system, "rater": f"H{k}", "label": label} for k, label in
            enumerate(labels, start=1)]


def item(pid, system, **values):
    base = {"position_id": pid, "system_id": system, "m_corr": "0.6", "em": "0", "failed": "0",
            "refusal_strict": "0", "refusal_soft": "0", "judge_label_j1": "partial", "judge_label_j2": "correct"}
    return {**base, **{k: str(v) for k, v in values.items()}}


def test_pairs_called_subset_majority_and_na():
    ratings = (label_rows("p-1", "s1", ["верно", "верно", "частично"])
               + label_rows("p-1", "s2", ["верно", "верно", "верно"])
               + label_rows("p-1", "s3", ["отказ", "отказ", "верно"])
               + label_rows("p-2", "s1", ["верно", "частично", "неверно"])
               + label_rows("p-2", "s2", ["неверно", "отказ", "верно"]))
    auto = [{"position_id": "p-2", "system_id": "s3", "label": "отказ", "rule": "strict_refusal"}]
    per_item = [item("p-1", "s1"), item("p-1", "s2", em=1), item("p-1", "s3", m_corr=""),
                item("p-2", "s1", m_corr="nan"), item("p-2", "s2"), item("p-2", "s3", refusal_strict=1, m_corr=0),
                item("p-9", "s1")]
    gh = [{"position_id": "p-1", "question_type": "who", "gh_wave": 1},
          {"position_id": "p-2", "question_type": "when", "gh_wave": 2}]
    pairs = {(p.position_id, p.system_id): p for p in pairs_of(ratings, per_item, gh, auto)}
    assert len(pairs) == 6                                       # p-9 без меток не входит
    p = pairs[("p-1", "s1")]
    assert p.h_mean == pytest.approx(2.5 / 3) and p.majority4 == "верно" and p.majority3 == 2 and p.called
    assert p.judge_value(["J1", "J2"]) == 0.75 and vm.jury_level(0.75) == 2
    assert not pairs[("p-1", "s2")].called                       # EM = 1 — решено детерминированно
    assert not pairs[("p-1", "s3")].called and pairs[("p-1", "s3")].metrics["judge_corr"] is None
    assert pairs[("p-2", "s1")].majority4 is None and pairs[("p-2", "s1")].called   # без большинства — вызов
    assert pairs[("p-2", "s1")].metrics["judge_corr"] is None    # «nan» — NA
    assert pairs[("p-2", "s2")].majority3 == 0                   # неверно и отказ — один уровень
    auto_pair = pairs[("p-2", "s3")]
    assert auto_pair.auto and auto_pair.h_mean == 0 and not auto_pair.called
    only_wave_1 = vm.build_pairs(ratings, auto, per_item, [], gh, SYSTEMS, CANDIDATES, JUDGES, waves=[1])
    assert {p.position_id for p in only_wave_1} == {"p-1"}
    judge_rows = [{"position_id": "p-1", "system_id": "s1", "judge_id": j, "label": "correct", "deterministic": True,
                   "task": "correctness"} for j in ("J1", "J2")]
    from_judge = vm.build_pairs(ratings, auto, per_item, judge_rows, gh, SYSTEMS, CANDIDATES, JUDGES)
    assert not next(p for p in from_judge if (p.position_id, p.system_id) == ("p-1", "s1")).called


def test_pairs_use_latest_judge_row_per_judge():
    """Флаг детерминированности и метки судей — по последней строке judge.jsonl на (пара, судья): дозапуск
    дописывает новую оценку заменённого ответа в конец файла."""
    ratings = label_rows("p-1", "s1", ["верно", "верно", "частично"])

    def row(jid, label, det):
        return {"position_id": "p-1", "system_id": "s1", "judge_id": jid, "label": label, "deterministic": det,
                "task": "correctness"}

    stale_called = [row("J1", "partial", False), row("J2", "partial", False),
                    row("J1", "correct", True), row("J2", "correct", True)]           # новый ответ — попадание EM
    pair = vm.build_pairs(ratings, [], [], stale_called, [], SYSTEMS, CANDIDATES, JUDGES)[0]
    assert pair.deterministic is True and not pair.called and pair.judge_labels == {"J1": "correct", "J2": "correct"}
    stale_det = stale_called[2:] + stale_called[:2]                                   # и наоборот
    pair = vm.build_pairs(ratings, [], [], stale_det, [], SYSTEMS, CANDIDATES, JUDGES)[0]
    assert pair.deterministic is False and pair.called and pair.judge_labels == {"J1": "partial", "J2": "partial"}


def test_selection_marks_borderline_metrics():
    ratings, per_item, gh = synthetic(n_questions=40, flip=0.3, noise=0.45, seed=4)
    pairs = pairs_of(ratings, per_item, gh)
    out = vm.run_validation(pairs, {"B": 300, "candidates": CANDIDATES, "judges": JUDGES, "ceiling_draws": 5,
                                    "split_half_splits": 20, "h5": {"sets": ["all"]}},
                            metrics_order=["em", "f1", "judge_corr"], direct_include=[])
    rows = {r["metric"]: r for r in out["tables"]["selection"]}
    for row in rows.values():
        for subset in ("all", "called"):
            lo, hi = row[f"ci_low_{subset}"], row[f"ci_high_{subset}"]
            expected = bool(math.isfinite(lo) and lo <= 0.5 <= hi)
            assert row[f"borderline_{subset}"] == expected
    assert set(out["summary"]["m_prime_borderline"]) <= set(out["summary"]["m_prime"])
    assert out["summary"]["m_prime_borderline"] == [
        m for m in out["summary"]["m_prime"] if rows[m]["borderline_all"] or rows[m]["borderline_called"]]


def test_refusal_confusion_per_system():
    ratings = (label_rows("p-1", "s1", ["отказ", "отказ", "неверно"]) + label_rows("p-2", "s1", ["верно"] * 3)
               + label_rows("p-3", "s1", ["отказ"] * 3) + label_rows("p-1", "s2", ["отказ", "верно", "неверно"]))
    auto = [{"position_id": "p-2", "system_id": "s2", "label": "отказ", "rule": "strict_refusal"}]
    per_item = [item("p-1", "s1", refusal_soft=1), item("p-2", "s1", refusal_soft=1), item("p-3", "s1"),
                item("p-1", "s2"), item("p-2", "s2", refusal_strict=1)]
    rows = {r["system_id"]: r for r in vm.refusal_rows(pairs_of(ratings, per_item, [], auto))}
    s1 = rows["s1"]
    assert (s1["any_tp"], s1["any_fp"], s1["any_fn"], s1["any_tn"]) == (1, 1, 1, 0)
    assert s1["any_precision"] == 0.5 and s1["any_recall"] == 0.5 and s1["strict_tp"] == 0
    assert rows["s2"]["no_majority"] == 1 and rows["s2"]["auto_strict_refusal"] == 1
    assert rows["all"]["any_tp"] == 1 and rows["all"]["auto_strict_refusal"] == 1


def test_h5_equivalence_detects_system_bias():
    ratings, per_item, gh = synthetic(flip=0.05)
    pairs = pairs_of(ratings, per_item, gh)
    args = ([p.h_mean for p in pairs], [p.system_id for p in pairs], [p.position_id for p in pairs])
    fair = [p.judge_value(["J1", "J2"]) for p in pairs]
    rows, holds = vm.system_bias_equivalence(fair, *args, margin=0.10, B=1000, seed=2)
    assert holds and {r["system_id"] for r in rows} == set(SYSTEMS)
    shifted = [v + (0.3 if p.system_id == "s4" else 0.0) for v, p in zip(fair, pairs)]
    rows, holds = vm.system_bias_equivalence(shifted, *args, margin=0.10, B=1000, seed=2)
    by_system = {r["system_id"]: r for r in rows}
    assert not holds and not by_system["s4"]["within_margin"] and by_system["s1"]["within_margin"] is not None
    others = np.mean([by_system[s]["bias"] for s in SYSTEMS[:3]])
    assert by_system["s4"]["diff_vs_others"] == pytest.approx(by_system["s4"]["bias"] - others)
    assert by_system["s4"]["diff_vs_others"] == pytest.approx(0.3, abs=0.05)
    assert vm.system_bias_equivalence([0.5], [0.5], ["s1"], ["q"], B=10)[1] is False   # одна система — не проверяется


def test_selection_and_primary_decision():
    def res(metric, passed):
        return vm.SpearmanResult(metric, "x", 0.6 if passed else 0.3, 0, 1, 10, 5, 10, passed)
    all_ = {"judge_corr": res("judge_corr", True), "f1": res("f1", True), "em": res("em", True)}
    called = {"judge_corr": res("judge_corr", False), "f1": res("f1", True), "em": res("em", False)}
    order = ["em", "f1", "judge_corr", "ar", "cp_id"]
    m_prime = vm.select_validated_metrics(all_, called, direct_include=["ar"], order=order)
    assert m_prime == ["f1", "ar"]                               # judge_corr не прошла на вызовах судьи
    assert vm.primary_metric_decision(m_prime) == {"branch": "f1", "primary": "f1", "h3_metric": "f1",
                                                   "h1_h2_testable": False}
    assert vm.primary_metric_decision(["judge_corr", "f1"])["h1_h2_testable"]
    assert vm.primary_metric_decision(["ar"])["branch"] == "none"


# --- весь расчёт и CLI --------------------------------------------------------------------------

def write_csv(path, rows):
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def test_names_subset_is_descriptive():
    """Вопросы с именами и названиями (``names_answer_types``): строки $r_S$ с subset = names только в таблице
    spearman и число пар и вопросов в сводке; $M'$, $H_4$, $H_5$ и решение о первичной метрике не меняются."""
    ratings, per_item, gh = synthetic()
    for i, row in enumerate(gh):
        row["answer_type"] = ["person", "date", "location", "number"][i % 4]
    pairs = pairs_of(ratings, per_item, gh)
    assert {p.answer_type for p in pairs} == {"person", "date", "location", "number"}
    settings = {"B": 200, "seed": 7, "candidates": CANDIDATES, "judges": JUDGES, "ceiling_draws": 10,
                "split_half_splits": 20}
    base = vm.run_validation(pairs, settings)
    named = vm.run_validation(pairs, {**settings, "names_answer_types": ["person", "location", "organization"]})
    names_rows = [r for r in named["tables"]["spearman"] if r["subset"] == "names"]
    assert {r["metric"] for r in names_rows} == {"judge_corr", "judge_corr_j1", "judge_corr_j2", "f1", "em"}
    assert all(r["n_questions"] == 30 for r in names_rows)
    for name, rows in named["tables"].items():
        if name != "spearman":
            assert all(r.get("subset") != "names" for r in rows), name
    def same(a, b):                              # NaN (r_S постоянной EM) равен NaN
        return json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)

    assert same([r for r in named["tables"]["spearman"] if r["subset"] != "names"], base["tables"]["spearman"])
    assert named["summary"]["n"]["pairs_names"] == 120 and named["summary"]["n"]["questions_names"] == 30
    assert "pairs_names" not in base["summary"]["n"]
    for key in ("h4", "h5", "m_prime", "primary", "alpha_h"):
        assert same(named["summary"][key], base["summary"][key]), key


def test_run_validation_and_cli(tmp_path):
    ratings, per_item, gh = synthetic(judge_bias={"s4": 0.0})
    auto = [{"position_id": "p-000", "system_id": "s9", "label": "отказ", "score": 0, "rule": "strict_refusal"}]
    (tmp_path / "public").mkdir()
    write_csv(tmp_path / "public" / "ratings.csv", ratings)
    write_csv(tmp_path / "public" / "auto_labels.csv", auto)
    write_csv(tmp_path / "per_item.csv", per_item)
    (tmp_path / "gh.jsonl").write_text("".join(json.dumps(r) + "\n" for r in gh), encoding="utf-8")
    eval_cfg = {"seed": 20260917, "r_s_min": 0.5, "krippendorff_alpha_min": 0.67,
                "metrics": [{"id": "em", "human_analog": True}, {"id": "f1", "human_analog": True},
                            {"id": "judge_corr", "human_analog": True}, {"id": "ar", "human_analog": False},
                            {"id": "cp_id", "human_analog": True}]}
    hv_cfg = {"systems": SYSTEMS, "fallback_systems": {},
              "labels": {"верно": 1.0, "частично": 0.5, "неверно": 0.0, "отказ": 0.0},
              "paths": {"public_dir": str(tmp_path / "public"), "gh": str(tmp_path / "gh.jsonl"),
                        "per_item": [str(tmp_path / "per_item.csv")], "judge": [],
                        "tables_dir": str(tmp_path / "tables")},
              "validation": {"B": 300, "ci_level": 0.95, "r_s_min": 0.5, "alpha_min": 0.4, "ceiling_draws": 20,
                             "split_half_splits": 50, "candidates": CANDIDATES, "primary": "judge_corr",
                             "fallback": "f1", "judges": JUDGES, "h5": {"margin": 0.10, "ci_level": 0.90,
                                                                       "sets": ["all", "called"]}}}
    (tmp_path / "eval.yaml").write_text(yaml.safe_dump(eval_cfg), encoding="utf-8")
    (tmp_path / "hv.yaml").write_text(yaml.safe_dump(hv_cfg, allow_unicode=True), encoding="utf-8")
    argv = ["--config", str(tmp_path / "eval.yaml"), "--hv-config", str(tmp_path / "hv.yaml")]

    with pytest.raises(ValueError, match="alpha_min"):           # порог расходится с eval.yaml
        vm.main(argv)
    hv_cfg["validation"]["alpha_min"] = 0.67
    (tmp_path / "hv.yaml").write_text(yaml.safe_dump(hv_cfg, allow_unicode=True), encoding="utf-8")
    assert vm.main(argv) == 0
    tables = tmp_path / "tables"
    for name in ("spearman", "selection", "ceiling", "agreement", "labels", "split_half", "concordance", "refusal",
                 "kappa", "h5"):
        assert (tables / f"validation_{name}.csv").exists(), name
    summary = json.loads((tables / "validation_summary.json").read_text(encoding="utf-8"))
    assert summary["n"]["pairs_all"] == 240 and summary["n"]["questions"] == 60
    assert set(summary["h4"]) == {"judge_corr", "judge_corr_j1", "judge_corr_j2"}
    assert summary["h4"]["judge_corr"]["r_s_all"] > 0.5 and summary["h4"]["judge_corr"]["r_s_called"] > 0.5
    assert summary["h4"]["judge_corr"]["holds"] == (summary["alpha_h"]["ordinal3"] >= 0.67)
    assert "judge_corr" in summary["m_prime"] and "ar" in summary["m_prime"] and "f1" not in summary["m_prime"]
    assert summary["primary"]["branch"] == "judge_corr" and summary["h5"]["jury"]["holds"]
    with open(tables / "validation_selection.csv", encoding="utf-8") as fh:
        selection = {r["metric"]: r for r in csv.DictReader(fh)}
    assert selection["cp_id"]["status"] == "нет данных" and selection["ar"]["status"] == "M_det"
    assert "bertscore_f1" not in selection                       # столбца нет в per_item — метрика пропущена
    assert selection["judge_corr_j1"]["in_eval_yaml"] == "0" and selection["judge_corr_j1"]["in_m_prime"] == "0"

    first = (tables / "validation_spearman.csv").read_text(encoding="utf-8")
    assert vm.main(argv) == 0                                    # повторный запуск — те же файлы
    assert (tables / "validation_spearman.csv").read_text(encoding="utf-8") == first
    assert vm.main(argv + ["--waves", "1"]) == 0
    wave1 = json.loads((tables / "validation_summary.json").read_text(encoding="utf-8"))
    assert wave1["n"]["questions"] == 36 and wave1["waves"] == [1]

    # тип ответа — из эталонной выборки по id вопроса; вопросы с именами — описательное подмножество names
    golden = tmp_path / "golden.jsonl"
    golden.write_text("".join(json.dumps({"id": f"gs-{q:04d}", "answer": {"type": "person" if q % 3 == 0 else "date"}})
                              + "\n" for q in range(60)), encoding="utf-8")
    (tmp_path / "gh.jsonl").write_text("".join(json.dumps({**r, "id": f"gs-{int(r['position_id'][2:]):04d}"}) + "\n"
                                               for r in gh), encoding="utf-8")
    hv_cfg["paths"]["golden_set"] = str(golden)
    hv_cfg["validation"]["names_answer_types"] = ["person", "organization"]
    (tmp_path / "hv.yaml").write_text(yaml.safe_dump(hv_cfg, allow_unicode=True), encoding="utf-8")
    assert vm.main(argv) == 0
    named = json.loads((tables / "validation_summary.json").read_text(encoding="utf-8"))
    assert named["n"]["questions_names"] == 20 and named["n"]["pairs_names"] == 80
    assert any(k.endswith("golden.jsonl") for k in named["inputs"])
    with open(tables / "validation_spearman.csv", encoding="utf-8") as fh:
        assert {r["metric"] for r in csv.DictReader(fh) if r["subset"] == "names"} >= {"judge_corr", "em", "f1"}


def test_csv_cells_keep_six_digits():
    """Ячейки CSV хранят шесть знаков: потолок 0,998482 при четырёх знаках записывался как 0,9985 и в таблице
    с тремя знаками печатался как 0,999 (двойное округление)."""
    assert vm._cell(0.9984824) == 0.998482 and vm._cell(0.3794594) == 0.379459
    assert vm._cell(float("nan")) == "" and vm._cell(True) == 1 and vm._cell(None) == ""
