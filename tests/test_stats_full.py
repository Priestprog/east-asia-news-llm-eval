"""Статистика полного прогона: критерий со сменой знаков, общий бутстреп, разложение Q, Холм и Dror, Уилсон,
интервалы рангов, правило двух метрик, защита ADR-034, побайтная воспроизводимость и таблицы LaTeX."""

import csv
import itertools
import json
import math

import numpy as np
import pytest

from code.eval import make_tables as mt
from code.eval import stats as st
from code.eval import validate_metrics as vm


def _brute_force_p(deltas):
    d = [x for x in deltas if x != 0]
    if not d:
        return 1.0
    observed = abs(sum(d))
    hits = sum(abs(sum(s * x for s, x in zip(signs, d))) >= observed - 1e-12
               for signs in itertools.product((-1, 1), repeat=len(d)))
    return hits / 2 ** len(d)


# --- критерий со сменой знаков -----------------------------------------------------------------------


def test_signflip_exact_matches_enumeration():
    rng = np.random.default_rng(1)
    cases = [rng.normal(0.2, 1, size=10).tolist(),
             [1, 1, 1, 0, 0, -1, 1, 1, 0, 1, 1, 1],                    # бинарные разности со связями
             [0.2, 0.2, -0.2, 0.4, 0.0, 0.6, 0.2, -0.4, 0.2, 0.2, 0.0, 0.8, 0.2, 0.2, -0.2, 0.4],
             [0.5]]
    for d in cases:
        res = st.signflip_test(d)
        assert res.method == "exact"
        assert res.p_value == pytest.approx(_brute_force_p(d), abs=1e-12)
    assert st.signflip_test([1, 1, 1, 1, 1, 1]).p_value == pytest.approx(2 / 2 ** 6)


def test_signflip_monte_carlo_close_to_exact_and_smoothed():
    rng = np.random.default_rng(2)
    d = rng.normal(0.25, 1, size=18)
    codes = np.arange(2 ** 18)[:, None]
    stats_ = (1 - 2 * ((codes >> np.arange(18)) & 1)) @ d
    exact = float(np.mean(np.abs(stats_) >= abs(d.sum()) - 1e-12))
    res = st.signflip_test(d, B=100000, seed=20260917)
    assert res.method == "monte_carlo" and res.B == 100000 and res.n_nonzero == 18
    assert abs(res.p_value - exact) < 0.01
    strong = st.signflip_test([1.0] * 40, B=2000)
    assert strong.p_value == pytest.approx(1 / 2001)               # поправка «плюс один»: p > 0


def test_signflip_zero_padding_batch_and_degenerate():
    d = [0.3, -0.1, 0.4, 0.2, 0.1, -0.2, 0.5]
    assert st.signflip_test(d + [0.0] * 30).p_value == pytest.approx(st.signflip_test(d).p_value)
    rng = np.random.default_rng(3)
    big = rng.normal(0.1, 1, size=40)
    single = st.signflip_test(big, B=5000, seed=7)
    batch = st.signflip_test_many([big, -big, np.zeros(40)], B=5000, seed=7)
    assert batch[0].p_value == single.p_value                     # одна матрица знаков на все векторы
    assert batch[1].p_value == single.p_value                     # критерий двусторонний
    assert batch[2].method == "degenerate" and batch[2].p_value == 1.0
    with pytest.raises(ValueError):
        st.signflip_test([0.1, float("nan")])


# --- общий бутстреп ------------------------------------------------------------------------------------


def test_stratified_bootstrap_indices_deterministic_and_stratified():
    a = st.stratified_bootstrap_indices(30, 5, B=500, seed=20260917)
    b = st.stratified_bootstrap_indices(30, 5, B=500, seed=20260917)
    c = st.stratified_bootstrap_indices(30, 5, B=500, seed=1)
    assert a.shape == (500, 35)
    assert np.array_equal(a, b) and not np.array_equal(a, c)
    assert a[:, :30].max() < 30 and a[:, 30:].min() >= 30 and a[:, 30:].max() < 35
    assert st.stratified_bootstrap_indices(4, 0, B=3).shape == (3, 4)


def test_paired_bootstrap_ci_shared_matches_manual_computation():
    rng = np.random.default_rng(4)
    x = rng.random(12)
    y = rng.random(12)
    y[3] = np.nan                                                    # NA у одной системы — вопрос не общий
    idx = st.stratified_bootstrap_indices(10, 2, B=400, seed=5)
    res = st.paired_bootstrap_ci_shared(x.tolist(), [None if np.isnan(v) else v for v in y], idx)
    d = x - y
    manual = []
    for row in idx:
        vals = [d[j] for j in row if not np.isnan(d[j])]
        manual.append(np.mean(vals))
    lo, hi = np.quantile(manual, [0.025, 0.975])
    assert res.n == 11 and res.mean_delta == pytest.approx(np.nanmean(d))
    assert (res.ci_low, res.ci_high) == pytest.approx((lo, hi))
    assert st.paired_bootstrap_ci_shared(x, y, idx) == res          # детерминированность


# --- композит --------------------------------------------------------------------------------------------


def _components(rng, n_pos=20, n_neg=5, na_share=0.1):
    nan = np.nan
    prim = rng.integers(0, 6, size=n_pos) / 5
    prim[rng.random(n_pos) < na_share] = nan                         # судья не разобран
    return {
        "primary": np.concatenate([prim, [nan] * n_neg]),
        "one_minus_far": np.concatenate([rng.integers(0, 2, n_pos), [nan] * n_neg]).astype(float),
        "cr_id": np.concatenate([rng.random(n_pos), [nan] * n_neg]),
        "ar": np.concatenate([[nan] * n_pos, rng.integers(0, 2, n_neg)]).astype(float),
    }


def test_q_decomposition_sums_to_q():
    rng = np.random.default_rng(6)
    x, y = _components(rng), _components(rng)
    single = st.q_contributions(x)
    means = {k: float(np.nanmean(v)) for k, v in x.items()}
    assert single.q_x == pytest.approx(st.composite_score(means))
    assert float(single.c_x.sum()) == pytest.approx(single.q_x, abs=1e-12)
    pair = st.q_contributions(x, y)
    common = {k: ~np.isnan(x[k]) & ~np.isnan(y[k]) for k in x}
    q_common = sum(0.25 * float(x[k][common[k]].mean()) for k in x)
    assert pair.q_x == pytest.approx(q_common)
    assert float((pair.c_x - pair.c_y).sum()) == pytest.approx(pair.delta, abs=1e-12)
    assert sum(pair.by_component_x[k] - pair.by_component_y[k] for k in x) == pytest.approx(pair.delta)
    assert pair.n_common["ar"] == 5
    weighted = st.q_contributions(x, weights={"primary": 2, "one_minus_far": 1, "cr_id": 1, "ar": 0})
    assert weighted.weights["primary"] == pytest.approx(0.5) and weighted.weights["ar"] == 0
    empty = st.q_contributions({"primary": [None, None], "ar": [1.0, None]})
    assert empty.q_x is None                                         # компонента без вопросов — Q не определён


# --- Холм, Dror, Уилсон, мощность ---------------------------------------------------------------------------


def test_holm_and_dror_k():
    p = [0.001, 0.04, 0.012, 0.3]
    assert st.holm_correction(p) == pytest.approx([0.004, 0.08, 0.036, 0.3])
    assert st.dror_k(p) == 2
    assert st.dror_k(p, deltas=[0.1, 0.2, -0.05, 0.3]) == 1         # только отклонения с δ̄ > 0
    assert st.dror_k([None, 0.001]) == 1
    assert st.dror_k([]) == 0


def test_wilson_matches_closed_form_and_scipy():
    from scipy.stats import binomtest, norm

    for k, n in ((7, 20), (0, 15), (21, 21), (130, 235)):
        z = norm.ppf(0.975)
        centre = (k + z * z / 2) / (n + z * z)
        half = z / (n + z * z) * math.sqrt(k * (n - k) / n + z * z / 4)
        lo, hi = st.wilson_ci(k, n)
        assert (lo, hi) == pytest.approx((max(0.0, centre - half), min(1.0, centre + half)), abs=1e-12)
        ref = binomtest(k, n).proportion_ci(method="wilson")
        assert (lo, hi) == pytest.approx((ref.low, ref.high))
    assert st.wilson_ci(0, 0) == (None, None)


def test_minimum_detectable_difference():
    se = 0.447 / math.sqrt(250)
    assert st.minimum_detectable_difference(se) == pytest.approx(0.0792, abs=5e-4)   # 7,9 п. п. (план, §9)
    assert st.minimum_detectable_difference(se, m=15) > st.minimum_detectable_difference(se)


# --- интервалы рангов ----------------------------------------------------------------------------------------


def test_rank_intervals_separable_and_tied():
    rng = np.random.default_rng(8)
    theta = np.array([0.2, 0.8, 0.5, 0.35])
    reps = theta + rng.normal(0, 0.01, size=(3000, 4))
    intervals, crit = st.rank_intervals_simultaneous(theta, reps, ["a", "b", "c", "d"])
    assert [(r.label, r.rank, r.rank_lower, r.rank_upper) for r in intervals] == [
        ("a", 4, 4, 4), ("b", 1, 1, 1), ("c", 2, 2, 2), ("d", 3, 3, 3)]
    assert crit > 1.96                                               # одновременный уровень шире поточечного
    noise = rng.normal(0, 0.05, size=(3000, 2))
    reps = np.column_stack([0.6 + noise[:, 0], 0.6 + noise[:, 1], 0.1 + rng.normal(0, 0.01, 3000)])
    intervals, _ = st.rank_intervals_simultaneous([0.6, 0.6, 0.1], reps, ["x", "y", "z"])
    assert [(r.rank_lower, r.rank_upper) for r in intervals] == [(1, 2), (1, 2), (3, 3)]
    single, _ = st.rank_intervals_simultaneous([0.4], np.full((10, 1), 0.4), ["only"])
    assert (single[0].rank_lower, single[0].rank_upper) == (1, 1)


# --- правило двух метрик ------------------------------------------------------------------------------------


def test_established_requires_both_metrics_in_same_direction():
    def row(delta, lo, hi, p):
        return {"delta": delta, "ci_low": lo, "ci_high": hi, "p_holm": p}

    yes = row(0.1, 0.02, 0.18, 0.01)
    assert st.established(yes, row(0.05, 0.01, 0.09, 0.02))
    assert not st.established(yes, row(0.05, -0.01, 0.09, 0.02))     # интервал Q содержит 0
    assert not st.established(yes, row(0.05, 0.01, 0.09, 0.2))       # Q не отклонена после Холма
    assert not st.established(row(0.1, 0.02, 0.18, 0.06), row(0.05, 0.01, 0.09, 0.02))
    assert not st.established(yes, row(-0.05, -0.09, -0.01, 0.02))   # разные знаки
    assert st.established(row(-0.1, -0.2, -0.03, 0.001), row(-0.04, -0.07, -0.01, 0.01))
    assert not st.rejects(None, 0.1, 0.2) and not st.rejects(0.01, None, 0.2)


# --- командная строка на синтетических данных --------------------------------------------------------------

DS = "deepseek-r1-distill-qwen-32b-q5_k_m"
SKILL = {"sumi__corpus": 0.75, "sumi__web": 0.8, "f_0__alpha": 0.3, "f_rho__alpha": 0.45, f"f_0__{DS}": 0.25,
         f"f_rho__{DS}": 0.5, "f_0__qwen-agentworld-35b-a3b": 0.35, "f_rho__qwen-agentworld-35b-a3b": 0.4,
         "ext__chatgpt": 0.6}
DISPLAY = {"sumi__corpus": "Sumi без поиска", "sumi__web": "Sumi с поиском", "ext__chatgpt": "ChatGPT",
           "f_0__alpha": "Alpha_7B", "f_rho__alpha": "Alpha_7B", f"f_0__{DS}": "DeepSeek-R1-Distill-Qwen-32B",
           f"f_rho__{DS}": "DeepSeek-R1-Distill-Qwen-32B", "f_0__qwen-agentworld-35b-a3b": "Qwen-AgentWorld-35B-A3B",
           "f_rho__qwen-agentworld-35b-a3b": "Qwen-AgentWorld-35B-A3B"}
FIELDS = ("run_id", "system_id", "model_id", "mode", "display", "family", "kind", "position_id", "split",
          "answerable", "failed", "failure_kind", "abstained", "refusal_strict", "refusal_soft", "em", "f1", "m_corr",
          "m_corr_j1", "m_corr_j2", "judge_label_j1", "judge_label_j2", "judge_flag", "cp_id", "cr_id", "cr_id_source",
          "ar", "one_minus_far")


def judge_label(score, ans, failed, refused):
    """Метка судьи синтетической строки по уже выбранным значениям (без новых случайных чисел, поэтому прежние
    значения не меняются): сбой — метка детерминированного шага, отказ — not_attempted на G+ и abstained на G⊥,
    иначе метка по баллу (docs/metrics.md, §5.4); None — у судьи нет оценки."""
    if score is None:
        return None
    if failed:
        return "incorrect" if ans else "answered"
    if refused:
        return "not_attempted" if ans else "abstained"
    if not ans:
        return "answered"
    return "correct" if score >= 0.8 else "partial" if score >= 0.6 else "incorrect"


def synthetic_rows(seed=0, n_pos=36, n_neg=8, n_dev=4):
    rng = np.random.default_rng(seed)
    positions = [(f"p-{j:03d}", 1, "test") for j in range(n_pos)] + \
                [(f"r-{j:03d}", 0, "test") for j in range(n_neg)] + \
                [(f"p-9{j:02d}", 1, "dev") for j in range(n_dev)]
    rows = []
    for sid, skill in SKILL.items():
        retrieval = sid.startswith(("f_rho__", "sumi__"))
        for pid, ans, split in positions:
            failed = int(rng.random() < 0.03)
            refusal = int(not failed and rng.random() < (0.3 if ans else 0.6))
            correct = (not failed and not refusal and rng.random() < skill)
            j1 = (rng.integers(3, 6) if correct else rng.integers(0, 2)) / 5
            j2 = None if (ans and rng.random() < 0.05) else (rng.integers(3, 6) if correct else rng.integers(0, 3)) / 5
            if failed or refusal:
                j1 = j2 = 0.0
            m = [v for v in (j1, j2) if v is not None]
            # Sumi отказывается длинными фразами: детектор их не находит, а судьи видят — на G⊥ все такие ответы,
            # на G+ ответы с нулевым баллом судьи; у остальных систем метки отказа совпадают с детектором
            missed = sid == "sumi__corpus" and not (failed or refusal)
            model_id = sid.split("__", 1)[1] if sid.startswith(("f_0__", "f_rho__")) else sid
            row = {"run_id": "synthetic", "system_id": sid, "model_id": model_id, "mode": sid.split("__")[0],
                   "display": DISPLAY[sid], "family": "", "kind": "", "position_id": pid, "split": split,
                   "answerable": ans, "failed": failed, "failure_kind": "empty" if failed else "",
                   "abstained": refusal, "refusal_strict": int(refusal and rng.random() < 0.7),
                   "refusal_soft": refusal,
                   "judge_label_j1": judge_label(j1, ans, failed, refusal or (missed and (not ans or j1 == 0))),
                   "judge_label_j2": judge_label(j2, ans, failed, refusal or (missed and (not ans or j2 == 0)))}
            if ans:
                cr = (rng.random() < skill) if (retrieval and not failed and not refusal) else 0
                row |= {"em": int(correct and rng.random() < 0.5), "f1": round(float(correct) * rng.random(), 4),
                        "m_corr": sum(m) / len(m), "m_corr_j1": j1, "m_corr_j2": j2,
                        "judge_flag": "" if j2 is not None else "only_J1",
                        "cp_id": float(cr) if retrieval and not failed else None, "cr_id": float(cr),
                        "cr_id_source": float(cr), "one_minus_far": 0 if (failed or refusal) else 1, "ar": None}
            else:
                row |= {"em": None, "f1": None, "m_corr": None, "m_corr_j1": None, "m_corr_j2": None,
                        "judge_flag": "", "cp_id": None, "cr_id": None, "cr_id_source": None,
                        "one_minus_far": None, "ar": 0 if failed else refusal}
            rows.append(row)
    return rows


def write_per_item(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=FIELDS)
        writer.writeheader()
        for r in rows:
            writer.writerow({k: "" if r.get(k) is None else r[k] for k in FIELDS})


FAKE_ADR034 = {"0123abcd", "89abcdef"}
"""Условные sha коммита ADR-034 в синтетических тестах (проверка по репозиторию подменяется)."""


@pytest.fixture
def stats_setup(tmp_path, monkeypatch):
    real = st._adr034_commit
    monkeypatch.setattr(st, "_adr034_commit",
                        lambda sha: (True, "тест") if sha in FAKE_ADR034 else real(sha))
    per_item = tmp_path / "per_item_scores.csv"
    write_per_item(per_item, synthetic_rows())
    pilot = tmp_path / "pilot.jsonl"
    pilot.write_text("".join(json.dumps({"position_id": f"p-{j:03d}"}) + "\n" for j in range(6)), encoding="utf-8")

    def make_config(name="stats.yaml", primary=None, sha=None, models=None, web_search=True):
        cfg = {
            "seed": 20260917, "split": "test", "significance_level": 0.05, "bootstrap_B": 300, "signflip_B": 3000,
            "inputs": {"per_item": str(per_item), "pilot_subset": str(pilot)},
            "output_dir": str(tmp_path / "out"),
            "systems": {"reference": "sumi__corpus", "web": "sumi__web", "models": models,
                        "not_ranked": ["^ext__", "^f_star__", "^sumi__web$"]},
            "confirmatory": {"primary_metric": primary, "adr034_sha": sha, "f1_families": ["C2"]},
            "secondary": {"web_search": web_search},
            "decomposition": {"generator": DS},
        }
        path = tmp_path / name
        path.write_text(json.dumps(cfg, ensure_ascii=False), encoding="utf-8")   # JSON — подмножество YAML
        return path

    return tmp_path, make_config


def _read(path):
    with open(path, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def test_provisional_guard(stats_setup):
    tmp, make_config = stats_setup
    out = tmp / "plain"
    st.main(["--config", str(make_config()), "--out-dir", str(out)])
    names = {p.name for p in out.iterdir()}
    assert {"system_summary.csv", "rank_intervals.csv", "decomposition.csv", "stats_manifest.json"} <= names
    assert not any(n.startswith(("comparisons", "decisions", "families", "sensitivity", "mdd")) for n in names)

    out = tmp / "prov"
    st.main(["--config", str(make_config()), "--out-dir", str(out), "--provisional"])
    names = {p.name for p in out.iterdir()}
    assert "comparisons_provisional.csv" in names and "comparisons.csv" not in names
    assert {r["branch"] for r in _read(out / "comparisons_provisional.csv")} == {"m_corr", "f1"}

    out = tmp / "final"
    st.main(["--config", str(make_config("final.yaml", "m_corr", "0123abcd")), "--out-dir", str(out)])
    names = {p.name for p in out.iterdir()}
    assert "comparisons.csv" in names and not any("_provisional" in n for n in names)
    assert {r["branch"] for r in _read(out / "comparisons.csv")} == {"m_corr"}
    manifest = json.loads((out / "stats_manifest.json").read_text(encoding="utf-8"))
    assert manifest["final"] and manifest["adr034_sha"] == "0123abcd"

    out = tmp / "badsha"
    st.main(["--config", str(make_config("bad.yaml", "m_corr", "not-a-sha")), "--out-dir", str(out)])
    assert not (out / "comparisons.csv").exists()

    out = tmp / "f1"
    st.main(["--config", str(make_config("f1.yaml", "f1", "89abcdef")), "--out-dir", str(out)])
    roles = {(r["family"], r["role"]) for r in _read(out / "decisions.csv")}
    assert roles == {("C1", "exploratory"), ("C2", "confirmatory"), ("S", "secondary")}   # при F1 H1/H2 не подтверждаются


def test_adr034_sha_must_name_commit_with_adr034():
    """Формата hex недостаточно: sha должен быть коммитом репозитория, в docs/decisions.md которого есть ADR-034."""
    cfg = {"confirmatory": {"primary_metric": "m_corr", "adr034_sha": "deadbeefdeadbeef"}}
    found, _ = st._adr034_commit("deadbeefdeadbeef")
    if found is None:
        pytest.skip("тесты запущены не из клона репозитория")
    final, branches, reason = st.confirmatory_mode(cfg, False)
    assert not final and branches == [] and "нет" in reason
    old = {"confirmatory": {"primary_metric": "m_corr", "adr034_sha": "10110d1"}}   # коммит ADR-028: без ADR-034
    final, _, reason = st.confirmatory_mode(old, False)
    assert not final and "ADR-034" in reason


def test_stats_outputs_byte_identical_across_reruns(stats_setup):
    tmp, make_config = stats_setup
    cfg = make_config()
    for name in ("a", "b"):
        st.main(["--config", str(cfg), "--out-dir", str(tmp / name), "--provisional"])
    csvs = sorted(p.name for p in (tmp / "a").glob("*.csv"))
    assert len(csvs) == 9
    for name in csvs:
        assert (tmp / "a" / name).read_bytes() == (tmp / "b" / name).read_bytes(), name


def test_families_decisions_and_sensitivity_are_consistent(stats_setup):
    tmp, make_config = stats_setup
    out = tmp / "prov"
    st.main(["--config", str(make_config()), "--out-dir", str(out), "--provisional"])
    comparisons = _read(out / "comparisons_provisional.csv")
    main_m = [r for r in comparisons if r["branch"] == "m_corr" and r["metric"] == "m_corr"]
    assert sorted({r["family"] for r in main_m}) == ["C1", "C2", "S"]
    assert {r["m_family"] for r in main_m if r["family"] == "C1"} == {"6"}   # 2|L|, L = 3 модели
    assert {r["m_family"] for r in main_m if r["family"] == "C2"} == {"3"}
    assert all(r["system_x"] == "sumi__corpus" for r in main_m if r["family"] == "C1")
    for r in comparisons:
        if r["metric"] == "q" and r["delta"]:
            parts = sum(float(r[c]) for c in ("dq_primary", "dq_one_minus_far", "dq_cr_id", "dq_ar"))
            assert parts == pytest.approx(float(r["delta"]), abs=1e-5)
    by_pair = {}
    for r in comparisons:
        by_pair.setdefault((r["branch"], r["system_x"], r["system_y"]), {})[r["metric"] == "q"] = r
    for d in _read(out / "decisions_provisional.csv"):
        if d["variant"] != "main":
            continue
        rows = by_pair[(d["branch"], d["system_x"], d["system_y"])]
        both = rows[False]["reject"] == "1" and rows[True]["reject"] == "1"
        same_sign = (float(rows[False]["delta"]) > 0) == (float(rows[True]["delta"]) > 0)
        assert (d["established"] == "1") == (both and same_sign)
    assert any(d["established"] == "1" for d in _read(out / "decisions_provisional.csv"))
    sens = _read(out / "sensitivity_provisional.csv")
    variants = {r["variant"] for r in sens}
    assert variants == {"without_pilot", "without_agentworld", "jury_J1", "jury_J2", "q_without_cr_id",
                        "q_without_ar", "refusal_strict"}
    assert {r["branch"] for r in sens if r["variant"].startswith("jury")} == {"m_corr"}
    assert {r["primary_metric"] for r in sens if r["variant"] == "jury_J2"} == {"m_corr_j2"}
    assert {r["m_family"] for r in sens if r["variant"] == "without_agentworld" and r["family"] == "C1"} == {"4"}
    assert all(r["dq_cr_id"] == "" for r in sens if r["variant"] == "q_without_cr_id" and r["metric"] == "q")
    n_main = {r["n"] for r in main_m if r["family"] == "C2"}
    n_pilot = {r["n"] for r in sens if r["variant"] == "without_pilot" and r["metric"] == "m_corr"
               and r["family"] == "C2"}
    assert n_main == {"36"} and n_pilot == {"30"}                   # 6 вопросов пилота из test исключены
    families = _read(out / "families_provisional.csv")
    h3 = [f for f in families if f["variant"] == "main" and f["branch"] == "m_corr" and f["hypothesis"] == "H3"]
    assert h3 and h3[0]["m"] == "3"


def test_preregistered_models_fix_holm_family_size(stats_setup):
    tmp, make_config = stats_setup
    models = ["alpha", DS, "qwen-agentworld-35b-a3b", "gamma-missing"]   # gamma: в L, но данных нет
    out = tmp / "reg"
    st.main(["--config", str(make_config("reg.yaml", models=models)), "--out-dir", str(out), "--provisional"])
    rows = [r for r in _read(out / "comparisons_provisional.csv") if r["branch"] == "m_corr" and r["variant"] == "main"]
    c1 = [r for r in rows if r["family"] == "C1" and r["metric"] == "m_corr"]
    c2 = [r for r in rows if r["family"] == "C2" and r["metric"] == "m_corr"]
    assert len(c1) == 8 and {r["m_family"] for r in c1} == {"8"}           # 2|L| по списку L, а не по данным
    assert len(c2) == 4 and {r["m_family"] for r in c2} == {"4"}
    missing = [r for r in c1 + c2 if "gamma-missing" in r["system_x"] + r["system_y"]]
    assert len(missing) == 3
    assert all(r["p_value"] == "" and r["p_holm"] == "" and r["reject"] == "0" and r["n"] == "0" for r in missing)
    present = [r for r in c1 if r not in missing]
    expected = st.holm_correction([float(r["p_value"]) for r in present] + [1.0, 1.0])   # нет данных — p = 1
    assert [float(r["p_holm"]) for r in present] == pytest.approx(expected[:6], rel=1e-4)
    families = {(f["variant"], f["hypothesis"]): f for f in _read(out / "families_provisional.csv")
                if f["branch"] == "m_corr"}
    assert families[("main", "H3")]["m"] == "4" and families[("main", "H3")]["all_established"] == "0"
    sens = _read(out / "sensitivity_provisional.csv")
    aw = {r["family"]: r["m_family"] for r in sens if r["variant"] == "without_agentworld" and r["branch"] == "m_corr"}
    assert aw == {"C1": "6", "C2": "3", "S": "1"}                          # исключение сужает и список L


def test_secondary_web_search_comparison(stats_setup):
    tmp, make_config = stats_setup
    out = tmp / "sec"
    st.main(["--config", str(make_config("sec.yaml")), "--out-dir", str(out), "--provisional"])
    rows = [r for r in _read(out / "comparisons_provisional.csv") if r["family"] == "S"]
    assert {(r["system_x"], r["system_y"], r["hypothesis"], r["role"]) for r in rows} == {
        ("sumi__web", "sumi__corpus", "web", "secondary")}
    assert {r["metric"] for r in rows if r["branch"] == "m_corr"} == {"m_corr", "q"}
    for r in rows:
        assert r["m_family"] == "1" and r["p_holm"] == r["p_value"] != ""   # одно сравнение — без поправки
    decisions = [d for d in _read(out / "decisions_provisional.csv") if d["family"] == "S" and d["variant"] == "main"]
    assert {d["branch"] for d in decisions} == {"m_corr", "f1"}
    out = tmp / "nosec"
    st.main(["--config", str(make_config("nosec.yaml", web_search=False)), "--out-dir", str(out), "--provisional"])
    assert not any(r["family"] == "S" for r in _read(out / "comparisons_provisional.csv"))   # только описательно


def test_kendall_tau_b_matches_scipy():
    from scipy.stats import kendalltau

    rng = np.random.default_rng(11)
    x = np.round(rng.random(12), 1)                                   # со связями
    ys = np.vstack([np.round(rng.random(12), 1) for _ in range(5)] + [x, -x])
    got = st.kendall_tau_b(x, ys)
    assert got == pytest.approx([kendalltau(x, y).statistic for y in ys])
    assert got[-2] == pytest.approx(1.0) and got[-1] == pytest.approx(-1.0)
    assert np.isnan(st.kendall_tau_b(np.ones(4), [1.0, 2.0, 3.0, 4.0])[0])


def test_q_weight_sensitivity(stats_setup):
    """Чувствительность ранжирования по Q к весам (docs/metrics.md, §10.4; ADR-033b, п. 10)."""
    tmp, make_config = stats_setup
    out = tmp / "plain"
    st.main(["--config", str(make_config()), "--out-dir", str(out)])
    rows = _read(out / "q_weights.csv")
    by = {(r["branch"], r["variant"]): r for r in rows}
    for branch in ("m_corr", "f1"):
        assert {v for b, v in by if b == branch} == {"equal", "without_primary", "without_one_minus_far",
                                                      "without_cr_id", "without_ar", "dirichlet"}
        equal = by[(branch, "equal")]
        ranks = [r for r in _read(out / "rank_intervals.csv") if r["metric"] == f"q__{branch}"]
        best = max(ranks, key=lambda r: float(r["estimate"]))
        assert equal["leader"] == best["system_id"] and equal["tau_mean"] == "1"
        assert int(equal["n_systems"]) == len(ranks)                       # те же системы, что и в рангах
        dirichlet = by[(branch, "dirichlet")]
        assert dirichlet["n_draws"] == "1000" and 0 <= float(dirichlet["leader_kept"]) <= 1
        assert -1 <= float(dirichlet["tau_min"]) <= float(dirichlet["tau_p05"]) <= float(dirichlet["tau_mean"]) <= 1
        loo = by[(branch, "without_cr_id")]
        assert loo["components"] == "primary;one_minus_far;ar" and loo["leader_kept"] in ("0", "1")
    m = {r["system_id"]: r for r in _read(out / "system_summary.csv") if r["metric"] == "q__m_corr"}
    assert by[("m_corr", "equal")]["leader"] == max(
        (s for s in m if s not in ("sumi__web", "ext__chatgpt")), key=lambda s: float(m[s]["mean"]))


def test_summary_ranks_and_decomposition(stats_setup):
    tmp, make_config = stats_setup
    out = tmp / "plain"
    st.main(["--config", str(make_config()), "--out-dir", str(out)])
    summary = _read(out / "system_summary.csv")
    em = next(r for r in summary if r["system_id"] == "sumi__corpus" and r["metric"] == "em")
    assert int(em["n"]) + int(em["n_na"]) == 36 and em["wilson_low"] and em["k"]
    assert float(em["ci_low"]) <= float(em["mean"]) <= float(em["ci_high"])
    assert {r["metric"] for r in summary} >= {"q__m_corr", "q__f1", "failed", "cr_id_source"}
    ranks = _read(out / "rank_intervals.csv")
    ranked = {r["system_id"] for r in ranks}
    assert "sumi__web" not in ranked and "ext__chatgpt" not in ranked and "sumi__corpus" in ranked
    for r in ranks:
        assert int(r["rank_lower"]) <= int(r["rank"]) <= int(r["rank_upper"])
    assert any(r["leader"] == "1" for r in ranks if r["metric"] == "q__m_corr")
    contributions = {r["contribution"] for r in _read(out / "decomposition.csv")}
    assert contributions == {"web_search", "production_pipeline", "cached_retrieval", "generator"}


# --- таблицы LaTeX -------------------------------------------------------------------------------------------


def test_latex_number_formatting():
    assert mt.fmt_num(0.075, 1, 100) == "7,5"
    assert mt.fmt_num("", 1, 100) == r"$\NA$" and mt.fmt_num(None) == r"$\NA$"
    assert mt.fmt_num(-0.0004, 1, 100) == "0,0"                       # без «-0,0»
    assert mt.fmt_signed(0.0312) == "$+0{,}031$" and mt.fmt_signed("-0.052") == "$-0{,}052$"
    assert mt.fmt_ci(-0.01, 0.095) == "[$-0{,}010$; $+0{,}095$]"
    assert mt.fmt_ci("", 0.1) == r"$\NA$"
    assert mt.fmt_p(0.0312) == "0,031" and mt.fmt_p(0.00001) == r"$<0{,}001$"
    assert mt.latex_escape("GigaChat_20B Q6_K & 5%") == r"GigaChat\_20B Q6\_K \& 5\%"
    assert mt.macro_value("35,9") == "35{,}9" and mt.macro_value("A, B") == "A, B"
    # значение макроса годится и в тексте, и в формуле: без $…$, математика — через \ensuremath
    assert mt.macro_value(mt.fmt_signed(0.0312)) == r"\ensuremath{+0{,}031}"
    assert mt.macro_value(mt.fmt_ci(-0.01, 0.095)) == r"[\ensuremath{-0{,}010}; \ensuremath{+0{,}095}]"
    assert mt.macro_value(mt.fmt_num(None)) == r"\ensuremath{\NA}"
    assert mt.macro_value(mt.fmt_p(0.00001)) == r"\ensuremath{<0{,}001}"
    assert "$" not in mt.macro_value(mt.fmt_ci(0.1, 0.2, 1, 100, signed=False))


def test_latex_tables_from_csv(stats_setup):
    tmp, make_config = stats_setup
    cfg_path = make_config("final.yaml", "m_corr", "0123abcd")
    out = tmp / "final"
    st.main(["--config", str(cfg_path), "--out-dir", str(out)])
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    (out / "validation.csv").write_text(
        "metric,subset,r_s,ci_low,ci_high,n_pairs,passed\n"
        "m_corr,all,0.71,0.62,0.78,300,1\nm_corr,judge_called,0.55,0.41,0.66,160,1\n"
        "f1,all,0.48,0.37,0.58,300,0\nf1,judge_called,0.31,0.15,0.45,160,0\n"
        "ceiling,all,0.83,0.77,0.88,300,\n", encoding="utf-8")
    (out / "sumi_diagnostics.csv").write_text(
        "system_id,quantity,value\nsumi__web,web_nonempty_share,0.742188\nsumi__web,mean_n_web,3.5\n"
        "sumi,query_differ,250\nsumi,query_differ_share,\n", encoding="utf-8")
    (out / "judge_summary.csv").write_text(
        "judge_id,quantity,value\nJ2,text_parsed_share,1.0\njury,correctness_cohen_kappa,0.763441\n"
        "J1,rel_n,218\n", encoding="utf-8")
    (out / "validation_summary.json").write_text(json.dumps({
        "n": {"pairs_all": 400, "share_by_construction": 0.4125},
        "alpha_h": {"ordinal3": 0.7123, "nominal4": 0.65},
        "h4": {"judge_corr": {"r_s_all": 0.81, "ci_all": [0.75, 0.86], "r_s_called": 0.55,
                                "ci_called": [0.41, 0.66], "holds": True}},
        "h5": {"jury": {"holds": False, "sets": {"all": False}}},
        "primary": vm.primary_metric_decision(["judge_corr", "cr_id", "ar", "one_minus_far"])}),
        encoding="utf-8")
    (out / "validation_h5.csv").write_text(
        "judge,subset,system_id,diff_vs_others,diff_ci_low,diff_ci_high,within_margin\n"
        "jury,all,sumi__corpus,0.121,0.05,0.19,0\n", encoding="utf-8")
    registry = [{"id": DS, "display": "DeepSeek"}]
    written = mt.make_tables(cfg, out, figures_dir=None, registry=registry)
    first = {p.name: p.read_bytes() for p in written}
    assert {p.name for p in written} == {"tab_main.tex", "tab_comparisons.tex", "tab_validation.tex", "numbers.tex"}
    main = (out / "tab_main.tex").read_text(encoding="utf-8")
    assert r"\begin{tabular}" in main and r"\end{tabular}" in main
    assert r"Alpha\_7B" in main and "Alpha_7B" not in main.replace(r"Alpha\_7B", "")
    body = [line for line in main.splitlines() if not line.startswith("%")]
    assert body.index(next(line for line in body if line.startswith("Sumi"))) < \
        body.index(next(line for line in body if line.startswith("DeepSeek")))
    assert r"$\NA$" in main
    deepseek = [line for line in body if line.startswith("DeepSeek")]
    assert len(deepseek) == 1 and body[body.index(deepseek[0]) + 1].startswith(" & ")   # f_0 и f_ρ рядом
    for line in body:
        if "&" in line and not line.startswith("Модель"):
            cells = [c.strip() for c in line.rstrip(r" \\").split("&")[2:]]
            assert all(c == r"$\NA$" or "." not in c for c in cells)      # десятичная запятая
    comparisons = (out / "tab_comparisons.tex").read_text(encoding="utf-8")
    assert "$H_1$" in comparisons and "$H_3$" in comparisons and "{,}" in comparisons
    assert "вторичное & Sumi (с поиском в интернете) $-$ Sumi (без поиска в интернете)" in comparisons
    validation = (out / "tab_validation.tex").read_text(encoding="utf-8")
    assert r"$\mcorr$ жюри & \textbf{0,71} [0,62; 0,78] & \textbf{0,55} [0,41; 0,66] & да" in validation
    assert "F1 & 0,48 [0,37; 0,58] & 0,31 [0,15; 0,45] & нет" in validation
    assert "Потолок" in validation
    numbers = (out / "numbers.tex").read_text(encoding="utf-8")
    assert r"\providecommand{\resnum}" in numbers
    assert r"\csname resnum@n/pos\endcsname{36}" in numbers and r"resnum@n/neg\endcsname{8}" in numbers
    assert r"\csname resnum@val/m_corr/all/rs\endcsname{0{,}71}" in numbers
    assert "resnum@cmp/m_corr/C1/sumi__corpus/" in numbers and "cmpprov" not in numbers
    assert "resnum@fam/main/m_corr/H3/k" in numbers
    assert "resnum@qw/m_corr/dirichlet/kept" in numbers and "resnum@qw/f1/without_ar/leader" in numbers
    assert r"\csname resnum@diag/sumi__web/web_nonempty_share\endcsname{74{,}2}" in numbers
    assert r"\csname resnum@diag/sumi__web/mean_n_web\endcsname{3{,}5}" in numbers
    assert r"\csname resnum@diag/sumi/query_differ\endcsname{250}" in numbers
    assert "/nleaders\\endcsname{" in numbers and "/nranked\\endcsname{" in numbers
    assert r"\csname resnum@judge/J2/text_parsed_share\endcsname{100{,}0}" in numbers
    assert r"\csname resnum@judge/jury/correctness_cohen_kappa\endcsname{0{,}76}" in numbers
    assert r"\csname resnum@judge/J1/rel_n\endcsname{218}" in numbers
    assert r"\csname resnum@hv/n/pairs_all\endcsname{400}" in numbers
    assert r"\csname resnum@hv/n/share_by_construction\endcsname{41{,}2}" in numbers
    assert r"\csname resnum@hv/alpha/ordinal3\endcsname{0{,}712}" in numbers   # три знака: 0,997 не округляется до 1,00
    assert r"\csname resnum@hv/h4/judge_corr/holds\endcsname{да}" in numbers
    assert r"\csname resnum@hv/h4/judge_corr/ci_called\endcsname{[0{,}41; 0{,}66]}" in numbers
    assert r"\csname resnum@hv/h5/jury/holds\endcsname{нет}" in numbers
    assert r"resnum@hv/primary\endcsname{\ensuremath{\mcorr} жюри}" in numbers
    assert r"resnum@hv/h3metric\endcsname{\ensuremath{\mcorr} жюри}" in numbers
    assert r"\csname resnum@hv/h1h2\endcsname{да}" in numbers
    assert r"\csname resnum@hv/h5/jury/all/sumi__corpus/within\endcsname{нет}" in numbers
    assert r"\csname resnum@hv/h5/jury/all/sumi__corpus/diff\endcsname{\ensuremath{+0{,}121}}" in numbers
    assert r"\csname resnum@diag/sumi/query_differ_share\endcsname{\ensuremath{\NA}}" in numbers
    again = mt.make_tables(cfg, out, figures_dir=None, registry=registry)
    assert {p.name: p.read_bytes() for p in again} == first


def test_labels_without_parentheses_and_display_overrides():
    """Подписи систем для текста — «модель режим» без скобок; имена из ``tables.display_overrides``; первый столбец
    главной таблицы — «Модель или система», режимы Sumi — с поиском в интернете и без него."""
    info = {"f_rho__g": {"display": "Gemma-4-31B-it", "model_id": "g"},
            "sumi__corpus": {"display": "Sumi без поиска", "model_id": ""}}
    cfg = {"tables": {"display_overrides": {"Gemma-4-31B-it": "Gemma-4-31B"}}}
    labels = mt.Labels(info, cfg, [])
    assert labels.full("f_rho__g") == "Gemma-4-31B с выдачей"
    assert labels.full("sumi__corpus") == "Sumi без поиска в интернете"
    assert labels.short("f_rho__g").startswith("Gemma-4-31B ")
    summary = [{"system_id": sid, "metric": "m_corr", "mean": 0.5, **meta} for sid, meta in info.items()]
    tex = mt.main_table(summary, cfg, [])
    assert "Модель или система & Режим &" in tex and "Gemma-4-31B & с выдачей &" in tex and "-it" not in tex


def test_main_table_bolds_best_value_per_column_without_oracle():
    """Лучшее (наибольшее) значение каждого столбца главной таблицы выделено жирным, равные — все; строки оракула
    диагностические и в выбор не входят, звёздочка установленного сравнения остаётся вне жирного шрифта."""
    info = {"sumi__corpus": {"display": "Sumi", "model_id": ""},
            "f_0__a": {"display": "A", "model_id": "a"}, "f_rho__a": {"display": "A", "model_id": "a"},
            "f_star__a": {"display": "A", "model_id": "a"}}
    values = {"sumi__corpus": (0.30, 0.10), "f_0__a": (0.10, None), "f_rho__a": (0.30, 0.20), "f_star__a": (0.90, 0.95)}
    summary = [{"system_id": sid, "metric": metric, "mean": v, **info[sid]}
               for sid, pair in values.items() for metric, v in zip(("m_corr", "cp_id"), pair)]
    tex = mt.main_table(summary, {"tables": {"main_columns": ["m_corr", "cp_id"]}}, [])
    assert tex.count(r"\textbf{30,0}") == 2 and tex.count(r"\textbf{20,0}") == 1
    assert r"\textbf{90,0}" not in tex and r"\textbf{95,0}" not in tex and r"\textbf{10,0}" not in tex


def test_validation_table_bolds_best_r_per_column():
    """В таблице валидации жирным выделено наибольшее $r_S$ столбца среди метрик (без интервала); потолок
    «человек–человек» — ориентир, а не метрика, и в выбор не входит."""
    rows = [{"metric": m, "subset": s, "r_s": r, "ci_low": r - 0.05, "ci_high": r + 0.05, "passed": 1}
            for m, s, r in (("judge_corr", "all", 0.92), ("judge_corr_j1", "all", 0.94), ("f1", "all", 0.67),
                            ("judge_corr", "called", 0.90), ("judge_corr_j1", "called", 0.90), ("f1", "called", -0.1))]
    rows.append({"metric": "ceiling", "subset": "all", "r_s": 0.998, "ci_low": 0.99, "ci_high": 1.0, "passed": ""})
    tex = mt.validation_table(rows, {"judge_corr": True, "f1": False})
    assert r"\textbf{0,94} [0,89; 0,99]" in tex and tex.count(r"\textbf{0,90}") == 2
    assert r"\textbf{0,92}" not in tex and r"\textbf{0,998}" not in tex and r"\textbf{0,67}" not in tex


def test_validation_table_names_subset_column():
    """Описательное подмножество ``names`` — третий столбец после всех пар и вызовов судьи; ключи val/…/names/…."""
    rows = [{"metric": "judge_corr", "subset": s, "r_s": r, "ci_low": r - 0.1, "ci_high": r + 0.1, "passed": 1}
            for s, r in (("names", 0.6), ("called", 0.55), ("all", 0.7))]
    tex = mt.validation_table(rows, {"judge_corr": True})
    assert tex.index("все пары") < tex.index("вызовы судьи") < tex.index("имена и названия")
    assert r"\multicolumn{3}{c}{$\rS(m_k,\bar h)$ [95\,\%-й бутстреп-интервал]}" in tex and "ДИ" not in tex
    numbers = mt.numbers_tex([], [], [], [], [], [], [], rows, False, mt.Labels({}, {}, []))
    assert r"\csname resnum@val/judge_corr/names/rs\endcsname{0{,}60}" in numbers


def test_numbers_tex_primary_metric_decision():
    """``primary`` в validation_summary.json — решение primary_metric_decision (ADR-034); строка — прежний формат."""
    def hv_numbers(primary):
        return mt.numbers_tex([], [], [], [], [], [], [], [], False, mt.Labels({}, {}, []),
                              hv_summary={"primary": primary})

    none = hv_numbers(vm.primary_metric_decision(["cr_id", "ar", "one_minus_far"]))   # в M' только M_det
    assert r"\csname resnum@hv/primary\endcsname{\ensuremath{\NA}}" in none
    assert r"\csname resnum@hv/h3metric\endcsname{\ensuremath{\NA}}" in none
    assert r"\csname resnum@hv/h1h2\endcsname{нет}" in none
    fallback = hv_numbers(vm.primary_metric_decision(["f1", "ar"]))                  # F1 — только для H3
    assert r"\csname resnum@hv/h3metric\endcsname{F1}" in fallback and r"resnum@hv/h1h2\endcsname{нет}" in fallback
    legacy = hv_numbers("judge_corr")
    assert r"resnum@hv/primary\endcsname{\ensuremath{\mcorr} жюри}" in legacy
    assert r"\csname resnum@hv/h1h2\endcsname{\ensuremath{\NA}}" in legacy


def _write_csv(path, header, rows):
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)


def test_validation_table_from_validate_metrics_outputs(stats_setup):
    """Схема code.eval.validate_metrics: validation_spearman/selection/ceiling.csv, метрики judge_corr*."""
    tmp, make_config = stats_setup
    out = tmp / "plain"
    st.main(["--config", str(make_config()), "--out-dir", str(out)])
    _write_csv(out / "validation_spearman.csv",
               ["metric", "subset", "r_s", "ci_low", "ci_high", "n", "n_questions", "n_boot", "passed"],
               [["judge_corr", "all", 0.71, 0.62, 0.78, 300, 100, 10000, 1],
                ["judge_corr", "called", 0.55, 0.41, 0.66, 160, 90, 10000, 1],
                ["judge_corr_j1", "all", 0.69, 0.6, 0.77, 300, 100, 10000, 1],
                ["judge_corr_j1", "called", 0.48, 0.33, 0.6, 160, 90, 10000, 0],
                ["f1", "all", 0.52, 0.41, 0.62, 300, 100, 10000, 1],
                ["f1", "called", 0.31, 0.15, 0.45, 160, 90, 10000, 0]])
    _write_csv(out / "validation_selection.csv",
               ["metric", "in_eval_yaml", "status", "passes_eq8", "in_m_prime", "r_s_all", "ci_low_all",
                "ci_high_all", "r_s_called", "ci_low_called", "ci_high_called"],
               [["judge_corr", 1, "прошла", 1, 1, 0.71, 0.62, 0.78, 0.55, 0.41, 0.66],
                ["judge_corr_j1", 0, "не прошла", 0, 0, 0.69, 0.6, 0.77, 0.48, 0.33, 0.6],
                ["f1", 1, "не прошла", 0, 0, 0.52, 0.41, 0.62, 0.31, 0.15, 0.45]])
    _write_csv(out / "validation_ceiling.csv",
               ["metric", "subset", "ceiling", "ceiling_ci_low", "ceiling_ci_high", "metric_r_s", "metric_ci_low",
                "metric_ci_high", "gap", "gap_ci_low", "gap_ci_high", "n", "n_questions"],
               [["judge_corr", "all", 0.83, 0.77, 0.88, 0.7, 0.6, 0.77, -0.13, -0.2, -0.05, 280, 100],
                ["judge_corr", "called", 0.74, 0.64, 0.82, 0.54, 0.4, 0.65, -0.2, -0.3, -0.1, 150, 90],
                ["f1", "all", 0.82, 0.76, 0.87, 0.5, 0.4, 0.6, -0.32, -0.4, -0.2, 280, 100]])
    cfg = json.loads(make_config().read_text(encoding="utf-8"))
    written = mt.make_tables(cfg, out, figures_dir=None, registry=[])
    assert "tab_validation.tex" in {p.name for p in written}
    text = (out / "tab_validation.tex").read_text(encoding="utf-8")
    assert r"$\mcorr$ жюри & \textbf{0,71} [0,62; 0,78] & \textbf{0,55} [0,41; 0,66] & да" in text
    assert r"$\mcorr$, $J_1$ & 0,69 [0,60; 0,77] & 0,48 [0,33; 0,60] & ---" in text   # не кандидат отбора
    assert "F1 & 0,52 [0,41; 0,62] & 0,31 [0,15; 0,45] & нет" in text            # прошла на всех, но не на вызовах
    assert "все пары" in text and "вызовы судьи" in text
    assert "Потолок" in text and "0,830 [0,770; 0,880] & 0,740 [0,640; 0,820]" in text  # потолок judge_corr, три знака
    numbers = (out / "numbers.tex").read_text(encoding="utf-8")
    assert r"\csname resnum@val/judge_corr/all/rs\endcsname{0{,}71}" in numbers
    assert r"\csname resnum@val/judge_corr/called/passed\endcsname{да}" in numbers
    assert "resnum@val/judge_corr_j1/mprime" not in numbers                       # судья по отдельности вне M'
    assert r"\csname resnum@val/ceiling/called/rs\endcsname{0{,}740}" in numbers


def test_make_tables_follows_adr034_guard_not_file_presence(stats_setup):
    tmp, make_config = stats_setup
    out = tmp / "mixed"
    final_cfg = make_config("final.yaml", "m_corr", "0123abcd")
    st.main(["--config", str(final_cfg), "--out-dir", str(out)])               # окончательные файлы прежнего запуска
    prov_cfg = make_config("prov.yaml")
    st.main(["--config", str(prov_cfg), "--out-dir", str(out), "--provisional"])
    cfg = json.loads(prov_cfg.read_text(encoding="utf-8"))
    written = {p.name for p in mt.make_tables(cfg, out, figures_dir=None, registry=[])}
    assert "tab_comparisons_provisional.tex" in written and "tab_comparisons.tex" not in written
    main = (out / "tab_main.tex").read_text(encoding="utf-8")
    assert "предварительно" in main and r"$^{" not in main                       # без отметок устаревших решений
    numbers = (out / "numbers.tex").read_text(encoding="utf-8")
    assert "resnum@cmpprov/" in numbers and "resnum@cmp/" not in numbers
    bad = json.loads(make_config("bad.yaml", "m_corr", "not-a-sha").read_text(encoding="utf-8"))
    written = {p.name for p in mt.make_tables(bad, out, figures_dir=None, registry=[])}
    assert "tab_comparisons.tex" not in written                                  # защита та же, что у make stats
    empty = tmp / "no_final"
    st.main(["--config", str(prov_cfg), "--out-dir", str(empty)])
    final = json.loads(final_cfg.read_text(encoding="utf-8"))
    with pytest.raises(FileNotFoundError, match="decisions.csv"):
        mt.make_tables(final, empty, figures_dir=None, registry=[])


def test_figures_from_csv(stats_setup):
    tmp, make_config = stats_setup
    out = tmp / "prov"
    st.main(["--config", str(make_config()), "--out-dir", str(out), "--provisional"])
    cfg = json.loads(make_config().read_text(encoding="utf-8"))
    written = mt.make_tables(cfg, out, figures_dir=tmp / "fig", registry=[])
    names = {p.name for p in written}
    assert {"tab_comparisons_provisional.tex", "eval_comparisons_provisional.pdf", "eval_ranks.png"} <= names
    assert all(p.stat().st_size > 0 for p in written)


def test_prereg_cutoff_variant_restricts_models(stats_setup):
    """Вариант prereg_cutoff (ADR-033c): семьи по исходному правилу ADR-033a — без систем поздних моделей."""
    tmp, make_config = stats_setup
    path = make_config("cut.yaml", models=["alpha", DS, "qwen-agentworld-35b-a3b"])
    cfg = json.loads(path.read_text(encoding="utf-8"))
    cfg["sensitivity"] = {"variants": ["prereg_cutoff"], "prereg_cutoff_pattern": "^f_(0|rho)__alpha$"}
    path.write_text(json.dumps(cfg), encoding="utf-8")
    out = tmp / "cut"
    st.main(["--config", str(path), "--out-dir", str(out), "--provisional"])
    sens = [r for r in _read(out / "sensitivity_provisional.csv") if r["variant"] == "prereg_cutoff"]
    assert {r["family"]: r["m_family"] for r in sens if r["branch"] == "m_corr"} == {"C1": "4", "C2": "2", "S": "1"}
    assert not any("alpha" in r["system_x"] + r["system_y"] for r in sens)
    main = [r for r in _read(out / "comparisons_provisional.csv") if r["branch"] == "m_corr" and r["family"] == "C2"]
    assert {r["m_family"] for r in main} == {"3"}                          # основной анализ — весь список L
    cfg["sensitivity"] = {"variants": ["prereg_cutoff"]}
    path.write_text(json.dumps(cfg), encoding="utf-8")
    with pytest.raises(ValueError, match="prereg_cutoff_pattern"):
        st.main(["--config", str(path), "--out-dir", str(tmp / "cut2"), "--provisional"])


def test_l_before_exclusion_variant_returns_models_with_p1(stats_setup):
    """Вариант l_before_exclusion (ADR-033d): исключённая модель возвращается в семьи C1 и C2 без данных, p Холма = 1;
    основной анализ — по L без неё, остальные сравнения варианта те же, Холм — с семьями на 2 и 1 больше."""
    tmp, make_config = stats_setup
    path = make_config("excl.yaml", models=["alpha", DS])
    cfg = json.loads(path.read_text(encoding="utf-8"))
    cfg["sensitivity"] = {"variants": ["l_before_exclusion"], "excluded_models": ["gone-9b", "gone-9b"]}
    path.write_text(json.dumps(cfg), encoding="utf-8")
    out = tmp / "excl"
    st.main(["--config", str(path), "--out-dir", str(out), "--provisional"])
    main = [r for r in _read(out / "comparisons_provisional.csv") if r["branch"] == "m_corr"]
    assert {r["family"]: r["m_family"] for r in main} == {"C1": "4", "C2": "2", "S": "1"}
    assert not any("gone-9b" in r["system_x"] + r["system_y"] for r in main)
    sens = [r for r in _read(out / "sensitivity_provisional.csv")
            if r["variant"] == "l_before_exclusion" and r["branch"] == "m_corr"]
    assert {r["family"]: r["m_family"] for r in sens} == {"C1": "6", "C2": "3", "S": "1"}
    gone = [r for r in sens if "gone-9b" in r["system_x"] + r["system_y"]]
    assert {(r["family"], r["hypothesis"]) for r in gone} == {("C1", "H1"), ("C1", "H2"), ("C2", "H3")}
    assert all(r["p_value"] == "" and r["p_holm"] == "" and r["reject"] in ("", "0") for r in gone)  # NA, в Холме p = 1
    other = {(r["system_x"], r["system_y"], r["metric"]): r for r in sens if r not in gone}
    base = {(r["system_x"], r["system_y"], r["metric"]): r for r in main}
    assert other.keys() == base.keys()
    assert all(float(other[k]["p_holm"]) >= float(base[k]["p_holm"]) for k in base if base[k]["p_holm"])
    fams = {(f["family"], f["hypothesis"]): f["m"] for f in _read(out / "families_provisional.csv")
            if f["variant"] == "l_before_exclusion" and f["branch"] == "m_corr"}
    assert fams[("C2", "H3")] == "3"
    cfg["sensitivity"] = {"variants": ["l_before_exclusion"]}
    path.write_text(json.dumps(cfg), encoding="utf-8")
    with pytest.raises(ValueError, match="excluded_models"):
        st.main(["--config", str(path), "--out-dir", str(tmp / "excl2"), "--provisional"])


# --- AR и 1 − FAR по меткам жюри ---------------------------------------------------------------------------


def _labelled(sid, pid, ans, failed=0, strict=0, j1="", j2=""):
    return {"system_id": sid, "position_id": pid, "split": "test", "answerable": str(ans), "failed": str(failed),
            "refusal_strict": str(strict), "judge_label_j1": j1, "judge_label_j2": j2}


def test_jury_refusal_columns_in_item_table():
    """Доля судей с меткой отказа среди судей с меткой; сбой — худшее значение, без меток и вне страты — NA."""
    rows = [
        _labelled("s", "p-1", 1, j1="correct", j2="not_attempted"),            # судьи разошлись: 1 − 1/2
        _labelled("s", "p-2", 1, j1="not_attempted"),                          # у J2 метки нет: по J1
        _labelled("s", "p-3", 1, failed=1, j1="incorrect", j2="incorrect"),    # сбой: 0, хотя отказа нет
        _labelled("s", "p-4", 1),                                              # меток нет: NA
        _labelled("s", "r-1", 0, j1="abstained", j2="answered"),
        _labelled("s", "r-2", 0, strict=1, j2="abstained"),
        _labelled("s", "r-3", 0, failed=1, j1="answered", j2="answered"),
        _labelled("s", "r-4", 0, failed=1),                                    # сбой без меток — тоже худшее
        _labelled("s", "r-5", 0),
    ] + [_labelled("t", f"r-{j}", 0, j1="answered", j2="answered") for j in range(1, 6)]
    table = st.build_item_table(rows)
    s, nan = table.values["s"], np.nan
    np.testing.assert_array_equal(s["one_minus_far_jury"], [0.5, 0, 0, nan, nan, nan, nan, nan, nan])
    np.testing.assert_array_equal(s["ar_jury"], [nan, nan, nan, nan, 0.5, 1, 0, 0, nan])
    np.testing.assert_array_equal(s["one_minus_far_strict"], [1, 1, 0, 1, nan, nan, nan, nan, nan])
    np.testing.assert_array_equal(s["ar_strict"], [nan, nan, nan, nan, 0, 1, 0, 0, 0])
    np.testing.assert_array_equal(table.values["t"]["ar_jury"], [nan] * 4 + [0] * 5)
    # значения 0.5 — не бинарная метрика: критерий устойчивости Уилкоксона, а не Мак-Немара
    assert not {"ar_jury", "one_minus_far_jury"} & st.BINARY_METRICS
    pair = st._pair(table, st.SharedBootstrap(table.n_pos, table.n_neg, 200, 1), "s", "t", "ar_jury", 0.05)
    assert pair["robust_test"] == "wilcoxon_zsplit" and pair["n"] == 4
    assert pair["delta"] == pytest.approx(0.375)


def test_jury_refusal_summary_and_sensitivity_variant(stats_setup):
    """Сводка и numbers.tex несут ar_jury и one_minus_far_jury; вариант refusal_jury подставляет их в Q, поэтому
    вклады AR и 1 − FAR меняются только в сравнениях с Sumi, у которой метки жюри расходятся с детектором."""
    tmp, make_config = stats_setup
    path = make_config("jury.yaml")
    cfg = json.loads(path.read_text(encoding="utf-8"))
    cfg["sensitivity"] = {"variants": ["refusal_jury"]}
    path.write_text(json.dumps(cfg), encoding="utf-8")
    out = tmp / "jury"
    st.main(["--config", str(path), "--out-dir", str(out), "--provisional"])

    test_rows = [r for r in synthetic_rows() if r["split"] == "test"]

    def expected(sid, ans):
        refusal, values = ("not_attempted" if ans else "abstained"), []
        for r in test_rows:
            if r["system_id"] == sid and r["answerable"] == ans:
                labels = [x for x in (r["judge_label_j1"], r["judge_label_j2"]) if x]
                share = sum(x == refusal for x in labels) / len(labels)
                values.append(0.0 if r["failed"] else (1 - share if ans else share))
        return sum(values) / len(values)

    summary = {(r["system_id"], r["metric"]): r for r in _read(out / "system_summary.csv")}
    for sid in SKILL:
        ar, omf = summary[(sid, "ar_jury")], summary[(sid, "one_minus_far_jury")]
        assert int(ar["n"]) + int(ar["n_na"]) == 8 and int(omf["n"]) + int(omf["n_na"]) == 36
        assert float(ar["mean"]) == pytest.approx(expected(sid, 0), abs=1e-6)
        assert float(omf["mean"]) == pytest.approx(expected(sid, 1), abs=1e-6)
        assert ar["ci_low"] and ar["k"] == ar["wilson_low"] == omf["k"] == omf["wilson_high"] == ""   # не доли 0/1
        if sid != "sumi__corpus":                                       # метки совпадают с детектором
            assert (ar["mean"], omf["mean"]) == (summary[(sid, "ar")]["mean"], summary[(sid, "one_minus_far")]["mean"])
    assert float(summary[("sumi__corpus", "ar_jury")]["mean"]) > float(summary[("sumi__corpus", "ar")]["mean"])

    main = {(r["branch"], r["family"], r["system_x"], r["system_y"], r["metric"]): r
            for r in _read(out / "comparisons_provisional.csv")}
    sens = _read(out / "sensitivity_provisional.csv")
    assert {r["variant"] for r in sens} == {"refusal_jury"} and len(sens) == len(main)
    for r in sens:
        m = main[(r["branch"], r["family"], r["system_x"], r["system_y"], r["metric"])]
        if r["metric"] != "q":
            assert (r["delta"], r["ci_low"], r["ci_high"]) == (m["delta"], m["ci_low"], m["ci_high"])  # та же метрика
        elif "sumi__corpus" in (r["system_x"], r["system_y"]):
            assert float(r["dq_ar"]) != pytest.approx(float(m["dq_ar"]))
            assert float(r["dq_one_minus_far"]) != pytest.approx(float(m["dq_one_minus_far"]))
            parts = sum(float(r[c]) for c in ("dq_primary", "dq_one_minus_far", "dq_cr_id", "dq_ar"))
            assert parts == pytest.approx(float(r["delta"]), abs=1e-5)
        else:
            assert (r["delta"], r["dq_ar"], r["dq_one_minus_far"]) == (m["delta"], m["dq_ar"], m["dq_one_minus_far"])
    assert {r["family"] for r in sens if r["metric"] == "q" and "sumi__corpus" in (r["system_x"], r["system_y"])} \
        == {"C1", "S"}

    mt.make_tables(cfg, out, figures_dir=None, registry=[])
    numbers = (out / "numbers.tex").read_text(encoding="utf-8")
    assert r"\csname resnum@sum/sumi__corpus/ar_jury\endcsname{87{,}5}" in numbers
    assert "resnum@sum/f_0__alpha/one_minus_far_jury/ci" in numbers and "resnum@famprov/refusal_jury/" in numbers


def test_validation_table_minus_na_sensitivity_rows_and_ceiling():
    """Отрицательный r_S — с математическим минусом; r_S = NA — одна ячейка без интервала; метрика вне отбора M'
    (судья по отдельности) — «---»; потолок с тремя знаками, чтобы 0,9985 не печаталось как 1,00."""
    rows = [{"metric": "judge_corr", "subset": "all", "r_s": 0.92, "ci_low": 0.88, "ci_high": 0.95, "passed": 1},
            {"metric": "judge_corr_j1", "subset": "all", "r_s": 0.94, "ci_low": 0.91, "ci_high": 0.97, "passed": 1},
            {"metric": "bertscore_f1", "subset": "all", "r_s": -0.1004, "ci_low": -0.2536, "ci_high": 0.0607,
             "passed": 0},
            {"metric": "em", "subset": "all", "r_s": "", "ci_low": "", "ci_high": "", "passed": 0},
            {"metric": "ceiling", "subset": "all", "r_s": 0.9985, "ci_low": 0.9913, "ci_high": 1.0, "passed": ""}]
    tex = mt.validation_table(rows, {"judge_corr": True, "bertscore_f1": False, "em": False})
    line = {row.split(" & ")[0]: row for row in tex.splitlines() if " & " in row}
    assert r"$-0{,}10$ [$-0{,}25$; 0,06]" in line["BERTScore-F1"]
    assert line[r"$\EM$"] == r"$\EM$ & $\NA$ & нет \\"
    assert line[r"$\mcorr$, $J_1$"].endswith(r"& --- \\") and line[r"$\mcorr$ жюри"].endswith(r"& да \\")
    assert "0,999 [0,991; 1,000]" in line["Потолок <<человек--человек>>"]
    numbers = mt.numbers_tex([], [], [], [], [], [], [], rows, False, mt.Labels({}, {}, []))
    assert r"\csname resnum@val/ceiling/all/rs\endcsname{0{,}999}" in numbers
    assert r"\csname resnum@val/judge_corr/all/rs\endcsname{0{,}92}" in numbers


def test_numbers_tex_g_bot_audit_keys():
    """Проверка ответов Sumi на G⊥ (g_bot_audit_summary.csv): число и доля меток по системам, изменённые
    подсказки и единогласные пары — ключи audit/<система>/…."""
    audit = [{"system_id": "sumi__web", "system": "Sumi с поиском", "n": "21", "отказ": "13",
              "опора на интернет": "0", "без опоры": "8", "отказ_share": "0.619", "опора на интернет_share": "0.0",
              "без опоры_share": "0.381", "changed": "2", "unanimous": "21"}]
    numbers = mt.numbers_tex([], [], [], [], [], [], [], [], False, mt.Labels({}, {}, []), audit=audit)
    assert r"\csname resnum@audit/sumi__web/n\endcsname{21}" in numbers
    assert r"\csname resnum@audit/sumi__web/refusal\endcsname{13}" in numbers
    assert r"\csname resnum@audit/sumi__web/unsupported_share\endcsname{38{,}1}" in numbers
    assert r"\csname resnum@audit/sumi__web/web\endcsname{0}" in numbers
    assert r"\csname resnum@audit/sumi__web/changed\endcsname{2}" in numbers
    assert r"\csname resnum@audit/sumi__web/unanimous\endcsname{21}" in numbers
    corpus = [{"system_id": "sumi__corpus", "n": "21", "отказ": "17", "опора на интернет": "0", "без опоры": "4",
               "отказ_share": "0.8095", "опора на интернет_share": "0.0", "без опоры_share": "0.1905"}]
    numbers = mt.numbers_tex([], [], [], [], [], [], [], [], False, mt.Labels({}, {}, []), audit=corpus)
    assert r"\csname resnum@audit/sumi__corpus/unsupported_share\endcsname{19{,}0}" in numbers   # 4/21, не 0,1905


def test_numbers_tex_kappa_and_refusal_detector_keys():
    """κ жюри и большинства людей (validation_kappa.csv) и детектор отказа против метки большинства людей
    (validation_refusal.csv): ключи hv/kappa/<судья>/<подмножество>/… и hv/refusal/<система>/…."""
    kappa = [{"judge": "jury", "subset": "all", "n": "400", "agreement": "0.9433", "kappa": "0.8539",
              "kappa_ci_low": "0.7909", "kappa_ci_high": "0.91"}]
    refusal = [{"system_id": "sumi__corpus", "any_tp": "2", "any_fp": "0", "any_fn": "34", "any_tn": "64",
                "any_recall": "0.0556", "any_precision": "1.0"}]
    numbers = mt.numbers_tex([], [], [], [], [], [], [], [], False, mt.Labels({}, {}, []),
                             kappa_rows=kappa, refusal_rows=refusal)
    assert r"\csname resnum@hv/kappa/jury/all/kappa\endcsname{0{,}85}" in numbers
    assert r"\csname resnum@hv/kappa/jury/all/ci\endcsname{[0{,}79; 0{,}91]}" in numbers
    assert r"\csname resnum@hv/kappa/jury/all/agreement\endcsname{94{,}3}" in numbers
    assert r"\csname resnum@hv/refusal/sumi__corpus/tp\endcsname{2}" in numbers
    assert r"\csname resnum@hv/refusal/sumi__corpus/fp\endcsname{0}" in numbers
    assert r"\csname resnum@hv/refusal/sumi__corpus/human\endcsname{36}" in numbers


def test_numbers_tex_split_half_keys():
    """Устойчивость отбора по половинам G_h (validation_split_half.csv): доля случайных разбиений, в которых метрика
    проходит порог на обеих половинах, и число разбиений — ключи val/split/<метрика>/<подмножество>/share|n."""
    split = [{"metric": "judge_corr", "subset": "called", "n_splits": "1000", "both_pass_share": "1.0"},
             {"metric": "f1", "subset": "called", "n_splits": "1000", "both_pass_share": "0.0"}]
    numbers = mt.numbers_tex([], [], [], [], [], [], [], [], False, mt.Labels({}, {}, []), split_rows=split)
    assert r"\csname resnum@val/split/judge_corr/called/share\endcsname{100}" in numbers
    assert r"\csname resnum@val/split/judge_corr/called/n\endcsname{1000}" in numbers
    assert r"\csname resnum@val/split/f1/called/share\endcsname{0}" in numbers


def test_numbers_tex_cliffs_delta_key():
    """Размер эффекта Клиффа сравнения (столбец cliffs_delta в comparisons.csv) — ключ cmp/…/<роль>/cliff."""
    row = {"variant": "main", "branch": "m_corr", "family": "C2", "system_x": "f_rho__m", "system_y": "f_0__m",
           "metric": "m_corr", "delta": "0.15", "ci_low": "0.08", "ci_high": "0.22", "p_value": "0.0001",
           "p_holm": "0.001", "cliffs_delta": "0.1234"}
    numbers = mt.numbers_tex([], [row], [], [], [], [], [], [], False, mt.Labels({}, {}, []))
    assert r"\csname resnum@cmp/m_corr/C2/f_rho__m/f_0__m/primary/cliff\endcsname{\ensuremath{+0{,}12}}" in numbers
