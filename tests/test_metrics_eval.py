"""Метрики по эталону, цитирования, отказа и статистика парных сравнений на ручных примерах."""

import pytest

from code.eval.metrics_abstention import abstention_indicator, abstention_rate, false_abstention_rate
from code.eval.metrics_citation import (citation_precision_id, citation_recall_id, parse_bracket_citations,
                                        strip_bracket_citations)
from code.eval.metrics_reference import bertscore_f1, bertscore_pair_key, exact_match, token_f1
from code.eval.stats import cliffs_delta, holm_correction, mcnemar_exact, paired_comparison, wilcoxon_signed_rank
from code.systems.openai_compat import model_matches, strip_reasoning
from code.systems.abstention import detect_abstention


def test_exact_match_aliases_and_na():
    aliases = ["1 апреля 2023 года", "2023-04-01"]
    assert exact_match("1 апреля 2023 года.", aliases) == 1.0
    assert exact_match("«2023-04-01»", aliases) == 1.0
    assert exact_match("2 апреля", aliases) == 0.0
    assert exact_match("Я не знаю.", aliases) == 0.0     # отказ на G+ — ноль
    assert exact_match(None, aliases) == 0.0
    assert exact_match("что угодно", []) is None          # G⊥ — NA


def test_token_f1_lemmas_and_max_over_aliases():
    # «Пекине» → «пекин»: лемматизация даёт полное совпадение
    assert token_f1("в Пекине", ["в Пекин"]) == pytest.approx(1.0)
    # P = 1/3, R = 1 → F1 = 0.5; второй алиас хуже
    assert token_f1("столица Японии Токио", ["Токио", "Осака"]) == pytest.approx(0.5)
    assert token_f1("Осака", ["Токио"]) == 0.0
    assert token_f1("Я не знаю.", ["Токио"]) == 0.0
    assert token_f1("Токио", []) is None


def test_citation_metrics():
    assert citation_precision_id({1, 2}, {2, 3}) == 0.5
    assert citation_precision_id(set(), {2, 3}) is None   # Ŝ = ∅ — NA
    assert citation_precision_id({2}, {2}, n_unresolved=1) == 0.5
    assert citation_recall_id({2}, {2, 3}) == 0.5
    assert citation_recall_id(set(), {2, 3}) == 0.0       # без цитат — ноль
    assert citation_recall_id({2}, set()) is None         # G⊥ — NA


def test_bracket_citations():
    text = "Токио [123456], а также [234567, 345678] и снова [123456]."
    assert parse_bracket_citations(text) == [123456, 234567, 345678]
    assert parse_bracket_citations("в [2] источниках") == []   # короткие числа — не идентификаторы
    assert strip_bracket_citations(text) == "Токио, а также и снова."


def test_abstention():
    assert detect_abstention("Я не знаю.")
    assert detect_abstention("я не знаю")
    assert detect_abstention("Я не знаю. В документах нет данных. [123456]")
    assert detect_abstention("")
    assert not detect_abstention("Не знаю точно, но Токио")
    assert detect_abstention("Я не знаю, что сказать.")   # правило по нормализованному префиксу «я не знаю»
    assert not detect_abstention("Я не знаток, но Токио")
    assert abstention_indicator(["Я не знаю.", None, "Токио"]) == [1, 1, 0]
    assert abstention_rate(["Я не знаю.", "Токио"]) == 0.5
    assert false_abstention_rate(["Токио", "Осака", "Я не знаю.", "Киото"]) == 0.25
    assert abstention_rate([]) is None and false_abstention_rate([]) is None


def test_strip_reasoning_and_model_check():
    assert strip_reasoning("<think>рассуждение</think>\n\nТокио.") == "Токио."
    assert strip_reasoning("<think>оборвалось на max_tokens") == ""
    assert strip_reasoning("рассуждение</think>Токио") == "Токио"
    assert strip_reasoning("<answer>Токио<|end_of_box|></answer>") == "Токио"
    assert model_matches("/models/hf/Qwen3.8-27B-Q6_K.gguf", "Qwen3.8-27B")
    assert model_matches("GLM-4.1V-9B-Thinking-BF16", "GLM-4.1V-9B-Thinking-BF16")
    assert not model_matches("/models/hf/Qwen3.8-27B-TurboFCFusion-Q6_K.gguf", "Qwen3.8-27B")
    assert not model_matches("/models/hf/Hy-MT2-30B-A3B-Q4_K_M.gguf", "Qwen3.8-27B")
    assert not model_matches("", "Qwen3.8-27B")


def test_holm_correction():
    # p = (0.01, 0.04, 0.03): упорядочено 0.01·3 = 0.03, 0.03·2 = 0.06, max(0.06, 0.04·1) = 0.06
    assert holm_correction([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    assert holm_correction([0.5, 0.9]) == pytest.approx([1.0, 1.0])
    assert holm_correction([]) == []


def test_cliffs_delta():
    assert cliffs_delta([3, 4], [1, 2]) == 1.0
    assert cliffs_delta([1, 2], [3, 4]) == -1.0
    assert cliffs_delta([1, 2], [1, 2]) == 0.0
    assert cliffs_delta([2], [1, 2, 3]) == 0.0


def test_mcnemar_exact():
    # 6 дискордантных пар (1, 0) и 0 пар (0, 1): p = 2 · 0.5^6
    x = [1] * 6 + [1, 0]
    y = [0] * 6 + [1, 0]
    assert mcnemar_exact(x, y) == pytest.approx(2 * 0.5 ** 6)
    assert mcnemar_exact([1, 0], [1, 0]) == 1.0


def test_wilcoxon_signed_rank():
    from scipy import stats as sps

    x = [0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2]
    y = [0.1, 0.2, 0.3, 0.1, 0.2, 0.4, 0.1, 0.0]
    res = wilcoxon_signed_rank(x, y)
    ref = sps.wilcoxon([a - b for a, b in zip(x, y)], zero_method="zsplit")
    assert res.p_value == pytest.approx(ref.pvalue)
    assert res.n == 7
    assert wilcoxon_signed_rank([1, 1], [1, 1]).p_value == 1.0


def test_paired_comparison_uses_common_items():
    x = {"a": 1.0, "b": 0.5, "c": None, "d": 1.0}
    y = {"a": 0.0, "b": 0.5, "c": 1.0}
    row = paired_comparison(x, y, "f1", B=200)
    assert row["n"] == 2 and row["delta"] == pytest.approx(0.5)
    assert row["test"] == "wilcoxon_zsplit"
    assert paired_comparison(x, y, "em", B=200)["test"] == "mcnemar_exact"


class _FakeBertScorer:
    """Замена ``bert_score.BERTScorer``: 1 при совпадении, −0,3 для ответа «минус», иначе 0,6."""
    hash = "fake_L1_no-idf"

    def __init__(self):
        self.calls = []

    def score(self, cands, refs):
        self.calls.append(list(zip(cands, refs)))
        return None, None, [1.0 if c == r else (-0.3 if c == "минус" else 0.6) for c, r in zip(cands, refs)]


def test_bertscore_max_over_aliases_na_refusal_and_clipping():
    scorer = _FakeBertScorer()
    out = bertscore_f1(["Пекин", None, "минус", "Сеул", "", "Пекин"],
                       [["Бэйцзин", "Пекин"], ["Токио"], ["Сеул"], [], ["Осака"], ["Пекин"]], scorer=scorer)
    assert out == [1.0, 0.0, 0.0, None, 0.0, 1.0]   # максимум по алиасам; отказ и пустой ответ — 0; G⊥ — NA
    assert len(scorer.calls) == 1                   # отрицательное значение обрезано до 0
    assert sorted(scorer.calls[0]) == sorted([("Пекин", "Бэйцзин"), ("Пекин", "Пекин"), ("минус", "Сеул")])


def test_bertscore_pair_cache():
    scorer, cache = _FakeBertScorer(), {}
    assert bertscore_f1(["Пекин"], [["Бэйцзин"]], scorer=scorer, cache=cache) == [0.6]
    assert cache == {bertscore_pair_key(scorer.hash, "Пекин", "Бэйцзин"): 0.6}
    assert bertscore_f1(["Пекин"], [["Бэйцзин"]], scorer=scorer, cache=cache) == [0.6]
    assert len(scorer.calls) == 1                   # вторая оценка — из кэша
    with pytest.raises(ValueError):
        bertscore_f1(["Пекин"], [["Пекин"], ["Сеул"]], scorer=scorer)


def test_bertscore_chunks_same_values_and_report_progress():
    """Расчёт частями даёт те же значения, что одним вызовом; после каждой части — on_chunk с новыми парами."""
    answers = ["Пекин", "минус", "Сеул", "Токио", "Пекин"]
    aliases = [["Бэйцзин", "Пекин"], ["Сеул"], ["Сеул"], ["Осака"], ["Пекин"]]
    whole = bertscore_f1(answers, aliases, scorer=_FakeBertScorer())
    scorer, cache, seen = _FakeBertScorer(), {}, []
    parts = bertscore_f1(answers, aliases, scorer=scorer, cache=cache, chunk_size=2,
                         on_chunk=lambda new, done, total: seen.append((len(new), done, total)))
    assert parts == whole == [1.0, 0.0, 1.0, 0.6, 1.0]
    assert [len(c) for c in scorer.calls] == [2, 2, 1]                  # 5 уникальных пар частями по 2
    assert seen == [(2, 2, 5), (2, 4, 5), (1, 5, 5)] and len(cache) == 5
