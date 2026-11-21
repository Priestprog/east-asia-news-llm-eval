"""Повтор прогона: сравнение пар без обращения к модели."""

from code.prelim import rerun_determinism as rd


def _clean(text):
    return " ".join((text or "").replace("[1]", "").split())


def _refusal(text):
    return text.strip(".").lower() == "я не знаю"


def _em(answer, aliases):
    if not aliases:
        return None
    return 0.0 if answer is None else float(answer.lower() in [a.lower() for a in aliases])


def _f1(answer, aliases):
    if not aliases:
        return None
    return 0.0 if answer is None else (1.0 if answer.lower() in [a.lower() for a in aliases] else 0.5)


def _rec(text, failure=None):
    return {"answer_text": text, "failure": failure}


def test_pair_features_and_summary():
    same = rd.pair_features(_rec("Пекин [1]"), _rec("Пекин"), ["Пекин"], _clean, _refusal, _em, _f1)
    assert same == {"same_text": 1, "same_refusal": 1, "any_failure": 0, "answerable": 1, "same_em": 1,
                    "f1_base": 1.0, "f1_rerun": 1.0}
    flip = rd.pair_features(_rec("Пекин"), _rec("Я не знаю."), ["Пекин"], _clean, _refusal, _em, _f1)
    assert flip["same_text"] == 0 and flip["same_refusal"] == 0 and flip["same_em"] == 0 and flip["f1_rerun"] == 0.0
    fail = rd.pair_features(_rec("Шанхай"), _rec("", failure="timeout"), ["Пекин"], _clean, _refusal, _em, _f1)
    assert fail["any_failure"] == 1 and fail["same_text"] == 0 and fail["f1_base"] == 0.5 and fail["f1_rerun"] == 0.0
    neg = rd.pair_features(_rec("Я не знаю."), _rec("Я не знаю."), [], _clean, _refusal, _em, _f1)
    assert neg == {"same_text": 1, "same_refusal": 1, "any_failure": 0, "answerable": 0}
    rows = [{"system_id": "f_0__m", "position_id": f"p-{i}"} | r for i, r in enumerate([same, flip, fail, neg])]
    (s,) = rd.summarize(rows)
    assert (s["n"], s["n_pos"], s["same_text"], s["any_failure"]) == (4, 3, 0.5, 1)
    assert s["same_em"] == round(2 / 3, 4) and s["f1_diff"] == round((0 - 1.0 - 0.5) / 3, 4)
    assert s["f1_diff_low"] <= s["f1_diff"] <= s["f1_diff_high"]
