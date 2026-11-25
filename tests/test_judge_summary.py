"""Сводка жюри: работа судей, воспроизводимость по повторной оценке и согласие J1 и J2 (только агрегаты)."""

import csv

from code.eval import judge_summary as js


def _row(pid, sid, jid, label, score, task="correctness", split="test", det=False, fmt="json_schema", inp="x"):
    return {"position_id": pid, "system_id": sid, "judge_id": jid, "label": label, "score": score, "task": task,
            "split": split, "deterministic": det, "response_format": fmt, "input_sha256": inp,
            "rationale": "секретное обоснование"}


def _index(rows):
    return {(r["position_id"], r["system_id"], r["judge_id"]): r for r in rows}


def _values(rows):
    return {(r["judge_id"], r["quantity"]): r["value"] for r in rows}


def test_counts_reliability_and_jury():
    current = _index([
        _row("p-1", "a", "J1", "correct", 5), _row("p-1", "a", "J2", "correct", 5, fmt="none"),
        _row("p-2", "a", "J1", "partial", 3), _row("p-2", "a", "J2", "incorrect", 1, fmt="none"),
        _row("p-3", "a", "J1", "correct", 5, det=True), _row("p-3", "a", "J2", "correct", 5, det=True),
        _row("p-4", "a", "J1", "incorrect", 0), _row("p-4", "a", "J2", None, None, fmt="none"),
        _row("r-1", "a", "J1", "abstained", None, task="abstention"),
        _row("r-1", "a", "J2", "abstained", None, task="abstention", fmt="none"),
        _row("d-1", "a", "J1", "correct", 5, split="dev"), _row("d-1", "a", "J2", "incorrect", 0, split="dev"),
    ])
    reruns = _index([
        _row("p-1", "a", "J1", "correct", 5), _row("p-2", "a", "J1", "partial", 2),
        _row("p-4", "a", "J1", "incorrect", 0, inp="другой вход"),   # другой вход — не сравнивается
        _row("p-1", "a", "J2", "correct", 5, fmt="none"),
    ])
    v = _values(js.summarize(current, reruns, split="test"))
    assert v[("J1", "n")] == 5 and v[("J1", "n_called")] == 4 and v[("J1", "n_na")] == 0
    assert v[("J2", "n_na")] == 1 and v[("J2", "text_parsed")] == 4 and v[("J2", "text_parsed_share")] == 1.0
    assert v[("J1", "rel_n")] == 2 and v[("J1", "rel_identical_label_share")] == 1.0
    assert v[("J1", "rel_identical_score_share")] == 0.5
    assert v[("J2", "rel_n")] == 1
    assert v[("jury", "correctness_n")] == 2           # p-1, p-2: обе оценки вызовом, обе с меткой
    assert v[("jury", "correctness_identical_label_share")] == 0.5
    assert v[("jury", "abstention_n")] == 1


def test_csv_has_only_aggregates(tmp_path):
    current = _index([_row("p-1", "a", "J1", "correct", 5), _row("p-1", "a", "J2", "correct", 5)])
    path = js.write_csv(js.summarize(current, {}), tmp_path / "judge_summary.csv")
    rows = list(csv.DictReader(open(path, encoding="utf-8")))
    assert set(rows[0]) == {"judge_id", "quantity", "value"}
    assert "секретное" not in path.read_text(encoding="utf-8")
    assert {r["value"] for r in rows if r["quantity"] == "rel_n"} == {"0"}
