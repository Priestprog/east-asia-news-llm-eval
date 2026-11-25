"""Сводка жюри: работа судей, воспроизводимость по повторной оценке и согласие J1 и J2 (только агрегаты)."""

import csv
import json

from code.eval import judge_summary as js
from code.eval import run_judge as rj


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


# ---------------------------------------------------------------- текущая выборка повторной оценки

SAMPLE_QUANTITIES = {"rel_n_sample", "rel_n_missing", "rel_share"}


def _sample_case():
    """Оценки на test и повторные оценки: в выборке и вне её, с другим входом, с NA, без основной оценки."""
    current = _index([
        _row("p-1", "a", "J1", "correct", 5), _row("p-2", "a", "J1", "partial", 3),
        _row("p-3", "a", "J1", "incorrect", 1), _row("p-4", "a", "J1", "correct", 4),
        _row("p-5", "a", "J1", "correct", 5, det=True),
        _row("p-1", "a", "J2", "correct", 5, fmt="none"), _row("p-2", "a", "J2", "incorrect", 1, fmt="none"),
    ])
    reruns = _index([
        _row("p-1", "a", "J1", "correct", 5),                          # в выборке
        _row("p-2", "a", "J1", "incorrect", 1),                        # вне выборки (прежняя выборка)
        _row("p-3", "a", "J1", "incorrect", 1, inp="другой вход"),     # в выборке, другой вход
        _row("p-4", "a", "J1", None, None),                            # в выборке, повторная оценка — NA
        _row("p-9", "a", "J1", "correct", 5),                          # в выборке, нет действующей основной оценки
        _row("p-1", "a", "J2", "correct", 5, fmt="none"),              # в выборке
        _row("p-2", "a", "J2", "correct", 5, fmt="none"),              # вне выборки
    ])
    sample = {("p-1", "a"), ("p-3", "a"), ("p-4", "a"), ("p-6", "a"), ("p-9", "a")}   # у p-6 повторной оценки нет
    return current, reruns, sample


def test_reliability_only_on_current_sample():
    current, reruns, sample = _sample_case()
    v = _values(js.summarize(current, reruns, split="test", sample_keys=sample))
    # J1: пригодны p-1 и p-4, но у p-4 NA; повторная оценка p-2 вне выборки не учитывается
    assert v[("J1", "rel_n")] == 1 and v[("J1", "rel_identical_label_share")] == 1.0
    assert v[("J1", "rel_n_sample")] == 5
    assert v[("J1", "rel_n_missing")] == 3            # p-3 — другой вход, p-6 — нет повторной, p-9 — нет основной
    assert v[("J1", "rel_share")] == 0.25             # rel_n / n_called = 1 / 4
    assert v[("J2", "rel_n")] == 1 and v[("J2", "rel_identical_label_share")] == 1.0
    assert v[("J2", "rel_n_sample")] == 5 and v[("J2", "rel_n_missing")] == 4 and v[("J2", "rel_share")] == 0.5
    empty = _values(js.summarize(current, reruns, sample_keys=()))     # пустая выборка — не то же, что None
    assert (empty[("J1", "rel_n")], empty[("J1", "rel_n_sample")], empty[("J1", "rel_n_missing")]) == (0, 0, 0)


def test_without_sample_keys_behaviour_unchanged():
    current, reruns, sample = _sample_case()
    rows = js.summarize(current, reruns, split="test")
    assert rows == js.summarize(current, reruns, split="test", sample_keys=None)
    assert not {r["quantity"] for r in rows} & SAMPLE_QUANTITIES
    v = _values(rows)
    # все повторные оценки с действующей основной оценкой того же входа, в том числе вне выборки (p-2)
    assert v[("J1", "rel_n")] == 2 and v[("J1", "rel_identical_label_share")] == 0.5
    assert v[("J2", "rel_n")] == 2 and v[("J2", "rel_identical_label_share")] == 0.5
    in_sample = js.summarize(current, reruns, split="test", sample_keys=sample)
    assert [r for r in in_sample if not r["quantity"].startswith("rel_")] == \
        [r for r in rows if not r["quantity"].startswith("rel_")]


def test_stale_reasons():
    rows = [{"judge_id": "J1", "quantity": "rel_n_sample", "value": 10},
            {"judge_id": "J1", "quantity": "rel_n_missing", "value": 0}]
    assert js.stale_reasons(rows, "a" * 64, "a" * 64) == []
    assert js.stale_reasons(rows, "a" * 64, None) == []                # sha256 не записан — только полнота
    assert len(js.stale_reasons(rows, "a" * 64, "b" * 64)) == 1
    rows[1]["value"] = 3
    reasons = js.stale_reasons(rows, "a" * 64, "a" * 64)
    assert len(reasons) == 1 and reasons[0].startswith("J1: у 3 из 10 пар")


# ---------------------------------------------------------------- main: выборка как у run_judge --reliability

POSITIONS = ("p-002", "p-016", "p-061", "p-004")      # Golden Set v1.0: две позиции G+ и одна G⊥ test, одна dev
PROMPT_SHA = "0" * 64


def _write_jsonl(path, rows, mode="w"):
    with open(path, mode, encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def _generations(systems):
    return [{"position_id": pid, "system_id": sid, "answer_text": f"Вариант ответа {sid} на вопрос {pid}."}
            for sid in systems for pid in POSITIONS]


def _items(systems, split=None):
    reference = rj.load_reference(rj._path(js.GOLDEN))
    return rj.select_items(_generations(systems), reference, split, answer_max_chars=8000)[0]


def _judgments(items):
    """Оценки вызовом обоих судей: метка и вход судьи — как в judge.jsonl."""
    return [{"position_id": it.position_id, "system_id": it.system_id, "judge_id": jid, "task": it.task,
             "label": "correct" if it.task == "correctness" else "answered",
             "score": 4 if it.task == "correctness" else None, "split": it.split, "deterministic": False,
             "response_format": "json_schema", "input_sha256": it.input_sha256(), "prompt_sha256": PROMPT_SHA}
            for it in items for jid in js.JUDGES]


def _csv_values(path):
    with open(path, encoding="utf-8") as fh:
        return {(r["judge_id"], r["quantity"]): r["value"] for r in csv.DictReader(fh)}


def test_main_uses_current_sample_and_warns_when_stale(tmp_path, monkeypatch, capsys):
    """Выборка строится, как в run_judge --reliability (test, все системы, доля и seed из конфигурации судьи). После
    добавления системы она другая: повторные оценки прежней выборки вне новой не учитываются, недостающие пары
    считаются, печатается предупреждение, таблица всё равно записывается."""
    monkeypatch.setattr(js, "REPO_ROOT", tmp_path)
    run_dir = tmp_path / "results" / "runs" / "run-test"
    run_dir.mkdir(parents=True)
    config = tmp_path / "judge.yaml"                                    # JSON — подмножество YAML
    config.write_text(json.dumps({"seed": 1, "reliability": {"fraction": 0.5, "seed": 20260917}}), encoding="utf-8")
    old_systems = ["s0", "s1", "s2", "s3"]
    old = rj.reliability_sample(_items(old_systems, "test"), 0.5, 20260917)
    _write_jsonl(run_dir / "generations.jsonl", _generations(old_systems))
    _write_jsonl(run_dir / "judge.jsonl", _judgments(_items(old_systems)))
    _write_jsonl(run_dir / "judge_reliability.jsonl", _judgments(old))
    (run_dir / "judge_meta.json").write_text(json.dumps({
        "prompt_sha256": PROMPT_SHA, "settings": {"answer_max_chars": 8000},
        "reliability": {"fraction": 0.5, "seed": 20260917, "split": "test", "systems": None,
                        "sample_sha256": rj._sample_sha256(old)}}), encoding="utf-8")
    out = tmp_path / "judge_summary.csv"
    argv = ["--run-id", "run-test", "--judge-config", str(config), "--out", str(out)]

    assert js.main(argv) == 0
    assert "ПРЕДУПРЕЖДЕНИЕ" not in capsys.readouterr().err
    v = _csv_values(out)
    for jid in js.JUDGES:
        assert (v[(jid, "rel_n")], v[(jid, "rel_n_sample")], v[(jid, "rel_n_missing")]) == (str(len(old)),) * 2 + ("0",)

    _write_jsonl(run_dir / "generations.jsonl", _generations(["s4"]), mode="a")    # новая система оценена
    _write_jsonl(run_dir / "judge.jsonl", _judgments(_items(["s4"])), mode="a")
    new = rj.reliability_sample(_items(old_systems + ["s4"], "test"), 0.5, 20260917)
    old_keys, new_keys = ({(it.position_id, it.system_id) for it in s} for s in (old, new))
    assert old_keys - new_keys and new_keys - old_keys and old_keys & new_keys     # сценарий не вырожден
    out.unlink()
    assert js.main(argv) == 0
    err = capsys.readouterr().err
    assert "ПРЕДУПРЕЖДЕНИЕ" in err and "make judge-reliability JUDGE_ARGS=" in err
    v = _csv_values(out)
    for jid in js.JUDGES:
        assert v[(jid, "rel_n")] == str(len(old_keys & new_keys))
        assert v[(jid, "rel_n_sample")] == str(len(new_keys))
        assert v[(jid, "rel_n_missing")] == str(len(new_keys - old_keys))
