"""Диагностика строк Sumi: веб-выдача, различие переведённых запросов двух режимов, неразрешённые ссылки."""

import csv

from code.eval import sumi_diagnostics as sd


def _rec(pid, sid, query, n_web=0, split="test", status="ok", unresolved=0):
    return {"position_id": pid, "system_id": sid, "split": split,
            "sumi": {"status": status, "translated_query": query, "n_web": n_web,
                     "n_unresolved_citations": unresolved}}


def _values(rows):
    return {(r["system_id"], r["quantity"]): r["value"] for r in rows}


def test_counts_shares_and_query_differences():
    records = [
        _rec("p-1", "sumi__corpus", "Bridge opened in May?"),
        _rec("p-1", "sumi__web", "Bridge  opened in may", n_web=3),          # различие только в регистре и знаках
        _rec("p-2", "sumi__corpus", "Who signed the deal?", unresolved=1),
        _rec("p-2", "sumi__web", "Which official signed the agreement?", n_web=0),
        _rec("p-3", "sumi__corpus", "Same query"),
        _rec("p-3", "sumi__web", "Old record", n_web=0),
        _rec("p-3", "sumi__web", "Same query", n_web=5),                     # последняя запись заменяет прежнюю
        _rec("p-4", "sumi__corpus", "Only corpus"),                          # нет пары
        _rec("d-1", "sumi__corpus", "Dev", split="dev"),
        _rec("d-1", "sumi__web", "Dev other", split="dev", n_web=2),
        _rec("p-5", "f_0__model", "not sumi"),
    ]
    v = _values(sd.diagnostics(records, split="test"))
    assert v[("sumi__corpus", "n")] == 4 and v[("sumi__web", "n")] == 3
    assert v[("sumi__web", "web_nonempty")] == 2
    assert abs(v[("sumi__web", "web_nonempty_share")] - 2 / 3) < 1e-6
    assert abs(v[("sumi__web", "mean_n_web")] - 8 / 3) < 1e-6
    assert v[("sumi__corpus", "unresolved")] == 1 and v[("sumi__corpus", "unresolved_share")] == 0.25
    assert v[("sumi", "n_pairs")] == 3 and v[("sumi", "query_missing")] == 0
    assert v[("sumi", "query_differ")] == 2 and v[("sumi", "query_differ_norm")] == 1
    assert abs(v[("sumi", "query_differ_norm_share")] - 1 / 3) < 1e-6


def test_missing_query_and_empty_split(tmp_path):
    records = [_rec("p-1", "sumi__corpus", None), _rec("p-1", "sumi__web", "Q", n_web=1)]
    v = _values(sd.diagnostics(records))
    assert v[("sumi", "query_missing")] == 1 and v[("sumi", "query_differ_share")] is None
    empty = _values(sd.diagnostics(records, split="dev"))
    assert empty[("sumi__web", "n")] == 0 and empty[("sumi__web", "web_nonempty_share")] is None
    path = sd.write_csv(sd.diagnostics(records), tmp_path / "sumi_diagnostics.csv")
    rows = list(csv.DictReader(open(path, encoding="utf-8")))
    assert rows[0].keys() == {"system_id", "quantity", "value"}
    assert {r["value"] for r in rows if r["quantity"] == "query_differ_share"} == {""}
    assert "Q" not in path.read_text(encoding="utf-8").split(",")  # тексты запросов в таблицу не попадают
