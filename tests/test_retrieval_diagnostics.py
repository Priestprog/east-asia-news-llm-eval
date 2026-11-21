"""Диагностика ретривера: вид письма, год в вопросе и признаки записи без текстов."""

from code.prelim import retrieval_diagnostics as rd


def test_script_of_and_gold_script():
    assert rd.script_of("为庆祝复活节以及发放新一轮政府消费券") == "simplified"
    assert rd.script_of("高鐵香港段今日起重啟跨省長途列車服務") == "traditional"
    assert rd.script_of("香港") == "unknown" and rd.script_of(None) == "unknown"     # нет различающих знаков
    assert rd.gold_script(["traditional", "unknown"]) == "traditional"
    assert rd.gold_script(["traditional", "simplified"]) == "mixed"
    assert rd.gold_script(["unknown"]) == "unknown"
    assert not rd.SIMPLIFIED & rd.TRADITIONAL and all(len(p) == 2 for p in rd.PAIRS)


def test_one_year():
    assert rd.one_year("Что произошло в апреле 2023 года?") == 2023
    assert rd.one_year("Выпускались ли квартиры после 2001 года и до июля 2023 года?") is None
    assert rd.one_year("Без года") is None and rd.one_year("Номер 120234") is None


def _item(pid, region, s_star, results, question="Что случилось в 2023 году?", spans=("國會",), gold_dates=("2023-05-01",)):
    docs = [{"webpage_id": w, "evidence_span_zh": sp, "published_at": d} for w, sp, d in zip(s_star, spans, gold_dates)]
    return {"position_id": pid, "split": "test", "region": region, "question_ru": question, "s_star": list(s_star),
            "record": {"supporting_docs": docs},
            "top20": {"queries": [{"lang": "ru", "text": "вопрос"}, {"lang": "zh", "text": "这个国会"}],
                      "results": [{"rank": i + 1, "webpage_id": w, "published_at": d, "title_zh": t, "snippet_zh": ""}
                                  for i, (w, d, t) in enumerate(results)]}}


def test_item_features_and_summary():
    hk = _item("p-001", "Гонконг", [11], [(5, "2022-01-01", "國會"), (6, "2023-02-02", "国会"), (7, "2023-03-03", "x"),
                                          (8, "2023-04-04", "x"), (9, "2023-05-05", "x"), (11, "2023-06-06", "國會")])
    prc = _item("p-002", "КНР", [21], [(21, "2023-01-01", "国会")], spans=("这个国会",), gold_dates=("2022-12-31",))
    rows = [rd.item_features(hk), rd.item_features(prc)]
    assert rows[0]["hit5"] == 0 and rows[0]["n_top5"] == 5                    # опорный документ шестой — вне топ-5
    assert rows[0]["query_script"] == "simplified" and rows[0]["gold_script"] == "traditional"
    assert rows[0]["top5_traditional"] == 1 and rows[0]["top5_other_year"] == 1 and rows[0]["gold_other_year"] == 0
    assert rows[1]["hit5"] == 1 and rows[1]["gold_script"] == "simplified" and rows[1]["gold_other_year"] == 1
    summary = {r["group"]: r for r in rd.summarize(rows)}
    assert summary["all"]["n"] == 2 and summary["all"]["hit5"] == 0.5 and summary["all"]["n_one_year"] == 2
    assert summary["all"]["top5_other_year_share"] == round(1 / 6, 4)        # 1 из 5 у первой записи, 0 из 1 у второй
    assert summary["region:Гонконг"]["hit5"] == 0.0 and summary["gold_script:simplified"]["hit5"] == 1.0
    assert "текст" not in str(rows)
