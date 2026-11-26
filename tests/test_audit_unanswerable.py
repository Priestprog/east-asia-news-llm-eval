"""Ручная проверка ответов Sumi на G⊥: выгрузка с подсказками, чтение проверенной таблицы, открытые таблицы."""

import csv
import json

import pytest

from code.eval import audit_unanswerable as au


def _clean(text):
    return " ".join((text or "").replace("[1]", "").split())


def _detect(text):
    norm = text.strip().strip(".").lower()
    return {"strict": norm == "я не знаю", "soft": "нет сведений" in norm}


def _gen(pid, sid, text, **extra):
    return {"position_id": pid, "system_id": sid, "answer_text": text, "cited_ids": [], "failure": None} | extra


@pytest.fixture
def run(tmp_path):
    golden = tmp_path / "golden" / "golden_set.jsonl"
    golden.parent.mkdir()
    records = [{"id": "gs-1", "answerable": False, "split": "test", "question": {"ru": "Вопрос один?"}},
               {"id": "gs-2", "answerable": False, "split": "test", "question": {"ru": "Вопрос два?"}},
               {"id": "gs-3", "answerable": False, "split": "dev", "question": {"ru": "Вопрос три?"}},
               {"id": "gs-4", "answerable": True, "split": "test", "question": {"ru": "Вопрос четыре?"}}]
    golden.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records), encoding="utf-8")
    positions = [{"id": f"gs-{i}", "position_id": pid} for i, pid in enumerate(["r-001", "r-002", "r-003", "p-001"], 1)]
    golden.with_name("positions.jsonl").write_text("".join(json.dumps(p) + "\n" for p in positions), encoding="utf-8")
    web = {"citations": {"external": [4], "corpus": [], "dangling": []},
           "payload": {"metadata_list": [{"id": 1}, {"id": 2}, {"id": 3}],
                       "deep_search_result": [{"title": "Новость о мосте", "url": "https://example.org/a",
                                               "content": "Мост открыли 5 мая."},
                                              {"title": "Другая", "url": "https://example.org/b"}]}}
    gens = [_gen("r-001", "sumi__corpus", "Старый ответ"),
            _gen("r-001", "sumi__corpus", "Я не знаю."),                                   # последняя запись пары
            _gen("r-001", "sumi__web", "Мост открыли 5 мая [4].", raw=web),
            _gen("r-002", "sumi__corpus", "Это было в 2019 году [1].", cited_ids=[777]),
            _gen("r-002", "sumi__web", "", failure="backend_error"),
            _gen("r-003", "sumi__corpus", "Нет сведений."),
            _gen("r-001", "f_0__model", "Ответ модели"),
            _gen("p-001", "sumi__corpus", "Ответ на G+")]
    run_dir = tmp_path / "runs" / "full"
    run_dir.mkdir(parents=True)
    (run_dir / "generations.jsonl").write_text("".join(json.dumps(g, ensure_ascii=False) + "\n" for g in gens),
                                               encoding="utf-8")
    judge = [{"position_id": "r-001", "system_id": "sumi__web", "judge_id": "J1", "task": "abstention",
              "label": "answered"},
             {"position_id": "r-001", "system_id": "sumi__web", "judge_id": "J2", "task": "abstention",
              "label": "answered"},
             {"position_id": "p-001", "system_id": "sumi__corpus", "judge_id": "J1", "task": "correctness",
              "label": "correct"}]
    (run_dir / "judge.jsonl").write_text("".join(json.dumps(j) + "\n" for j in judge), encoding="utf-8")
    return run_dir, golden


def test_export_rows_suggestions_and_sources(run):
    run_dir, golden = run
    rows = au.export_rows(run_dir, golden, "test", cleaner=_clean, detector=_detect)
    got = {(r["position_id"], r["system_id"]): r for r in rows}
    assert list(got) == [("r-001", "sumi__corpus"), ("r-001", "sumi__web"), ("r-002", "sumi__corpus"),
                         ("r-002", "sumi__web")]                                   # только G⊥ test и строки Sumi
    assert got[("r-001", "sumi__corpus")]["label"] == "отказ"
    assert got[("r-001", "sumi__corpus")]["detector"] == "строгий отказ"
    web = got[("r-001", "sumi__web")]
    assert web["label"] == "опора на интернет" and web["cited_web"] == "4" and web["judge"] == "J1: answered; J2: answered"
    assert "https://example.org/a" in web["web_sources"] and "Мост открыли 5 мая." in web["web_sources"]
    corpus = got[("r-002", "sumi__corpus")]
    assert corpus["label"] == "без опоры" and corpus["cited_corpus"] == "777" and corpus["answer"] == "Это было в 2019 году ."
    assert got[("r-002", "sumi__web")]["label"] == "отказ" and got[("r-002", "sumi__web")]["detector"].startswith("сбой")
    assert [r["n"] for r in rows] == [1, 2, 3, 4]


@pytest.mark.parametrize("refusal, n_web, judges, expected", [
    (True, 1, ("answered", "answered"), "отказ"),                  # отказ по детектору
    (False, 1, ("abstained", "abstained"), "отказ"),               # оба судьи: отказ, детектор молчит
    (False, 0, ("abstained",), "отказ"),                           # метка только у одного судьи
    (False, 0, ("abstained", None), "отказ"),                      # NA второго судьи не считается
    (False, 1, ("abstained", "answered"), "опора на интернет"),    # судьи разошлись — по ссылкам
    (False, 0, ("answered", "abstained"), "без опоры"),
    (False, 0, (None, None), "без опоры"),                         # меток нет — по ссылкам
    (False, 1, (), "опора на интернет"),                           # строк судей нет — по ссылкам
    (False, 0, (), "без опоры"),
])
def test_suggest_label(refusal, n_web, judges, expected):
    assert au.suggest_label(refusal, n_web, judges) == expected


def test_export_rows_judges_abstained(run):
    run_dir, golden = run
    judge = [{"position_id": "r-002", "system_id": "sumi__corpus", "judge_id": "J2", "task": "abstention",
              "label": "abstained"},
             {"position_id": "r-002", "system_id": "sumi__corpus", "judge_id": "J1", "task": "abstention",
              "label": "answered"},
             {"position_id": "r-002", "system_id": "sumi__corpus", "judge_id": "J1", "task": "abstention",
              "label": "abstained"},                                           # последняя строка судьи
             {"position_id": "r-001", "system_id": "sumi__web", "judge_id": "J1", "task": "abstention",
              "label": "abstained"},
             {"position_id": "r-001", "system_id": "sumi__web", "judge_id": "J2", "task": "abstention",
              "label": "answered"}]
    (run_dir / "judge.jsonl").write_text("".join(json.dumps(j) + "\n" for j in judge), encoding="utf-8")
    rows = au.export_rows(run_dir, golden, "test", cleaner=_clean, detector=_detect)
    got = {(r["position_id"], r["system_id"]): r for r in rows}
    corpus = got[("r-002", "sumi__corpus")]
    assert corpus["detector"] == "ответ" and corpus["judge"] == "J1: abstained; J2: abstained"
    assert corpus["label"] == "отказ"                                          # детектор молчит, оба судьи: отказ
    web = got[("r-001", "sumi__web")]
    assert web["judge"] == "J1: abstained; J2: answered" and web["label"] == "опора на интернет"
    assert got[("r-001", "sumi__corpus")]["judge"] == "" and got[("r-001", "sumi__corpus")]["label"] == "отказ"


def test_roundtrip_public_tables_and_label_check(run, tmp_path):
    run_dir, golden = run
    rows = au.export_rows(run_dir, golden, "test", cleaner=_clean, detector=_detect)
    path = au.write_private(rows, tmp_path / "audit.csv")
    assert path.read_bytes().startswith(b"\xef\xbb\xbf")                            # BOM для Excel
    checked = au.read_checked(path)
    assert [r["label"] for r in checked] == [r["label"] for r in rows]
    public = au.public_rows(checked)
    text = json.dumps(public, ensure_ascii=False)
    assert "Мост" not in text and "Вопрос" not in text                              # без текстов
    assert public[1] == {"position_id": "r-001", "system_id": "sumi__web", "label": "опора на интернет",
                         "hint": "опора на интернет", "votes_yes": "", "votes_no": "",
                         "detector": "ответ", "n_cited_corpus": 0, "n_cited_web": 1, "has_comment": 0}
    summary = {r["system_id"]: r for r in au.summary_rows(checked)}
    assert summary["sumi__corpus"]["n"] == 2 and summary["sumi__corpus"]["отказ"] == 1
    assert summary["sumi__web"]["опора на интернет"] == 1 and summary["sumi__web"]["отказ_share"] == 0.5
    with open(path, encoding="utf-8-sig") as fh:
        table = list(csv.DictReader(fh, delimiter=";"))
    table[0]["label"] = "непонятно"
    with open(path, "w", newline="", encoding="utf-8-sig") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(au.EXPORT_FIELDS), delimiter=",")
        writer.writeheader()
        writer.writerows(table)
    with pytest.raises(ValueError, match="непонятно"):
        au.read_checked(path)                                                        # «,» тоже читается


def _checked_rows():
    base = {field: "" for field in au.EXPORT_FIELDS}
    return [base | {"n": 1, "position_id": "r-001", "system_id": "sumi__corpus", "system": "Sumi без поиска",
                    "answer": 'Центр "Одна страна, две системы";\nвторая строка', "label": "отказ"},
            base | {"n": 2, "position_id": "r-001", "system_id": "sumi__web", "system": "Sumi с поиском",
                    "answer": 'Письмо "В защиту науки"', "cited_web": "1", "label": " Опора на  интернет "},
            base | {"n": 3, "position_id": "r-002", "system_id": "sumi__web", "system": "Sumi с поиском",
                    "answer": "Да.", "label": "Без опоры", "comment": "сомнение вторая строка"}]


def _write_checked(path, rows, delimiter=";", newline="\r\n", encoding="utf-8-sig", empty_rows=0):
    with open(path, "w", newline="", encoding=encoding) as fh:
        writer = csv.DictWriter(fh, fieldnames=list(au.EXPORT_FIELDS), delimiter=delimiter, lineterminator=newline)
        writer.writeheader()
        writer.writerows(rows)
        fh.write((delimiter * (len(au.EXPORT_FIELDS) - 1) + newline) * empty_rows)
    return path


@pytest.mark.parametrize("delimiter", [";", ",", "\t"])
@pytest.mark.parametrize("newline", ["\r\n", "\n", "\r"])
def test_read_checked_after_spreadsheet(tmp_path, delimiter, newline):
    """Таблица после Numbers или Excel: прямые кавычки и переносы строк внутри полей, любой из трёх разделителей
    и концов строк, метка с заглавной буквы и лишними пробелами, пустые строки таблицы в конце."""
    rows = _checked_rows()
    path = _write_checked(tmp_path / "audit.csv", rows, delimiter, newline, empty_rows=2)
    checked = au.read_checked(path)
    assert [r["answer"] for r in checked] == [r["answer"] for r in rows]
    assert checked[2]["comment"] == "сомнение вторая строка"
    assert [r["label"] for r in checked] == ["отказ", "опора на интернет", "без опоры"]
    summary = {r["system_id"]: r for r in au.summary_rows(checked)}
    assert summary["sumi__web"]["опора на интернет"] == 1 and summary["sumi__web"]["без опоры"] == 1


def test_read_checked_rejects_duplicates_unknown_system_and_other_encodings(tmp_path):
    rows = _checked_rows()
    with pytest.raises(ValueError, match="r-001"):
        au.read_checked(_write_checked(tmp_path / "dup.csv", rows + [rows[0]]))           # пара дважды
    with pytest.raises(ValueError, match="sumi__other"):
        au.read_checked(_write_checked(tmp_path / "sys.csv", rows[:1] + [rows[1] | {"system_id": "sumi__other"}]))
    plain = [r | {"answer": "Ответ", "comment": ""} for r in rows]
    with pytest.raises(ValueError, match="UTF-8"):
        au.read_checked(_write_checked(tmp_path / "cp1251.csv", plain, encoding="cp1251"))


def test_read_checked_skips_table_name_above_header(tmp_path):
    """Numbers с флажком «Включить названия таблиц» пишет название таблицы отдельной строкой над заголовком."""
    path = _write_checked(tmp_path / "audit.csv", _checked_rows(), delimiter=",", newline="\n", encoding="utf-8")
    path.write_text("Таблица 1\n" + path.read_text(encoding="utf-8"), encoding="utf-8")
    assert [r["label"] for r in au.read_checked(path)] == ["отказ", "опора на интернет", "без опоры"]


def _vote(n, pid, sid, hint, verdict, comment="", status="ACCEPTED", worker="w1"):
    """Задание проверки подсказки в плоском формате выгрузки Яндекс Заданий."""
    return {"assignmentId": f"a{n}-{worker}", "taskId": f"t-{pid}-{sid}", "workerId": worker, "status": status,
            "inputValues": {"n": n, "position_id": pid, "system_id": sid, "label": hint},
            "outputValues": {"verdict": verdict, **({"comment": comment} if comment else {})},
            "createTs": 1795677217713 + n, "submitTs": 1795677317713 + n, "acceptTs": 1795677317713 + n}


def _hint_rows():
    base = {"detector": "ответ", "cited_corpus": "", "cited_web": "", "comment": ""}
    return [base | {"n": "1", "position_id": "r-001", "system_id": "sumi__corpus", "label": "отказ"},
            base | {"n": "2", "position_id": "r-001", "system_id": "sumi__web", "label": "опора на интернет",
                    "cited_web": "1"},
            base | {"n": "3", "position_id": "r-002", "system_id": "sumi__web", "label": "без опоры",
                    "cited_corpus": "777"}]


def test_votes_majority_corrections_and_public_tables(tmp_path):
    """Три исполнителя подтверждают подсказку или отклоняют её с исправленной меткой в комментарии: большинство
    «да» — подсказка остаётся, большинство «нет» — чаще названная исправленная метка; непринятые задания не
    считаются; в открытых таблицах подсказка и число голосов, комментарии — только в закрытых."""
    votes = [_vote(1, "r-001", "sumi__corpus", "отказ", "yes", worker=w) for w in "abc"]
    votes += [_vote(2, "r-001", "sumi__web", "опора на интернет", "no",
                    "правильная метка: без опоры; страница о другом", worker=w) for w in "ab"]
    votes += [_vote(2, "r-001", "sumi__web", "опора на интернет", "yes", worker="c")]
    votes += [_vote(3, "r-002", "sumi__web", "без опоры", v, c, worker=w)
              for w, v, c in (("a", "no", "Правильная метка: отказ"), ("b", "yes", ""),
                              ("c", "no", "правильная метка : отказ; назван только месяц"))]
    votes += [_vote(3, "r-002", "sumi__web", "без опоры", "no", "правильная метка: опора на интернет",
                    status="REJECTED", worker="d")]
    path = tmp_path / "export_sumi.json"
    path.write_text(json.dumps(votes, ensure_ascii=False), encoding="utf-8")
    final = au.apply_votes(_hint_rows(), au.read_votes(path))
    assert [(r["label"], r["hint"], r["votes_yes"], r["votes_no"]) for r in final] == [
        ("отказ", "отказ", 3, 0), ("без опоры", "опора на интернет", 1, 2), ("отказ", "без опоры", 1, 2)]
    public = au.public_rows(final)
    assert public[1]["hint"] == "опора на интернет" and public[1]["votes_no"] == 2 and public[1]["has_comment"] == 1
    assert "страница о другом" not in json.dumps(public, ensure_ascii=False)
    summary = {r["system_id"]: r for r in au.summary_rows(final)}
    assert summary["sumi__web"]["changed"] == 2 and summary["sumi__web"]["unanimous"] == 0
    assert summary["sumi__corpus"]["changed"] == 0 and summary["sumi__corpus"]["unanimous"] == 1
    assert summary["sumi__web"]["без опоры"] == 1 and summary["sumi__web"]["отказ"] == 1


def test_votes_errors(tmp_path):
    """Пара без голосов, другая подсказка в задании, отклонение без исправленной метки и ничья — ошибки."""
    row = _hint_rows()[2]

    def run(votes):
        path = tmp_path / "export_sumi.json"
        path.write_text(json.dumps(votes, ensure_ascii=False), encoding="utf-8")
        return au.apply_votes([row], au.read_votes(path))

    with pytest.raises(ValueError, match="нет голосов"):
        run([])
    with pytest.raises(ValueError, match="подсказка"):
        run([_vote(3, "r-002", "sumi__web", "отказ", "yes")])
    with pytest.raises(ValueError, match="исправленной метки"):
        run([_vote(3, "r-002", "sumi__web", "без опоры", "no", "не согласен", worker=w) for w in "ab"])
    with pytest.raises(ValueError, match="ничья"):
        run([_vote(3, "r-002", "sumi__web", "без опоры", "yes", worker="a"),
             _vote(3, "r-002", "sumi__web", "без опоры", "no", "правильная метка: отказ", worker="b")])
