"""Страницы заданий Яндекс Заданий, ослепление, контрольные страницы и импорт оценок на синтетических данных."""

import csv
import json
import re

import pytest
import yaml

from code.eval import human_validation as hv

SYSTEMS = ["sumi__corpus", "f_rho__m", "f_0__m", "f_0__g"]


def record(n, *, split="test", answerable=True, qtype="where", atype="location", canonical="Пекин",
           aliases=("Beijing", "北京"), span="Фрагмент новости."):
    return {"id": f"gs-{n:04d}", "split": split, "question": {"ru": f"Вопрос {n}?"}, "question_type": qtype,
            "answerable": answerable,
            "answer": {"canonical": canonical, "aliases": list(aliases), "type": atype} if answerable else None,
            "supporting_docs": [{"webpage_id": 100 + n, "evidence_span_ru": span}, {"webpage_id": 200 + n,
                                                                                   "evidence_span_ru": None}]}


GOLDEN = [
    record(1, canonical="Си Цзиньпин", aliases=("Xi Jinping", "习近平", "Си Цзиньпина"), atype="person"),
    record(2, canonical="7 июня 2022 года", aliases=("2022-06-07", "7 июня", "6月7日"), atype="date", qtype="when"),
    record(3, canonical="16 человек", aliases=("16", "шестнадцать"), atype="number", qtype="how_many"),
    record(4, canonical="Гаосюн", aliases=("高雄", "Kaohsiung", "город Гаосюн"), atype="location"),
    record(5, canonical="Тбилиси", aliases=("в Тбилиси", "Tbilisi"), atype="location"),
    record(6, canonical="Да", aliases=("да", "yes", "是"), atype="boolean", qtype="yes_no"),
    # пул контрольных вопросов (test, G+, вне G_h)
    record(7, canonical="«Мусудан»", aliases=("舞水端", "Мусудан", "Musudan"), atype="entity", qtype="which"),
    record(8, canonical="Сывэй (Шанхай)", aliases=("斯微", "Сивэй", "Siwei"), atype="organization", qtype="who"),
    record(9, canonical="Нет", aliases=("нет", "no", "否"), atype="boolean", qtype="yes_no"),
    record(10, canonical="25 мая 2023 года", aliases=("2023-05-25", "25 мая", "25.05.2023"), atype="date",
           qtype="when"),
    record(11, canonical="Индонезия; Малайзия; Сингапур", aliases=("Индонезия, Малайзия, Сингапур",),
           atype="list", qtype="list"),
    record(12, canonical="78,3 %", aliases=("78.3%", "78,3 процента"), atype="percentage", qtype="how_many"),
    record(13, canonical="Да", aliases=("да", "yes"), atype="boolean", qtype="yes_no"),
    record(14, canonical="Сингапур", aliases=("Singapore", "新加坡", "Чанги"), atype="location"),
    record(15, split="dev", canonical="Токио", aliases=("Tokyo",)),
    record(16, answerable=False),
]
GH = [{"position_id": f"p-{n:03d}", "id": f"gs-{n:04d}", "question_type": GOLDEN[n - 1]["question_type"],
       "region": "Гонконг", "gh_wave": 1 if n <= 4 else 2} for n in range(1, 7)]


def gen(pid, system, text, failure=None):
    return {"question_id": pid, "position_id": pid, "system_id": system, "answer_text": text, "failure": failure}


GENERATIONS = (
    [gen("p-001", s, t) for s, t in zip(SYSTEMS, ["Си Цзиньпин (习近平) [1].", "Xi Jinping", "Ли Цян", "Си"])]
    + [gen("p-002", SYSTEMS[0], "Я не знаю."), gen("p-002", SYSTEMS[1], "7 июня."),
       gen("p-002", SYSTEMS[2], "В источниках нет данных."), gen("p-002", SYSTEMS[3], "8 июня 2022 года")]
    + [gen("p-003", s, "16 человек") for s in SYSTEMS[:3]] + [gen("p-003", SYSTEMS[3], None, "length_no_answer")]
    + [gen("p-004", s, "В Гаосюне") for s in (SYSTEMS[0], SYSTEMS[2], SYSTEMS[3])]
    + [gen("p-005", s, f"Тбилиси, ответ {k}") for k, s in enumerate(SYSTEMS)]
    + [gen("p-006", s, "я не знаю") for s in SYSTEMS]
    + [gen("p-009", SYSTEMS[0], "не из G_h"), gen("p-001", "f_0__other", "чужая система")]
)


def fake_clean(text):
    text = re.sub(r"\s*\[\d+(?:,\s*\d+)*\]", "", text or "")
    return re.sub(r"\s*\([㐀-鿿]+\)", "", text).strip()


def fake_refusal(text):
    norm = re.sub(r"[^\w\s]", "", (text or "").lower()).strip()
    return {"strict": norm == "я не знаю", "soft": "нет данных" in norm}


def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


@pytest.fixture()
def workspace(tmp_path):
    write_jsonl(tmp_path / "gs" / "golden_set.jsonl", GOLDEN)
    write_jsonl(tmp_path / "gs" / "positions.jsonl",
                [{"id": r["id"], "position_id": f"p-{k:03d}"} for k, r in enumerate(GOLDEN, start=1)])
    write_jsonl(tmp_path / "subsets" / "gh-v1.jsonl", GH)
    write_jsonl(tmp_path / "runs" / "run-a" / "generations.jsonl", GENERATIONS)
    cfg = {
        "seed": 20260917,
        "paths": {"golden_set": "gs/golden_set.jsonl", "positions": "gs/positions.jsonl",
                  "gh": "subsets/gh-v1.jsonl", "runs_dir": "runs", "public_dir": "public",
                  "private_dir": "private"},
        "systems": SYSTEMS,
        "fallback_systems": {},
        "auto_labels": {"strict_refusal": "отказ", "failure": "неверно"},
        "controls": {"share": 0.10, "min_per_wave": 1, "refusal_text": "Я не знаю."},
        "pages": {"evidence_max_spans": 2},
    }
    return tmp_path, cfg


def run_export(workspace, **overrides):
    root, cfg = workspace
    cfg = {**cfg, **overrides}
    return hv.export(cfg, ["run-a"], cleaner=fake_clean, detector=fake_refusal, root=root)


def pages_by_position(result):
    return {p["position_id"]: p for pages in result["waves"].values() for p in pages if p["kind"] == "main"}


def test_main_pages_auto_labels_and_missing(workspace):
    res = run_export(workspace)
    main = pages_by_position(res)
    assert set(main) == {"p-001", "p-002", "p-003", "p-004", "p-005"}      # p-006: все ответы — строгие отказы
    assert {p["wave"] for pid, p in main.items() if pid != "p-005"} == {1} and main["p-005"]["wave"] == 2

    p1 = main["p-001"]
    assert [a["slot"] for a in p1["answers"]] == ["A", "B", "C", "D"]
    assert sorted(a["system_id"] for a in p1["answers"]) == sorted(SYSTEMS)
    texts = {a["system_id"]: a["text"] for a in p1["answers"]}
    assert texts["sumi__corpus"] == "Си Цзиньпин."                       # ссылки и скобки с иероглифами сняты
    assert p1["view"]["reference"] == "Си Цзиньпин"
    assert p1["view"]["reference_variants"] == "Xi Jinping | 习近平 | Си Цзиньпина"
    assert p1["view"]["answer_type"] == "человек" and p1["view"]["evidence"] == "Фрагмент новости."

    p2 = {a["system_id"]: a["text"] for a in main["p-002"]["answers"]}
    assert "sumi__corpus" not in p2                                       # строгий отказ не показывается
    assert p2["f_0__m"] == "В источниках нет данных."                     # мягкий отказ показывается
    assert len(main["p-003"]["answers"]) == 3 and len(main["p-004"]["answers"]) == 3

    auto = {(r["position_id"], r["system_id"]): (r["label"], r["rule"], r["score"]) for r in res["auto"]}
    assert auto[("p-002", "sumi__corpus")] == ("отказ", "strict_refusal", "0")
    assert auto[("p-003", "f_0__g")] == ("неверно", "failure:length_no_answer", "0")
    assert all(auto[("p-006", s)][1] == "strict_refusal" for s in SYSTEMS)
    assert res["missing"] == [("p-004", "f_rho__m")]

    public = {r["position_id"]: r for r in res["public"]}
    assert len(public) == 6 and public["p-006"]["n_shown"] == 0
    status = {e["system_id"]: e["status"] for e in public["p-004"]["systems"]}
    assert status == {"sumi__corpus": "shown", "f_rho__m": "missing", "f_0__m": "shown", "f_0__g": "shown"}
    dumped = json.dumps(res["public"], ensure_ascii=False)
    for pages in res["waves"].values():
        for page in pages:
            for a in page["answers"]:
                assert a["text"] not in dumped                            # в открытом файле нет текстов ответов
    assert "slot" not in dumped


def test_controls_known_answers_and_mixed_order(workspace):
    res = run_export(workspace)
    controls = [p for pages in res["waves"].values() for p in pages if p["kind"] == "control"]
    assert sorted(p["wave"] for p in controls) == [1, 2]                  # не меньше одной на волну
    gh_ids = {r["position_id"] for r in GH}
    golden = {f"p-{k:03d}": r for k, r in enumerate(GOLDEN, start=1)}
    for page in controls:
        pid = page["position_id"]
        assert pid not in gh_ids and golden[pid]["split"] == "test" and golden[pid]["answerable"]
        kinds = {a["system_id"]: (a["text"], a["expected"]) for a in page["answers"]}
        assert kinds["control:reference"] == (golden[pid]["answer"]["canonical"], "верно")
        assert kinds["control:refusal"] == ("Я не знаю.", "отказ")
        assert kinds["control:alias"][1] == "верно" and kinds["control:alias"][0] in golden[pid]["answer"]["aliases"]
        other, expected = kinds["control:other"]
        assert expected == "неверно" and not hv.is_equivalent(other, {**golden[pid], "position_id": pid})
    ids = [p["page_id"] for pages in res["waves"].values() for p in pages]
    assert len(ids) == len(set(ids)) and all(re.fullmatch(r"w[12]-\d{3}", i) for i in ids)
    assert res["manifest"]["pages"]["1"] == {"main": 4, "control": 1, "answers_shown": 13}


def test_export_is_deterministic_and_seeded(workspace):
    first, second = run_export(workspace), run_export(workspace)
    assert hv.blinding_rows([p for ps in first["waves"].values() for p in ps]) == \
        hv.blinding_rows([p for ps in second["waves"].values() for p in ps])
    orders = set()
    for seed in range(1, 9):
        page = pages_by_position(run_export(workspace, seed=seed))["p-001"]
        orders.add(tuple(a["system_id"] for a in page["answers"]))
    assert len(orders) > 1                                                # порядок зависит от зерна


def test_wave1_pages_stable_when_wave2_answers_arrive_later(workspace):
    root, cfg = workspace
    early = [g for g in GENERATIONS if g["position_id"] not in ("p-005", "p-006")]
    write_jsonl(root / "runs" / "early" / "generations.jsonl", early)
    first = hv.export(cfg, ["early"], cleaner=fake_clean, detector=fake_refusal, root=root)
    full = run_export(workspace)
    assert 2 not in first["waves"] and 2 in full["waves"]
    assert hv.blinding_rows(first["waves"][1]) == hv.blinding_rows(full["waves"][1])
    assert [hv.input_values(p) for p in first["waves"][1]] == [hv.input_values(p) for p in full["waves"][1]]


def test_fallback_system_when_primary_absent(workspace):
    root, cfg = workspace
    extra = [gen(r["position_id"], "f_0__q", "Пекин") for r in GH]
    write_jsonl(root / "runs" / "run-b" / "generations.jsonl", extra)
    cfg = {**cfg, "systems": SYSTEMS[:3] + ["f_0__absent"], "fallback_systems": {"f_0__absent": "f_0__q"}}
    res = hv.export(cfg, ["run-a", "run-b"], cleaner=fake_clean, detector=fake_refusal, root=root)
    assert res["systems"][-1] == "f_0__q" and res["fallback"] == {"f_0__absent": "f_0__q"}


def test_written_files(workspace):
    root, _ = workspace
    res = run_export(workspace)
    hv.write_export(res, root / "public", root / "private")
    tsv = (root / "private" / "tasks_wave1.tsv").read_text(encoding="utf-8").splitlines()
    header = tsv[0].split("\t")
    assert header[0] == "INPUT:page_id" and all(h.startswith("INPUT:") for h in header)
    assert header[-4:] == ["INPUT:answer_A", "INPUT:answer_B", "INPUT:answer_C", "INPUT:answer_D"]
    assert len(tsv) == 1 + 5 and all(len(line.split("\t")) == len(header) for line in tsv)
    tasks = json.loads((root / "private" / "tasks_wave2.json").read_text(encoding="utf-8"))
    assert all(set(t) == {"input_values"} and t["input_values"]["page_id"].startswith("w2-") for t in tasks)
    with open(root / "private" / "blinding.csv", encoding="utf-8") as fh:
        blinding = list(csv.DictReader(fh))
    assert len(blinding) == sum(len(p["answers"]) for ps in res["waves"].values() for p in ps)
    public = (root / "public" / "items_public.jsonl").read_text(encoding="utf-8")
    assert "Си Цзиньпин." not in public and "Тбилиси, ответ" not in public
    with open(root / "public" / "auto_labels.csv", encoding="utf-8") as fh:
        assert len(list(csv.DictReader(fh))) == len(res["auto"]) == 6
    spec = json.loads((root / "private" / "project_spec.json").read_text(encoding="utf-8"))
    assert spec["output_spec"]["label_A"]["allowed_values"] == ["верно", "частично", "неверно", "отказ"]


def test_alias_variant_and_other_answer():
    rec = {"position_id": "p-1", "answer": {"canonical": "Сывэй (Шанхай)", "aliases": ["斯微", "Siwei", "Сивэй"],
                                            "type": "organization"}}
    assert hv.alias_variant(rec) == "Сивэй"                               # кириллица — другая транслитерация
    nested = {"answer": {"canonical": "Гаосюн", "aliases": ["город Гаосюн", "Kaohsiung"]}}
    assert hv.alias_variant(nested) == "город Гаосюн"                     # кириллица с вхождением — после чистой
    assert hv.alias_variant({"answer": {"canonical": "Да", "aliases": ["да"]}}) is None
    assert hv.is_equivalent("В Сингапур", {"answer": {"canonical": "Сингапур", "aliases": []}})
    assert not hv.is_equivalent("Индонезия", {"answer": {"canonical": "Сингапур", "aliases": []}})
    yes = {"position_id": "p-1", "answer": {"canonical": "Да", "aliases": ["да", "yes"], "type": "boolean"}}
    donors = [{"position_id": "p-2", "answer": {"canonical": "Да", "type": "boolean"}},
              {"position_id": "p-3", "answer": {"canonical": "Нет", "type": "boolean"}},
              {"position_id": "p-4", "answer": {"canonical": "Пекин", "type": "location"}}]
    assert hv.other_answer(yes, donors, hv._rng(1, "x")) == "Нет"          # тот же тип, не совпадает с эталоном
    assert hv.control_counts([{"wave": 1}] * 60 + [{"wave": 2}] * 40, 0.10) == {1: 6, 2: 4}
    assert hv.control_counts([{"wave": 1}] * 4, 0.10) == {1: 1}


# --- импорт ---------------------------------------------------------------------------------------

def blinding_from(res):
    return {p["page_id"]: {"wave": p["wave"], "kind": p["kind"], "position_id": p["position_id"],
                           "slots": {a["slot"]: {"system_id": a["system_id"], "expected": a["expected"] or None}
                                     for a in p["answers"]}}
            for ps in res["waves"].values() for p in ps}


def assignment(n, user, page_id, labels, *, created, comment="", status="ACCEPTED"):
    output = {f"label_{slot}": value for slot, value in labels.items()}
    output["comment"] = comment
    return {"id": f"as-{n}", "user_id": user, "status": status, "created": created,
            "submitted": created[:-2] + "30",          # 30 секунд на страницу
            "tasks": [{"input_values": {"page_id": page_id}}], "solutions": [{"output_values": output}]}


def truth(page):
    """Метки «добросовестного» исполнителя: на контрольных — ожидаемые, на основных — «верно»."""
    return {a["slot"]: (a["expected"] or "верно") for a in page["answers"]}


def synthetic_export(res, *, bad_user="u-bad"):
    """Четыре исполнителя размечают все страницы; ``bad_user`` ставит «верно» на всё; u-beta оставляет
    комментарий на первой основной странице."""
    pages = [p for ps in res["waves"].values() for p in ps]
    first_main = next(p["page_id"] for p in pages if p["kind"] == "main")
    out, n = [], 0
    for k, user in enumerate(["u-alpha", bad_user, "u-beta", "u-gamma"]):
        for j, page in enumerate(pages):
            n += 1
            labels = truth(page)
            if user == bad_user:
                labels = {slot: "верно" for slot in labels}               # «верно» на всё — проваливает контроль
            created = f"2026-11-23T1{k}:{j:02d}:00"
            comment = "эталон спорный" if (user == "u-beta" and page["page_id"] == first_main) else ""
            out.append(assignment(n, user, page["page_id"], labels, created=created, comment=comment))
    return out


def test_import_pseudonyms_filter_and_scores(workspace):
    res = run_export(workspace)
    blinding = blinding_from(res)
    assignments = synthetic_export(res)
    assignments.append({**assignments[0], "id": "as-rejected", "status": "REJECTED"})
    out = hv.import_ratings(assignments, blinding, {"min_control_accuracy": 0.75, "min_control_labels": 4})
    raters = {r["rater"]: r for r in out["raters"]}
    assert list(raters) == ["H1", "H2", "H3", "H4"]                       # порядок первого взятого задания
    assert raters["H2"]["status"] == "excluded" and raters["H2"]["control_accuracy"] == 0.5
    assert raters["H1"]["status"] == "kept" and raters["H1"]["control_accuracy"] == 1.0
    assert {r["rater"] for r in out["ratings"]} == {"H1", "H3", "H4"}
    assert {r["rater"] for r in out["excluded"]} == {"H2"}
    n_main = sum(len(p["answers"]) for ps in res["waves"].values() for p in ps if p["kind"] == "main")
    assert len(out["ratings"]) == 3 * n_main
    assert {(r["label"], r["score"]) for r in out["ratings"]} == {("верно", "1")}
    first_main = next(p for ps in res["waves"].values() for p in ps if p["kind"] == "main")
    assert sum(r["comment_present"] for r in out["ratings"]) == len(first_main["answers"])
    assert len(out["comments"]) == 1 and out["comments"][0]["rater"] == "H3"
    assert out["report"]["accepted"] == len(assignments) - 1 and out["report"]["raters_excluded"] == 1
    assert out["report"]["pairs_below_overlap"] == 0 and out["report"]["labels_per_pair"] == {"3": n_main}
    dumped = json.dumps(out["ratings"] + out["raters"] + [out["report"]], ensure_ascii=False)
    assert "u-alpha" not in dumped and "u-bad" not in dumped                # идентификаторы платформы не попадают


def test_import_label_mapping_duplicates_and_unchecked(workspace):
    res = run_export(workspace)
    blinding = blinding_from(res)
    page = next(p for p in res["waves"][1] if p["kind"] == "main")
    slots = [a["slot"] for a in page["answers"]]
    values = {slots[0]: "Partial", slots[1]: "incorrect", slots[2]: "ОТКАЗ"}
    rows = [assignment(1, "u1", page["page_id"], values, created="2026-11-23T10:00:00"),
            assignment(2, "u1", page["page_id"], {s: "верно" for s in slots}, created="2026-11-23T11:00:00"),
            assignment(3, "u2", page["page_id"], {slots[0]: "непонятно", "D": "верно"}, created="2026-11-23T12:00:00")]
    out = hv.import_ratings(rows, blinding, {"min_control_labels": 4, "unchecked": "keep"})
    got = {(r["rater"], r["system_id"]): (r["label"], r["score"]) for r in out["ratings"]}
    sys_of = {a["slot"]: a["system_id"] for a in page["answers"]}
    assert got[("H1", sys_of[slots[0]])] == ("частично", "0.5")
    assert got[("H1", sys_of[slots[1]])] == ("неверно", "0")
    assert got[("H1", sys_of[slots[2]])] == ("отказ", "0")
    assert out["report"]["duplicate_pages"] == 1                          # повтор страницы тем же исполнителем
    assert out["report"]["unknown_labels"] == 1
    assert out["report"]["extra_labels"] == (1 if len(slots) < 4 else 0)
    assert {r["status"] for r in out["raters"]} == {"unchecked"}
    strict = hv.import_ratings(rows, blinding, {"min_control_labels": 4, "unchecked": "exclude"})
    assert strict["ratings"] == [] and len(strict["excluded"]) == len(out["ratings"])


def test_import_checks_answer_text_against_blinding(workspace):
    """Метка ячейки, текст которой в задании платформы не совпадает с картой ослепления, не засчитывается."""
    root, _ = workspace
    res = run_export(workspace)
    hv.write_export(res, root / "public", root / "private")
    blinding = hv.load_blinding(root / "private" / "blinding.csv")
    assert all(s["text_sha256"] for p in blinding.values() for s in p["slots"].values())
    page = next(p for p in res["waves"][1] if p["kind"] == "main" and len(p["answers"]) >= 2)
    values = hv.input_values(page)
    rows = [assignment(1, "u1", page["page_id"], {a["slot"]: "верно" for a in page["answers"]},
                       created="2026-11-23T10:00:00")]
    rows[0]["tasks"][0]["input_values"] = dict(values)                  # платформа возвращает входные поля задания
    ok = hv.import_ratings(rows, blinding, {"min_control_labels": 4})
    assert len(ok["ratings"]) == len(page["answers"]) and ok["report"].get("slot_text_mismatch", 0) == 0
    # тот же текст с другими переводами строк и пробелами (загрузка из TSV) — совпадает
    rows[0]["tasks"][0]["input_values"] = {**values, "answer_A": "  " + values["answer_A"].replace(" ", "\n ") + " "}
    assert hv.import_ratings(rows, blinding, {"min_control_labels": 4})["report"].get("slot_text_mismatch", 0) == 0
    # в задании другой ответ в ячейке A (пакет пересобран после загрузки) — метка A отбрасывается
    rows[0]["tasks"][0]["input_values"] = {**values, "answer_A": "совсем другой ответ"}
    bad = hv.import_ratings(rows, blinding, {"min_control_labels": 4})
    assert bad["report"]["slot_text_mismatch"] == 1 and len(bad["ratings"]) == len(page["answers"]) - 1
    slot_a = next(a["system_id"] for a in page["answers"] if a["slot"] == "A")
    assert slot_a not in {r["system_id"] for r in bad["ratings"]}


def test_export_refuses_to_overwrite_changed_blinding(workspace, monkeypatch):
    root, cfg = workspace
    monkeypatch.setattr(hv, "default_cleaner", lambda: fake_clean)
    monkeypatch.setattr(hv, "default_refusal_detector", lambda: fake_refusal)
    cfg = json.loads(json.dumps(cfg))
    for key in ("golden_set", "positions", "gh", "runs_dir", "public_dir", "private_dir"):
        cfg["paths"][key] = str(root / cfg["paths"][key])
    cfg["runs"] = ["run-a"]
    cfg_path = root / "hv.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg, allow_unicode=True), encoding="utf-8")
    argv = ["--config", str(cfg_path), "export", "--allow-missing"]
    blinding = root / "private" / "blinding.csv"

    assert hv.main(argv) == 0
    first = blinding.read_text(encoding="utf-8")
    assert hv.main(argv) == 0 and blinding.read_text(encoding="utf-8") == first      # тот же пакет — можно
    # новая генерация пары волны 1 после загрузки: страница меняется, карта ослепления не перезаписывается
    with open(root / "runs" / "run-a" / "generations.jsonl", "a", encoding="utf-8") as fh:
        fh.write(json.dumps(gen("p-001", "f_0__m", "Ли Цян, премьер Госсовета"), ensure_ascii=False) + "\n")
    assert hv.main(argv) == 1 and blinding.read_text(encoding="utf-8") == first
    assert hv.main(argv + ["--force"]) == 0 and blinding.read_text(encoding="utf-8") != first


def test_control_texts_are_cleaned_like_main_answers():
    golden = {f"p-{k:03d}": {**record(k, canonical=c, aliases=a, atype=t), "position_id": f"p-{k:03d}"}
              for k, c, a, t in ((1, "Хунгхомский Колизей (紅館)", ("紅館", "Hung Hom Coliseum", "Колизей Хунгхома"),
                                  "location"),
                                 (2, "Пекин", ("Beijing", "北京"), "location"))}
    pages = hv.build_control_pages(golden, set(), {1: 2}, seed=1, cleaner=fake_clean)
    texts = {a["text"] for p in pages for a in p["answers"]}
    assert "Хунгхомский Колизей" in texts and "Хунгхомский Колизей (紅館)" not in texts
    page = next(p for p in pages if p["position_id"] == "p-001")
    assert page["view"]["reference"] == "Хунгхомский Колизей (紅館)"        # эталон на странице — без изменений


def test_import_cli_round_trip(workspace, monkeypatch):
    root, cfg = workspace
    monkeypatch.setattr(hv, "default_cleaner", lambda: fake_clean)
    monkeypatch.setattr(hv, "default_refusal_detector", lambda: fake_refusal)
    cfg = json.loads(json.dumps(cfg))
    for key in ("golden_set", "positions", "gh", "runs_dir", "public_dir", "private_dir"):
        cfg["paths"][key] = str(root / cfg["paths"][key])
    cfg["paths"]["exports"] = [str(root / "private" / "export_wave1.json")]
    cfg["runs"] = ["run-a"]
    cfg["filter"] = {"min_control_accuracy": 0.75, "min_control_labels": 4}
    cfg_path = root / "hv.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg, allow_unicode=True), encoding="utf-8")

    assert hv.main(["--config", str(cfg_path), "export"]) == 1            # не хватает ответа p-004 × f_rho__m
    assert not (root / "private" / "blinding.csv").exists()
    assert hv.main(["--config", str(cfg_path), "export", "--allow-missing"]) == 0
    assert hv.main(["--config", str(cfg_path), "import"]) == 0            # выгрузки ещё нет — ничего не меняется
    assert not (root / "public" / "ratings.csv").exists()

    res = run_export(workspace)
    (root / "private" / "export_wave1.json").write_text(
        json.dumps(synthetic_export(res), ensure_ascii=False), encoding="utf-8")
    assert hv.main(["--config", str(cfg_path), "import"]) == 0
    with open(root / "public" / "ratings.csv", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert list(rows[0]) == ["position_id", "system_id", "rater", "label", "score", "comment_present"]
    assert {r["rater"] for r in rows} == {"H1", "H3", "H4"}
    assert (root / "private" / "comments.jsonl").read_text(encoding="utf-8").count("эталон спорный") == 1
    report = json.loads((root / "public" / "import_report.json").read_text(encoding="utf-8"))
    assert report["raters_excluded"] == 1


def test_platform_files_template_and_instruction(tmp_path):
    written = hv.write_platform_files(tmp_path)
    assert [p.name for p in written] == ["project_spec.json", "template.json", "instruction.html"]
    text = json.dumps(json.loads((tmp_path / "template.json").read_text(encoding="utf-8")), ensure_ascii=False)
    spec = hv.project_spec()
    inputs = set(re.findall(r'"type": "data.input", "path": "(\w+)"', text))
    outputs = set(re.findall(r'"type": "data.output", "path": "(\w+)"', text))
    assert inputs <= set(spec["input_spec"]) and outputs == set(spec["output_spec"])   # поля шаблона = поля проекта
    assert all(f'"Ответ {s}"' in text for s in hv.SLOTS)
    values = re.findall(r'"value": "([^"]+)"', text)
    assert sorted(set(values)) == sorted(hv.LABELS) and len(values) == 4 * len(hv.SLOTS)
    assert text.count('"type": "condition.required"') == len(hv.SLOTS)                  # оценка обязательна
    html = (tmp_path / "instruction.html").read_text(encoding="utf-8")
    assert "<!--" not in html and "**" not in html and html.count("<h3>") == 8
    assert "<br><b>Правильный ответ:</b>" in html


def test_instruction_html_subset():
    md = ("<!-- служебное -->\n# Заголовок\n\nАбзац **жирно**\nпродолжение.\n\n- пункт один\n  продолжение\n"
          "- пункт <два>\n\n1. шаг\n2. шаг два\n")
    assert hv.instruction_html(md) == ("<h1>Заголовок</h1>\n<p>Абзац <b>жирно</b> продолжение.</p>\n"
                                       "<ul><li>пункт один продолжение</li><li>пункт &lt;два&gt;</li></ul>\n"
                                       "<ol><li>шаг</li><li>шаг два</li></ol>\n")


def flat_assignment(a):
    """Задание в формате выгрузки Яндекс Заданий: плоские поля в camelCase, время в миллисекундах от эпохи (UTC)."""
    from datetime import datetime, timezone

    def ms(iso):
        return int(datetime.fromisoformat(iso).replace(tzinfo=timezone.utc).timestamp() * 1000)

    return {"assignmentId": a["id"], "taskId": "t-" + a["id"], "taskSuiteId": "s-" + a["id"], "poolId": "12216747",
            "workerId": a["user_id"], "status": a["status"], "inputValues": a["tasks"][0]["input_values"],
            "outputValues": a["solutions"][0]["output_values"], "createTs": ms(a["created"]),
            "submitTs": ms(a["submitted"]), "acceptTs": ms(a["submitted"]), "reward": 2.5, "overlap": None}


def test_import_flat_platform_export(workspace, tmp_path):
    """Плоская выгрузка платформы (inputValues, outputValues, workerId, время в мс) читается так же, как вложенная:
    те же метки, исполнители, контрольные ответы и минуты на страницу."""
    res = run_export(workspace)
    blinding = blinding_from(res)
    assignments = synthetic_export(res)
    path = tmp_path / "export_wave1.json"
    path.write_text(json.dumps([flat_assignment(a) for a in assignments], ensure_ascii=False), encoding="utf-8")
    loaded = hv.read_export(path)
    assert loaded[0]["user_id"] == assignments[0]["user_id"] and loaded[0]["tasks"][0]["id"] == "t-as-1"
    assert loaded[0]["created"] == assignments[0]["created"] + ".000"
    cfg = {"min_control_accuracy": 0.75, "min_control_labels": 4}
    nested, flat = hv.import_ratings(assignments, blinding, cfg), hv.import_ratings(loaded, blinding, cfg)
    assert flat["ratings"] == nested["ratings"] and flat["controls"] == nested["controls"]
    assert flat["raters"] == nested["raters"] and flat["raters"][0]["median_minutes_per_page"] == 0.5
