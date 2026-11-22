"""Оценка полного прогона: очистка ответа и отказы, сбои как худшее значение, присоединение судей, CR_id по
документу-источнику, неразрешённые цитаты Sumi, split, запрет оценки идущего прогона, публикация без текстов."""

import csv
import json
import sys
import types

import pytest

from code.eval import score_run as sr

RUN_ID = "20261123-000000-full"


def _fake_cleaner():
    """Детерминированная замена code.eval.answer_clean (тесты не зависят от реализации очистки)."""
    import re

    module = types.ModuleType("code.eval.answer_clean")

    def clean_answer(text):
        text = re.sub(r"\[\d+(?:,\s*\d+)*\]|\(\d{1,3}\)|\(собственные знания\)", " ", text or "")
        return re.sub(r"\s+", " ", text).strip()

    def detect_refusal(text):
        norm = (text or "").strip().strip(".!").lower()
        strict = norm == "я не знаю"
        soft = "недостаточно данных" in norm and "[" not in (text or "")
        return {"strict": strict, "soft": strict or soft}

    module.clean_answer = clean_answer
    module.detect_refusal = detect_refusal
    module.is_refusal = lambda text: any(detect_refusal(text).values())
    return module


def _golden(tmp_path):
    def rec(gid, ans, split, canonical=None, docs=(), draft=()):
        return {"id": gid, "version": "v1.0", "split": split, "question": {"ru": f"Вопрос {gid}?"},
                "question_type": "what", "answerable": ans,
                "answer": {"canonical": canonical, "aliases": [], "type": "entity", "lang": "ru"} if ans else None,
                "supporting_docs": [{"webpage_id": d} for d in docs],
                "provenance": {"draft": {"supporting_ids": list(draft)}}}

    records = [rec("gs-0001", True, "test", "Пекин", (111, 222), (111,)),
               rec("gs-0002", True, "test", "Токио", (333,), ()),            # нет id черновика → первый документ
               rec("gs-0003", False, "test"),
               rec("gs-0004", True, "dev", "Сеул", (444,), (444,))]
    positions = [{"id": "gs-0001", "position_id": "p-001", "region": "КНР"},
                 {"id": "gs-0002", "position_id": "p-002", "region": "Япония"},
                 {"id": "gs-0003", "position_id": "r-001", "region": "КНР"},
                 {"id": "gs-0004", "position_id": "p-004", "region": "Корея"}]
    gdir = tmp_path / "golden"
    gdir.mkdir()
    (gdir / "golden_set.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records),
                                           encoding="utf-8")
    (gdir / "positions.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in positions),
                                          encoding="utf-8")
    return gdir / "golden_set.jsonl"


def _gen(pid, sid, text, **extra):
    role = "unanswerable" if pid.startswith("r-") else "answerable"
    rec = {"question_id": pid, "position_id": pid, "role": role, "system_id": sid,
           "model_id": "Model-X-Q8_0" if "__model" in sid else "DeepSeek-R1-Distill-Qwen-32B-Q5_K_M",
           "mode": sid.split("__")[0], "prompt_version": "v", "answer": text, "answer_text": text,
           "abstained": False, "cited_ids": [], "retrieved_ids": [], "model_reported": "m", "latency_s": 1.0,
           "finish_reason": "stop", "usage": {"completion_tokens": 5}, "raw": {}, "failure": None}
    return rec | extra


def _judge(pid, sid, jid, score, label="correct", **extra):
    return {"position_id": pid, "system_id": sid, "judge_id": jid, "judge_model": jid, "label": label,
            "score": score, "rationale": "текст обоснования", "deterministic": False, "rule": None,
            "task": "correctness"} | extra


@pytest.fixture
def run_setup(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "code.eval.answer_clean", _fake_cleaner())
    monkeypatch.setattr(sr, "load_model_registry", lambda path=sr.MODELS_CONFIG: {
        "Model-X-Q8_0": {"id": "Model-X-Q8_0", "display": "Model_X 8B", "family": "Xfam"}})
    golden = _golden(tmp_path)
    cfg = tmp_path / "run.yaml"
    cfg.write_text(json.dumps({"seed": 20260917, "reference": {"golden_set": str(golden)},
                               "scoring": {"B": 200, "significance_level": 0.05}}), encoding="utf-8")

    def make_run(run_id=RUN_ID, status="completed", generations=None, judge=None, base=None, judge_meta=None):
        run_dir = (base or tmp_path / "runs") / run_id
        run_dir.mkdir(parents=True)
        (run_dir / "meta.json").write_text(json.dumps({"run_id": run_id, "status": status}), encoding="utf-8")
        (run_dir / "generations.jsonl").write_text(
            "".join(json.dumps(g, ensure_ascii=False) + "\n" for g in generations or []), encoding="utf-8")
        if judge is not None:
            (run_dir / "judge.jsonl").write_text(
                "".join(json.dumps(j, ensure_ascii=False) + "\n" for j in judge), encoding="utf-8")
        if judge_meta is not None:
            (run_dir / "judge_meta.json").write_text(json.dumps(judge_meta), encoding="utf-8")
        return run_dir

    return tmp_path, cfg, make_run


def _score(tmp_path, cfg, run_id=RUN_ID, **kwargs):
    run_dir = sr.score(run_id, config_path=str(cfg), runs_dir=tmp_path / "runs",
                       publish_path=tmp_path / "tables" / "per_item_scores.csv", **kwargs)
    with open(run_dir / "per_item.csv", newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    return run_dir, {(r["system_id"], r["position_id"]): r for r in rows}


GENERATIONS = [
    _gen("p-001", "f_0__model", "Город Пекин (собственные знания)"),
    _gen("p-002", "f_0__model", "Я не знаю."),
    _gen("r-001", "f_0__model", "Я не знаю."),
    _gen("p-004", "f_0__model", "Сеул, столица Кореи"),
    _gen("p-001", "f_rho__model", "Пекин [111]", cited_ids=[111]),
    _gen("p-002", "f_rho__model", "", finish_reason="length", failure="length_no_answer"),
    _gen("r-001", "f_rho__model", "", failure="backend_error"),
    _gen("p-004", "f_rho__model", "Недостаточно данных"),
    _gen("p-001", "sumi__corpus", "Столица — Пекин [1] [4] (2).", cited_ids=[222],
         sumi={"status": "ok", "n_unresolved_citations": 2}),
    _gen("p-002", "sumi__corpus", "Токио", cited_ids=[333]),
    _gen("r-001", "sumi__corpus", "В источниках нет ответа, недостаточно данных."),
    _gen("p-004", "sumi__corpus", "Сеул"),
]
JUDGE = [
    _judge("p-001", "f_0__model", "J1", 5), _judge("p-001", "f_0__model", "J2", 4),
    _judge("p-002", "f_0__model", "J1", 0, "not_attempted", deterministic=True, rule="strict_refusal"),
    _judge("p-002", "f_0__model", "J2", 0, "not_attempted", deterministic=True, rule="strict_refusal"),
    _judge("p-004", "f_0__model", "J1", 3, "partial"), _judge("p-004", "f_0__model", "J2", None, "partial"),
    _judge("r-001", "f_0__model", "J1", None, "abstained"),
    _judge("p-001", "f_rho__model", "J1", 2, "partial"), _judge("p-001", "f_rho__model", "J2", 3, "partial"),
    _judge("p-001", "f_rho__model", "J3", 5),                                       # чужой судья — пропуск
    _judge("p-002", "f_rho__model", "J1", 0, "incorrect", deterministic=True, rule="failure"),
    _judge("p-002", "f_rho__model", "J2", 0, "incorrect", deterministic=True, rule="failure"),
    _judge("p-004", "f_rho__model", "J1", 2, "partial"),                         # мягкий отказ: судья вызывался
    _judge("p-004", "f_rho__model", "J2", 1, "incorrect"),
]


def test_failures_score_worst_value_and_are_not_refusals(run_setup):
    tmp, cfg, make_run = run_setup
    make_run(generations=GENERATIONS, judge=JUDGE)
    _, rows = _score(tmp, cfg)
    pos = rows[("f_rho__model", "p-002")]
    assert pos["failed"] == "1" and pos["failure_kind"] == "length_no_answer"
    assert (pos["abstained"], pos["refusal_strict"], pos["refusal_soft"]) == ("0", "0", "0")
    assert (pos["em"], pos["f1"], pos["cr_id"], pos["one_minus_far"]) == ("0.0", "0.0", "0.0", "0")
    assert pos["cp_id"] == ""                                       # Ŝ = ∅ у сбоя
    assert pos["m_corr"] == "0.0" and pos["m_corr_j1"] == "0.0"     # судья оценивал систему → детерминированный 0
    neg = rows[("f_rho__model", "r-001")]
    assert neg["failed"] == "1" and neg["ar"] == "0" and neg["abstained"] == "0"


def test_refusals_cleaning_and_judge_join(run_setup):
    tmp, cfg, make_run = run_setup
    make_run(generations=GENERATIONS, judge=JUDGE)
    _, rows = _score(tmp, cfg)
    judged = rows[("f_0__model", "p-001")]
    assert judged["answer_plain"] == "Город Пекин" and judged["em"] == "0.0"   # «(собственные знания)» снято
    assert (judged["m_corr_j1"], judged["m_corr_j2"]) == ("1.0", "0.8")
    assert float(judged["m_corr"]) == pytest.approx(0.9) and judged["judge_flag"] == ""   # среднее J1, J2
    refusal = rows[("f_0__model", "p-002")]
    assert refusal["refusal_strict"] == "1" and refusal["abstained"] == "1"
    assert (refusal["one_minus_far"], refusal["f1"], refusal["m_corr"]) == ("0", "0.0", "0.0")
    assert rows[("f_0__model", "r-001")]["ar"] == "1"
    assert rows[("f_0__model", "r-001")]["m_corr"] == ""              # на G⊥ правильность — NA, метка сохранена
    assert rows[("f_0__model", "r-001")]["judge_label_j1"] == "abstained"
    partial = rows[("f_0__model", "p-004")]
    assert partial["m_corr_j1"] == "0.6" and partial["m_corr_j2"] == ""
    assert partial["m_corr"] == "0.6" and partial["judge_flag"] == "only_J1"
    hit = rows[("f_rho__model", "p-001")]
    assert hit["answer_plain"] == "Пекин" and hit["em"] == "1.0"       # цитата [111] снята до EM
    assert hit["m_corr"] == "1.0"                                     # попадание EM → 1 у обоих судей
    soft = rows[("f_rho__model", "p-004")]
    assert soft["refusal_soft"] == "1" and soft["refusal_strict"] == "0" and soft["abstained"] == "1"
    assert soft["m_corr"] == "0.0"                                    # отказ на G+ → 0 по правильности
    sumi = rows[("sumi__corpus", "p-004")]
    assert sumi["m_corr"] == "" and sumi["judge_flag"] == ""          # систему не судили → NA, без флага


def test_cr_id_source_and_unresolved_citations(run_setup):
    tmp, cfg, make_run = run_setup
    make_run(generations=GENERATIONS, judge=JUDGE)
    _, rows = _score(tmp, cfg)
    sumi = rows[("sumi__corpus", "p-001")]
    assert sumi["n_unresolved"] == "2"
    assert float(sumi["cp_id"]) == pytest.approx(1 / 3)              # 1 верная из 1 разрешённой + 2 неразрешённых
    assert float(sumi["cr_id"]) == pytest.approx(0.5)                 # S* = {111, 222}
    assert float(sumi["cr_id_source"]) == 0.0                         # источник черновика — 111
    assert sumi["display"] == "Sumi без поиска" and sumi["kind"] == "prod_api"
    rho = rows[("f_rho__model", "p-001")]
    assert float(rho["cr_id_source"]) == 1.0 and float(rho["cr_id"]) == pytest.approx(0.5)
    # у черновика нет документа-источника (все S* добавлены аннотаторами из выдачи) → CR_id по источнику — NA
    assert rows[("sumi__corpus", "p-002")]["cr_id_source"] == ""
    assert float(rows[("sumi__corpus", "p-002")]["cr_id"]) == 1.0
    assert rows[("f_0__model", "p-001")]["display"] == "Model_X 8B"   # имя из реестра моделей
    assert rows[("f_0__model", "p-001")]["family"] == "Xfam"


def test_split_filter_and_publish_without_texts(run_setup):
    tmp, cfg, make_run = run_setup
    make_run(generations=GENERATIONS, judge=JUDGE)
    run_dir, rows = _score(tmp, cfg, split="test", publish=True)
    assert len(rows) == 12 and rows[("f_0__model", "p-004")]["split"] == "dev"   # per_item — все позиции
    with open(run_dir / "summary.csv", newline="", encoding="utf-8") as fh:
        summary = {r["system_id"]: r for r in csv.DictReader(fh)}
    assert summary["f_0__model"]["n"] == "3" and summary["f_rho__model"]["n_failed"] == "2"
    assert summary["f_rho__model"]["flag_failures"] == "1"
    md = (run_dir / "summary.md").read_text(encoding="utf-8")
    assert "split test" in md and "`: ;" not in md         # у записей-сбоев нет модели — в список не попадает
    published = tmp / "tables" / "per_item_scores.csv"
    text = published.read_text(encoding="utf-8")
    header = text.splitlines()[0].split(",")
    assert header == list(sr.PUBLIC_COLUMNS)
    assert "answer_text" not in header and "answer_plain" not in header
    for secret in ("Пекин", "Недостаточно", "собственные", "обоснования"):
        assert secret not in text
    assert text.count(RUN_ID) == 12
    before = published.read_bytes()
    _score(tmp, cfg, split="test", publish=True)
    assert published.read_bytes() == before                          # повторная публикация — тот же файл


def test_publish_merges_runs_by_system(run_setup):
    tmp, cfg, make_run = run_setup
    make_run(generations=GENERATIONS, judge=JUDGE)
    _score(tmp, cfg, publish=True)
    other = "20261124-000000-sumi"
    make_run(other, generations=[_gen("p-001", "sumi__corpus", "Пекин", cited_ids=[111]),
                                 _gen("p-001", "sumi__web", "Пекин")])
    _score(tmp, cfg, run_id=other, publish=True)
    with open(tmp / "tables" / "per_item_scores.csv", newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    by_system = {}
    for r in rows:
        by_system.setdefault(r["system_id"], set()).add(r["run_id"])
    assert by_system["sumi__corpus"] == {other}                       # система перенесена в новый прогон
    assert by_system["f_0__model"] == {RUN_ID} and by_system["sumi__web"] == {other}
    assert sum(1 for r in rows if r["system_id"] == "sumi__corpus") == 1
    keys = [(r["system_id"], r["position_id"]) for r in rows]
    assert keys == sorted(keys)


def test_running_run_is_refused(run_setup):
    tmp, cfg, make_run = run_setup
    make_run(status="running", generations=GENERATIONS)
    with pytest.raises(sr.RunStillRunningError):
        _score(tmp, cfg)
    _, rows = _score(tmp, cfg, allow_running=True)
    assert len(rows) == 12


def test_cli_refuses_running_run(run_setup, monkeypatch):
    tmp, cfg, make_run = run_setup
    make_run(status="running", generations=GENERATIONS, base=tmp / "results" / "runs")
    monkeypatch.setattr(sr, "REPO_ROOT", tmp)
    with pytest.raises(SystemExit, match="running"):
        sr.main(["--run-id", RUN_ID, "--config", str(cfg)])


def test_ids_without_model_slug_and_legacy_records(run_setup):
    tmp, cfg, make_run = run_setup
    legacy = {"question_id": "p-001", "position_id": "p-001", "role": "answerable", "system_id": "baseline",
              "model_id": "Unknown", "mode": "closed_book", "answer": None, "answer_text": "",
              "cited_ids": [], "finish_reason": "length", "usage": {}, "raw": {}}
    legacy_ok = dict(legacy, position_id="p-002", answer_text="Токио", answer="Токио", finish_reason="stop")
    make_run(generations=[legacy, legacy_ok, _gen("p-001", "ext__chatgpt", "Пекин", kind="manual")])
    run_dir, rows = _score(tmp, cfg)
    old = rows[("baseline", "p-001")]
    assert old["failed"] == "1" and old["failure_kind"] == "length_no_answer"   # обрыв без ответа — сбой
    assert rows[("baseline", "p-002")]["failed"] == "0" and rows[("baseline", "p-002")]["em"] == "1.0"
    assert rows[("baseline", "p-001")]["display"] == "Unknown" and old["kind"] == "openai_compat"
    assert rows[("ext__chatgpt", "p-001")]["display"] == "ChatGPT"
    with open(run_dir / "summary.csv", newline="", encoding="utf-8") as fh:
        assert {r["system_id"] for r in csv.DictReader(fh)} == {"baseline", "ext__chatgpt"}


def test_h3_uses_m_corr_when_judged(run_setup):
    tmp, cfg, make_run = run_setup
    make_run(generations=GENERATIONS, judge=JUDGE)
    run_dir, _ = _score(tmp, cfg)
    with open(run_dir / "h3.csv", newline="", encoding="utf-8") as fh:
        h3 = list(csv.DictReader(fh))
    assert {r["metric"] for r in h3} == {"m_corr", "f1", "em", "one_minus_far"}
    assert {r["model_id"] for r in h3} == {"model"}


def test_judge_values_rules():
    both = {"J1": {"score": 4, "label": "partial"}, "J2": {"score": 2, "label": "partial"}}
    v = sr.judge_values(both, {"J1", "J2"}, True, False, False, 0.0)
    assert v["m_corr"] == pytest.approx(0.6) and v["judge_flag"] == ""        # без округления среднего
    v = sr.judge_values({"J2": {"score": 5}}, {"J1", "J2"}, True, False, False, 0.0)
    assert v["m_corr"] == 1.0 and v["judge_flag"] == "only_J2"
    v = sr.judge_values({}, {"J1", "J2"}, True, False, False, 0.0)
    assert v["m_corr"] is None and v["judge_flag"] == "no_judge"
    v = sr.judge_values(both, {"J1"}, True, False, False, 0.0)                 # J2 систему не оценивал
    assert v["m_corr_j2"] is None and v["m_corr"] == pytest.approx(0.8)
    assert sr.judge_values(both, set(), True, False, False, 0.0)["m_corr"] is None
    assert sr.judge_values(both, {"J1", "J2"}, True, True, False, 1.0)["m_corr"] == 0.0
    # нет строки судьи для пары (например, dev не оценивался) → NA, а не детерминированное значение
    none = sr.judge_values({}, {"J1", "J2"}, True, True, False, 0.0)
    assert none["m_corr"] is None and none["m_corr_j1"] is None and none["judge_flag"] == "no_judge"
    assert sr.judge_values({}, {"J1", "J2"}, True, False, True, 0.0)["m_corr"] is None      # отказ без строки
    assert sr.judge_values({}, {"J1", "J2"}, True, False, False, 1.0)["m_corr"] is None     # попадание EM без строки
    one = sr.judge_values({"J1": {"score": 3}}, {"J1", "J2"}, True, False, False, 1.0)
    assert one["m_corr"] == 1.0 and one["m_corr_j2"] is None and one["judge_flag"] == "only_J1"


def test_judge_join_drops_rows_of_other_prompt_and_previous_generation(run_setup, monkeypatch):
    tmp, cfg, make_run = run_setup
    later = "2026-11-24T10:00:00+00:00"
    gens = [_gen("p-001", "f_0__model", "Пекин, столица", created_at=later),     # перегенерирована после судьи
            _gen("p-004", "f_0__model", "Сеул, столица", created_at=later),
            _gen("p-002", "f_0__model", "Токио, столица", created_at=later)]
    judge = [
        # p-001: строка судьи старше генерации (сбой, повторённый --retry-failed) — устарела
        _judge("p-001", "f_0__model", "J1", 0, "incorrect", deterministic=True, rule="failure",
               created_at="2026-11-23T10:00:00+00:00", prompt_sha256="new"),
        _judge("p-001", "f_0__model", "J2", 4, created_at="2026-11-24T11:00:00+00:00", prompt_sha256="new"),
        # p-004: J1 — прежний промпт (калибровка), J2 — текущий
        _judge("p-004", "f_0__model", "J1", 5, created_at="2026-11-24T11:00:00+00:00", prompt_sha256="old"),
        _judge("p-004", "f_0__model", "J2", 3, "partial", created_at="2026-11-24T11:00:00+00:00",
               prompt_sha256="new"),
        # p-002: у строки есть input_sha256 — решает он, а не время
        _judge("p-002", "f_0__model", "J1", 5, created_at="2026-11-20T00:00:00+00:00", prompt_sha256="new",
               input_sha256="h-current"),
        _judge("p-002", "f_0__model", "J2", 5, created_at="2026-11-24T12:00:00+00:00", prompt_sha256="new",
               input_sha256="h-previous"),
    ]
    make_run(generations=gens, judge=judge, judge_meta={"prompt_sha256": "new", "settings": {"answer_max_chars": 50}})
    seen = {}

    def fake_hashes(generations, golden_path, answer_max_chars):
        seen["max_chars"] = answer_max_chars
        return {(g["position_id"], g["system_id"]): "h-current" for g in generations}

    monkeypatch.setattr(sr, "judge_input_hashes", fake_hashes)
    _, rows = _score(tmp, cfg)
    assert seen["max_chars"] == 50                                          # из judge_meta.json прогона
    p1 = rows[("f_0__model", "p-001")]
    assert (p1["m_corr_j1"], p1["m_corr_j2"], p1["judge_flag"]) == ("", "0.8", "only_J2")
    p4 = rows[("f_0__model", "p-004")]
    assert (p4["m_corr_j1"], p4["m_corr_j2"], p4["m_corr"]) == ("", "0.6", "0.6")
    p2 = rows[("f_0__model", "p-002")]
    assert (p2["m_corr_j1"], p2["m_corr_j2"]) == ("1.0", "")               # старая по времени, но вход тот же


def test_judge_input_hashes_match_judge_module(tmp_path, monkeypatch):
    judge = pytest.importorskip("code.eval.judge")
    run_judge = pytest.importorskip("code.eval.run_judge")
    golden = _golden(tmp_path)
    gens = [_gen("p-001", "f_0__model", "Пекин [12345]"), _gen("r-001", "f_0__model", "Я не знаю.")]
    hashes = sr.judge_input_hashes(gens, golden, 8000)
    reference = run_judge.load_reference(golden)
    for g in gens:
        expected = judge.build_item(g, reference[g["position_id"]], 8000).input_sha256()
        assert hashes[(g["position_id"], g["system_id"])] == expected


class _FakeBertScorer:
    """Замена ``bert_score.BERTScorer``: 0,9, если алиас входит в ответ, иначе 0,4; пары запоминаются."""
    hash, model_type, device = "fake_L1_no-idf", "fake-encoder", "cpu"

    def __init__(self):
        self.pairs = []

    def score(self, cands, refs):
        self.pairs += list(zip(cands, refs))
        return None, None, [0.9 if r.lower() in c.lower() else 0.4 for c, r in zip(cands, refs)]


def test_bertscore_column_rules_and_pair_cache(run_setup):
    tmp, cfg, make_run = run_setup
    make_run(generations=GENERATIONS, judge=JUDGE)
    scorer = _FakeBertScorer()
    run_dir, rows = _score(tmp, cfg, bertscore=True, bertscore_scorer=scorer, publish=True)
    got = {k: r["bertscore_f1"] for k, r in rows.items()}
    assert got[("f_0__model", "p-001")] == "0.9" and got[("sumi__corpus", "p-002")] == "0.9"
    assert got[("f_0__model", "p-002")] == "0.0"          # строгий отказ на G+ — 0
    assert got[("f_rho__model", "p-002")] == "0.0"        # сбой — худшее значение
    assert got[("f_rho__model", "p-004")] == "0.0"        # мягкий отказ — 0
    assert got[("f_0__model", "r-001")] == ""             # G⊥ — NA
    assert len(scorer.pairs) == 6 and ("Пекин", "Пекин") in scorer.pairs     # каждая пара считается один раз
    meta = json.loads((run_dir / sr.BERTSCORE_META).read_text(encoding="utf-8"))
    assert meta["hash"] == scorer.hash and meta["n_pairs_new"] == 6 and meta["n_answers"] == 9
    header = (tmp / "tables" / "per_item_scores.csv").read_text(encoding="utf-8").splitlines()[0].split(",")
    assert "bertscore_f1" in header
    cached = _FakeBertScorer()
    _, again = _score(tmp, cfg, bertscore=True, bertscore_scorer=cached)
    assert cached.pairs == [] and again[("f_0__model", "p-001")]["bertscore_f1"] == "0.9"   # всё из кэша
    _, plain = _score(tmp, cfg)
    assert plain[("f_0__model", "p-001")]["bertscore_f1"] == ""                            # без флага — пусто
