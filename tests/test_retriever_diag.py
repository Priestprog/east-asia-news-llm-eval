"""Диагностика ретривера без сети и моделей: контексты оракула, переранжирование топ-20, проверка обрезки
эмбеддингов (оценщик, кодировщик и клиент Qdrant — подделки, данные — маленькие фикстуры)."""

import csv
import hashlib
import json
import math
import re
from types import SimpleNamespace

import numpy as np
import pytest

from code.prelim import check_truncation as ct
from code.prelim import oracle_contexts as oc
from code.prelim import rerank_top20 as rr

SPAN_A = "北京今天宣布新政策正式实施并将于明年推广"
SPAN_B = "美国经济学教授哈伊里・图尔克日前接受记者专访时表示中国经济增长潜力巨大"
SPAN_C = "".join(chr(0x4E00 + 300 + i) for i in range(60))
SPAN_D = "賽馬會今日宣布基於公眾安全理由取消今晚賽事"
MARK = "目标"  # метка фрагмента золотого документа для поддельного кросс-энкодера
CJK = re.compile(r"[㐀-鿿]")


def _jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    return path


def _hit(rank, wid, snippet, chunk=0, score=None):
    return {"rank": rank, "webpage_id": wid, "point_id": (wid << 16) | chunk,
            "score": round(0.9 - 0.01 * rank, 4) if score is None else score, "snippet_zh": snippet,
            "uri": f"https://example.org/{wid}", "published_at": "2023-04-01", "source": "example.org"}


def _filler(wid, n=3):
    return [_hit(r, wid + r, f"无关内容{r}号新闻报道") for r in range(1, n + 1)]


def _record(gid, ru, s_star=(), carrier=None, span=None, answerable=True):
    docs = [{"webpage_id": w, "urn_uuid": None, "uri": f"https://example.org/{w}", "published_at": "2023-04-01",
             "source": "example.org", "evidence_span_ru": "фрагмент" if w == carrier else None,
             "evidence_span_zh": span if w == carrier else None} for w in s_star]
    return {"id": gid, "split": "test" if gid != "gs-0002" else "dev", "question": {"ru": ru, "zh": None, "en": None},
            "answerable": answerable, "supporting_docs": docs}


@pytest.fixture
def corpus(tmp_path):
    """Четыре записи G+ на каждое правило поиска золотого фрагмента и одна запись G⊥."""
    gdir = tmp_path / "golden"
    _jsonl(gdir / "golden_set.jsonl", [
        _record("gs-0001", "Что объявил Пекин?", (1001, 3001), 1001, SPAN_A),
        _record("gs-0002", "Кто такой Тюрк?", (1002,), 1002, SPAN_B),
        _record("gs-0003", "Что произошло?", (1003,), 1003, SPAN_C),
        _record("gs-0004", "Почему отменили скачки?", (1004,), 1004, SPAN_D),
        _record("gs-0005", "Вопрос без ответа?", answerable=False),
    ])
    regions = ("КНР", "КНР", "Тайвань", "Гонконг", "Гонконг")
    _jsonl(gdir / "positions.jsonl", [{"id": f"gs-000{i}", "position_id": f"p-00{i}", "region": regions[i - 1]}
                                      for i in range(1, 6)])
    drafts = [_jsonl(tmp_path / "drafts.jsonl", [{"position_id": f"p-00{i}", "webpage_id": w}
                                                 for i, w in enumerate((1001, 1002, 1003, 2004, 1005), 1)])]
    chunk_a1 = "乙" * 20 + SPAN_A[:5] + " \n" + SPAN_A[5:] + MARK + "丙" * 20  # пробел и перевод строки внутри span
    main = [
        {"position_id": "p-001", "webpage_id": 1001, "checked_at": "2026-11-02T11:28:13+00:00", "results": [
            _hit(1, 5001, "无关内容一号"), _hit(2, 3001, "另一份支持文档"), _hit(3, 1001, chunk_a1, chunk=1),
            _hit(4, 5002, "转载：" + SPAN_A), _hit(5, 5003, "无关内容三号"), _hit(6, 5004, "无关内容四号"),
            _hit(7, 5005, "无关内容五号"), _hit(8, 5006, "无关内容六号")]},
        {"position_id": "p-002", "webpage_id": 1002, "checked_at": "2026-11-02T11:30:00+00:00",
         "results": _filler(7000, 6)},
        {"position_id": "p-003", "webpage_id": 1003, "checked_at": "2026-11-02T11:31:00+00:00",
         "results": _filler(8000, 6)},
        {"position_id": "p-004", "webpage_id": 2004, "checked_at": "2026-11-02T11:32:00+00:00", "results": [
            _hit(1, 2004, "源文档但不在支持集合中"), _hit(2, 1004, "prev\nnext\n" + SPAN_D + MARK, chunk=3),
            *[_hit(r, 6000 + r, f"无关内容{r}") for r in range(3, 8)]]},
        {"position_id": "p-005", "webpage_id": 1005, "checked_at": "2026-11-02T11:33:00+00:00",
         "results": _filler(9000, 5)},
    ]
    pilot = [{"position_id": "p-001", "webpage_id": 1001, "checked_at": "2026-10-30T00:00:00+00:00",
              "results": _filler(4000, 6)}]  # повтор позиции: побеждает первый файл
    top20 = [_jsonl(tmp_path / "main_top20.jsonl", main), _jsonl(tmp_path / "pilot_top20.jsonl", pilot)]
    docs = tmp_path / "documents"
    docs.mkdir()
    documents = {
        1001: {"text_zh": "首页 " + SPAN_A, "chunks": [
            {"chunk": 0, "text": "首页\n新闻\n" + "甲" * 40 + SPAN_A}, {"chunk": 1, "text": chunk_a1}]},
        1002: {"text_zh": SPAN_B, "chunks": [
            {"chunk": 0, "text": "导航菜单首页国际财经"}, {"chunk": 1, "text": "新华社电\n" + SPAN_B.replace("・", "·") + "图尔克说"},
            {"chunk": 2, "text": "其他内容"}]},
        1003: {"text_zh": "丁" * 400 + "\n" + SPAN_C + "\n" + "戊" * 400, "chunks": [
            {"chunk": 0, "text": "己" * 50 + SPAN_C[:30]}, {"chunk": 1, "text": SPAN_C[30:] + "庚" * 50}]},
    }
    for wid, doc in documents.items():
        (docs / f"{wid}.json").write_text(json.dumps({"webpage_id": wid, **doc}, ensure_ascii=False), encoding="utf-8")
    return SimpleNamespace(tmp=tmp_path, golden_dir=gdir, drafts=drafts, top20=top20, documents=docs,
                           out=tmp_path / "cache" / "oracle_top5.jsonl", summary=tmp_path / "public" / "summary.csv",
                           manifest=tmp_path / "public" / "manifest.json")


def _run_oracle(c, **kw):
    return oc.run(c.golden_dir, c.drafts, c.top20, c.documents, c.out, c.summary, c.manifest, **kw)


def _read_csv(path):
    with open(path, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


# --- поиск span --------------------------------------------------------------------------------

def test_normalize_keeps_original_positions():
    norm, idx = oc.normalize("a b\n　c﻿d")
    assert norm == "abcd" and idx == [0, 2, 5, 7]


def test_locate_exact_fuzzy_and_window():
    text = "甲" * 50 + "北京宣布新政策实施" + "乙" * 50
    assert oc.locate("北京宣布新政策实施", text) == (50, 59, 1.0)
    start, end, share = oc.locate("北京宣布了新政策实施", text)   # лишний иероглиф: точного вхождения нет
    assert 45 <= start <= 52 and share >= 0.8
    win = oc.window("x" * 1000 + "ABC" + "y" * 1000, 1000, 1003, 300)
    assert len(win) == 300 and "ABC" in win
    assert oc.window("короткий текст", 0, 5, 300) == "короткий текст"
    assert oc.overlap("北京上海", "北x京y上z海") == 0.0          # одиночные совпадения не считаются


def test_find_gold_prefers_chunk_with_span_far_from_edges():
    doc = {"chunks": [{"chunk": 0, "text": "甲" * 10 + "北京宣布"}, {"chunk": 1, "text": "乙乙北京宣布乙乙"}],
           "text_zh": ""}
    gold = oc.find_gold("北京 宣布", 7, doc)
    assert (gold.method, gold.chunk, gold.overlap, gold.text) == ("chunk_exact", 1, 1.0, "乙乙北京宣布乙乙")
    assert oc.find_gold("", 7, doc) is None
    assert oc.find_gold("完全不同的内容", 7, None, {"snippet_zh": "无关", "point_id": 7 << 16}) is None


# --- контексты оракула -------------------------------------------------------------------------

def test_oracle_contexts_rules_distractors_and_cache_format(corpus):
    from code.systems.retriever_cache import RetrieverCache

    stats = _run_oracle(corpus)
    assert stats["answerable"] == 4 and stats["written"] == 4
    assert stats["methods"] == {"chunk_exact": 1, "chunk_fuzzy": 1, "text_window": 1, "top20_snippet": 1}
    assert stats["n_distractors"] == {"4": 4} and stats["gold_in_top20"] == 2

    cache = RetrieverCache(corpus.out)
    assert cache.coverage(["p-001", "p-002", "p-003", "p-004"]) == 1.0
    assert cache.get("p-005") is None                         # G⊥: золотого фрагмента нет
    rows = {r["position_id"]: r for r in _read_csv(corpus.summary)}

    ctx = cache.top_k("p-001", 5)
    assert [c.rank for c in ctx] == [1, 2, 3, 4, 5]
    gold = [c for c in ctx if c.origin == "oracle"]
    assert len(gold) == 1 and gold[0].webpage_id == 1001 and gold[0].rank == int(rows["p-001"]["gold_rank"])
    assert gold[0].text == ("乙" * 20 + SPAN_A[:5] + " \n" + SPAN_A[5:] + MARK + "丙" * 20)
    assert gold[0].score == pytest.approx(0.87)              # ретривер нашёл тот же фрагмент (ранг 3)
    # S* (3001) и перепечатка со span (5002) — не дистракторы; первый файл топ-20 побеждает второй
    assert [c.webpage_id for c in ctx if c.origin == "qdrant"] == [5001, 5003, 5004, 5005]
    assert rows["p-001"]["method"] == "chunk_exact" and rows["p-001"]["gold_chunk"] == "1"
    assert rows["p-001"]["top20_rank"] == "3" and rows["p-001"]["top20_has_evidence"] == "1"

    assert rows["p-002"]["method"] == "chunk_fuzzy" and rows["p-002"]["gold_chunk"] == "1"
    assert 0.8 <= float(rows["p-002"]["overlap"]) < 1
    g3 = next(c for c in cache.top_k("p-003", 5) if c.origin == "oracle")
    assert rows["p-003"]["method"] == "text_window" and len(g3.text) == 300 and SPAN_C in g3.text
    assert g3.score == 0.0 and rows["p-003"]["top20_rank"] == ""

    ctx4 = cache.top_k("p-004", 5)
    g4 = next(c for c in ctx4 if c.origin == "oracle")
    assert rows["p-004"]["method"] == "top20_snippet" and rows["p-004"]["gold_is_source"] == "0"
    assert g4.webpage_id == 1004 and SPAN_D in g4.text and g4.score == pytest.approx(0.88)
    assert [c.webpage_id for c in ctx4 if c.origin == "qdrant"] == [6003, 6004, 6005, 6006]  # источник 2004 исключён

    # публичная сводка без текстов; манифест с sha256 обоих выходов
    assert not CJK.search(corpus.summary.read_text(encoding="utf-8"))
    entry = json.loads(corpus.manifest.read_text(encoding="utf-8"))["oracle_contexts"]
    outputs = {o["path"]: o for o in entry["outputs"]}
    assert outputs[str(corpus.out)]["sha256"] == hashlib.sha256(corpus.out.read_bytes()).hexdigest()
    assert outputs[str(corpus.out)]["public"] is False and outputs[str(corpus.summary)]["public"] is True
    assert entry["counts"]["written"] == 4 and entry["params"]["seed"] == oc.SEED


def test_oracle_contexts_are_deterministic(corpus):
    _run_oracle(corpus)
    first = corpus.out.read_bytes(), corpus.summary.read_bytes()
    _run_oracle(corpus)
    assert (corpus.out.read_bytes(), corpus.summary.read_bytes()) == first


def test_gold_slots_are_balanced_and_seeded():
    ids = [f"p-{i:03d}" for i in range(100)]
    slots = oc.gold_slots(dict.fromkeys(ids, 5), seed=20260917)
    assert sorted(np.bincount(list(slots.values()))[1:]) == [20] * 5
    assert oc.gold_slots(dict.fromkeys(reversed(ids), 5), seed=20260917) == slots   # порядок входа не важен
    assert oc.gold_slots(dict.fromkeys(ids, 5), seed=1) != slots
    assert set(oc.gold_slots({"p-1": 3, "p-2": 3, "p-3": 3}).values()) == {1, 2, 3}


def test_stale_top20_list_is_an_error(corpus):
    _jsonl(corpus.drafts[0], [{"position_id": f"p-00{i}", "webpage_id": w}
                              for i, w in enumerate((1001, 9999, 1003, 2004, 1005), 1)])
    with pytest.raises(SystemExit, match="p-002"):
        _run_oracle(corpus)


# --- переранжирование --------------------------------------------------------------------------

def _marker_scorer(pairs):
    """Поддельный кросс-энкодер: 1 — у фрагмента с меткой, 0 — у остальных (равенство решает исходный ранг)."""
    return [1.0 if MARK in doc else 0.0 for _, doc in pairs]


def test_rerank_orders_by_score_then_original_rank():
    results = [{"rank": r, "webpage_id": 10 + r, "score": 0.5, "snippet_zh": s}
               for r, s in ((2, MARK), (1, "a"), (4, MARK), (3, "b"))]
    rows = rr.rerank("вопрос", results, _marker_scorer)
    assert [(r["rank"], r["rerank_rank"]) for r in rows] == [(1, 3), (2, 1), (3, 4), (4, 2)]
    with pytest.raises(ValueError):
        rr.rerank("вопрос", results, lambda pairs: [math.nan] * len(pairs))
    with pytest.raises(ValueError):
        rr.rerank("вопрос", results, lambda pairs: [1.0])


def test_paired_bootstrap_is_paired_and_seeded():
    same = rr.paired_bootstrap([0, 1, 1, 0], [0, 1, 1, 0], B=500, seed=1)
    assert same["delta"] == 0 and same["delta_ci_low"] == 0 and same["delta_ci_high"] == 0
    a = rr.paired_bootstrap([0, 0, 1, 0, 1], [1, 0, 1, 1, 1], B=500, seed=7)
    assert a == rr.paired_bootstrap([0, 0, 1, 0, 1], [1, 0, 1, 1, 1], B=500, seed=7)
    assert a["delta"] == pytest.approx(0.4) and a["delta_ci_low"] >= 0 and a["after_ci_high"] <= 1


def test_rerank_run_with_fake_scorer(corpus):
    scores, table, manifest = corpus.tmp / "scores.csv", corpus.tmp / "rerank.csv", corpus.tmp / "rerank.json"
    paths = rr.run("all", scorer=_marker_scorer, golden_dir=corpus.golden_dir, drafts=corpus.drafts,
                   top20=corpus.top20, scores_csv=scores, retrieval_csv=table, manifest=manifest, B=300)
    assert paths == [scores, table]
    score_rows = _read_csv(scores)
    assert len(score_rows) == 8 + 6 + 6 + 7                       # только G+, по одной строке на кандидата
    assert not CJK.search(scores.read_text(encoding="utf-8"))
    p1 = {int(r["webpage_id"]): int(r["rerank_rank"]) for r in score_rows if r["position_id"] == "p-001"}
    assert p1[1001] == 1 and p1[5001] == 2                       # метка — вверх, остальные — в исходном порядке

    got = {(r["group"], r["value"], r["target"], r["metric"]): r for r in _read_csv(table)}
    s1 = got[("all", "all", "S*", "hit@1")]
    assert (int(s1["n"]), float(s1["before"]), float(s1["after"]), int(s1["n_up"])) == (4, 0.0, 0.5, 2)
    s20 = got[("all", "all", "S*", "hit@20")]
    assert float(s20["before"]) == float(s20["after"]) == 0.5    # кандидаты те же — Hit@20 не меняется
    src = got[("all", "all", "source", "hit@1")]                 # p-001 вверх, у p-004 источник уступил место
    assert (float(src["before"]), float(src["after"]), int(src["n_up"]), int(src["n_down"])) == (0.25, 0.25, 1, 1)
    mrr = got[("all", "all", "S*", "mrr")]
    assert float(mrr["before"]) == pytest.approx(0.25) and float(mrr["after"]) == pytest.approx(0.5)
    for r in got.values():
        assert float(r["delta_ci_low"]) <= float(r["delta"]) <= float(r["delta_ci_high"])
    assert ("split", "dev", "S*", "hit@1") in got and ("region", "Гонконг", "source", "mrr") in got

    entry = json.loads(manifest.read_text(encoding="utf-8"))
    assert entry["score"]["params"]["scorer"] == "injected" and entry["score"]["counts"]["pairs"] == 27
    assert entry["metrics"]["counts"] == {"positions": 4, "missing": 0}

    # этап metrics повторяется по опубликованной таблице без кэша топ-20 и без модели
    table.unlink()
    rr.run("metrics", golden_dir=corpus.golden_dir, drafts=corpus.drafts, top20=[], scores_csv=scores,
           retrieval_csv=table, manifest=manifest, B=300)
    assert {(r["group"], r["value"], r["target"], r["metric"]): r for r in _read_csv(table)} == got


# --- проверка обрезки эмбеддингов ---------------------------------------------------------------

class FakeEmbedder:
    """Вектор текста — среднее псевдослучайных векторов первых L − 2 символов (два служебных токена)."""

    dim = 16

    def _char(self, ch):
        return np.random.default_rng(ord(ch)).normal(size=self.dim)

    def encode(self, texts, max_seq_length):
        return np.array([np.mean([self._char(c) for c in t[: max_seq_length - 2]], axis=0) for t in texts])

    def n_tokens(self, texts):
        return [len(t) + 2 for t in texts]


class FakeQdrant:
    """Клиент Qdrant только с ``retrieve``: любой другой вызов — ошибка теста."""

    def __init__(self, points):
        self.points, self.calls = points, []

    def retrieve(self, collection_name, ids, with_payload, with_vectors):
        self.calls.append({"collection": collection_name, "ids": list(ids), "with_payload": with_payload,
                           "with_vectors": with_vectors})
        return [SimpleNamespace(id=i, vector=self.points[i]["vector"], payload={"chunk": self.points[i]["text"]})
                for i in ids if i in self.points]

    def __getattr__(self, name):
        raise AssertionError(f"неожиданный вызов {name}: проверка только читает индекс")


def _text(seed, n):
    return "".join(chr(0x4E00 + (seed * 131 + i * 7) % 5000) for i in range(n))


def _points(stored_length, embedder=FakeEmbedder()):
    texts = {(w << 16) | 1: _text(w, n) for w, n in ((11, 60), (12, 90), (13, 300), (14, 400), (15, 250))}
    return {pid: {"text": t, "vector": list(3.0 * embedder.encode([t], stored_length)[0]) if stored_length
                  else list(embedder.encode([_text(99, 50)], 512)[0])} for pid, t in texts.items()}


@pytest.mark.parametrize("stored, expected", [(128, 128), (512, 512)])
def test_truncation_verdict(stored, expected):
    points = _points(stored)
    ids = sorted(points) + [(16 << 16) | 1]                      # последней точки в коллекции нет
    fetched = ct.fetch_stored(FakeQdrant(points), "c", ids)
    rows = ct.compare(ids, fetched, {}, FakeEmbedder())
    assert [r["status"] for r in rows].count("missing") == 1
    summary, verdict = ct.summarize(rows)
    by = {(s["subset"], s["max_seq_length"]): s for s in summary}
    assert by[("short", 128)]["median"] == by[("short", 512)]["median"] == 1.0   # короткие — контроль
    assert by[("long", expected)]["reproduces"] == 1 and by[("long", expected)]["n"] == 3
    other = 512 if expected == 128 else 128
    assert by[("long", other)]["reproduces"] == 0 and by[("long", other)]["median"] < 1 - ct.TOL
    assert f"max_seq_length = {expected}" in verdict
    long_rows = [r for r in rows if r["status"] == "ok" and r["n_tokens"] > 128]
    assert {r["best"] for r in long_rows} == {expected}


def test_truncation_verdict_when_nothing_matches():
    rows = ct.compare(sorted(_points(0)), ct.fetch_stored(FakeQdrant(_points(0)), "c", sorted(_points(0))), {},
                      FakeEmbedder())
    summary, verdict = ct.summarize(rows)
    assert verdict.startswith("ни одна длина") and not any(s["reproduces"] for s in summary)


class LengthBlindEmbedder(FakeEmbedder):
    """Кодировщик, у которого длина не влияет на вектор: настройки 128 и 512 проверкой не различаются."""

    def encode(self, texts, max_seq_length):
        return super().encode(texts, 10 ** 6)


def test_truncation_verdict_when_both_lengths_reproduce():
    points = {pid: {**p, "vector": list(LengthBlindEmbedder().encode([p["text"]], 512)[0])}
              for pid, p in _points(128).items()}
    rows = ct.compare(sorted(points), ct.fetch_stored(FakeQdrant(points), "c", sorted(points)), {},
                      LengthBlindEmbedder())
    summary, verdict = ct.summarize(rows)
    assert not any(s["reproduces"] for s in summary)                 # ни одной длине не приписан индекс
    assert "не различает" in verdict and "128" in verdict and "512" in verdict


def test_fetch_stored_is_read_only_and_handles_named_vectors():
    points = _points(128)
    named = {pid: {**p, "vector": {"dense": p["vector"]}} for pid, p in points.items()}
    client = FakeQdrant(named)
    got = ct.fetch_stored(client, "coll", sorted(named), batch_size=2)
    assert set(got) == set(named) and len(client.calls) == 3
    assert all(c["with_vectors"] is True and c["with_payload"] == ["chunk"] and c["collection"] == "coll"
               for c in client.calls)
    two = {pid: {**p, "vector": {"dense": p["vector"], "sparse": p["vector"]}} for pid, p in points.items()}
    with pytest.raises(ValueError, match="vector-name"):
        ct.fetch_stored(FakeQdrant(two), "coll", sorted(two))
    assert set(ct.fetch_stored(FakeQdrant(two), "coll", sorted(two), vector_name="dense")) == set(two)


def test_truncation_edge_cases(tmp_path):
    points = _points(128)
    a, b = sorted(points)[:2]
    client = FakeQdrant({a: {**points[a], "vector": None}, b: {**points[b], "text": None}})
    fetched = ct.fetch_stored(client, "c", [a, b, b + 7])
    rows = ct.compare([a, b, b + 7], fetched, {b: {"snippet_zh": points[b]["text"]}}, FakeEmbedder())
    assert [r["status"] for r in rows] == ["no_vector", "ok", "missing"]
    assert rows[1]["text_source"] == "snippet" and rows[1]["cos_128"] == pytest.approx(1.0)  # текст из кэша топ-20
    assert ct.summarize(rows[:1] + rows[2:])[1].startswith("нет точек")
    with pytest.raises(SystemExit, match="нет точек"):
        ct.run(client=client, collection="c", embedder=FakeEmbedder(), top20=[_jsonl(tmp_path / "empty.jsonl", [])],
               summary_csv=tmp_path / "s.csv", points_csv=tmp_path / "p.csv", manifest=tmp_path / "m.json")
    assert len(client.calls) == 1                                 # пустая выборка не доходит до индекса


def test_sample_point_ids_is_seeded_and_order_free():
    ids = list(range(1000, 1500))
    sample = ct.sample_point_ids(ids, 50, seed=20260917)
    assert len(sample) == 50 and sample == sorted(sample) and set(sample) <= set(ids)
    assert ct.sample_point_ids(reversed(ids), 50, seed=20260917) == sample
    assert ct.sample_point_ids(ids, 50, seed=1) != sample


def test_truncation_run_writes_public_tables(tmp_path):
    points = _points(128)
    top20 = [_jsonl(tmp_path / "top20.jsonl", [{"position_id": "p-001", "webpage_id": 11, "results": [
        {"rank": r, "webpage_id": pid >> 16, "point_id": pid, "score": 0.5, "snippet_zh": points[pid]["text"][:300]}
        for r, pid in enumerate(sorted(points), 1)]}])]
    client = FakeQdrant(points)
    summary_csv, points_csv, manifest = tmp_path / "trunc.csv", tmp_path / "points.csv", tmp_path / "m.json"
    summary, verdict = ct.run(client=client, collection="coll", embedder=FakeEmbedder(), n=4, top20=top20,
                              summary_csv=summary_csv, points_csv=points_csv, manifest=manifest)
    assert len(client.calls) == 1 and len(client.calls[0]["ids"]) == 4
    assert client.calls[0]["ids"] == ct.sample_point_ids(points, 4)
    assert "max_seq_length = 128" in verdict                    # из 4 точек выборки хотя бы 2 длинные
    point_rows = _read_csv(points_csv)
    assert len(point_rows) == 4 and not CJK.search(points_csv.read_text(encoding="utf-8"))
    assert {"point_id", "n_tokens", "cos_128", "cos_512", "best"} <= set(point_rows[0])
    entry = json.loads(manifest.read_text(encoding="utf-8"))["embedding_truncation"]
    assert entry["params"]["collection"] == "coll" and entry["counts"]["verdict"] == verdict
    assert len(_read_csv(summary_csv)) == 6                       # 3 подмножества × 2 длины
