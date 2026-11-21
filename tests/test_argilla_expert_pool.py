"""Экспертное перекрытие в Argilla (ADR-032): состав датасета, файл уже размеченных позиций, возврат черновиков,
тексты для экспертов. Сервер Argilla не нужен."""

import pytest

from code import REPO_ROOT
from code.annotation import argilla_tasks as at


def row(record_id, username, status, **values):
    return {"record_id": record_id, "user_id": f"uid-{username}", "username": username, "status": status,
            "values": values}


@pytest.fixture
def pool(monkeypatch):
    positions = [{"position_id": pid} for pid in ("p-001", "p-002", "r-003", "s-004")]
    monkeypatch.setattr(at, "round_positions", lambda cfg: positions)
    return positions


def write_skip(tmp_path, monkeypatch, text):
    monkeypatch.setattr(at, "REPO_ROOT", tmp_path)
    (tmp_path / "skip.txt").write_text(text, encoding="utf-8")
    return {"paths": {"skip_records": "skip.txt"}}


def test_dataset_positions_without_skip_file_is_whole_round(pool):
    assert at.dataset_positions({"paths": {}}) == pool


def test_dataset_positions_drops_skipped(pool, tmp_path, monkeypatch):
    cfg = write_skip(tmp_path, monkeypatch, "# уже размечены\np-002\n\ns-004\n")
    assert [p["position_id"] for p in at.dataset_positions(cfg)] == ["p-001", "r-003"]


def test_dataset_positions_rejects_unknown_skip(pool, tmp_path, monkeypatch):
    cfg = write_skip(tmp_path, monkeypatch, "p-002\np-999\n")
    with pytest.raises(ValueError, match="p-999"):
        at.dataset_positions(cfg)


def test_submitted_record_ids_ignore_drafts_and_discards():
    rows = [row("p-001", "a7", "submitted"), row("p-001", "a6", "draft"), row("p-002", "a6", "draft"),
            row("p-003", "a4", "discarded"), row("p-004", "a4", "discarded"), row("p-004", "a7", "submitted")]
    assert at.submitted_record_ids(rows) == ["p-001", "p-004"]


def test_drafts_to_restore_only_on_dataset_records():
    rows = [row("p-036", "a7", "submitted"), row("p-036", "a6", "draft"),      # запись уже размечена
            row("p-037", "a6", "draft", invariance=None), row("p-121", "a3", "draft"),
            row("p-112", "a4", "discarded")]
    restored = at.drafts_to_restore(rows, {"p-037", "p-121", "p-112"})
    assert [(r["record_id"], r["username"]) for r in restored] == [("p-037", "a6"), ("p-121", "a3")]


def test_restored_draft_keeps_status_and_values():
    draft = row("p-037", "a6", "draft", answer="Пекин", comment="проверить дату")
    assert at.migrate_response(draft) == draft


def test_guidelines_for_experts_fit_panel_and_hide_internals():
    guide = (REPO_ROOT / "docs/annotation_guidelines.md").read_text(encoding="utf-8")
    assert len(at.guidelines_for_annotators(guide)) <= at.GUIDELINES_LIMIT
    texts = at.annotator_texts(guide).lower()
    assert [s for s in at.FORBIDDEN_IN_ANNOTATOR_TEXT if s.lower() in texts] == []
    assert "8 ноября" not in at.GUIDELINES_MEMO


def test_log_records_retries_only_failed_batch(monkeypatch):
    httpx = pytest.importorskip("httpx")
    sent, failures = [], {"left": 2}

    class Records:
        def log(self, chunk, batch_size):
            if chunk[0] == "r3" and failures["left"]:
                failures["left"] -= 1
                raise httpx.ReadTimeout("timeout")
            sent.append(list(chunk))

    class Dataset:
        records = Records()

    monkeypatch.setattr(at.time, "sleep", lambda s: None)
    at.log_records({"argilla": {"log_batch": 2}}, Dataset(), ["r1", "r2", "r3", "r4", "r5"])
    assert sent == [["r1", "r2"], ["r3", "r4"], ["r5"]]


def test_log_records_gives_up_after_attempts(monkeypatch):
    httpx = pytest.importorskip("httpx")

    class Records:
        def log(self, chunk, batch_size):
            raise httpx.WriteTimeout("timeout")

    class Dataset:
        records = Records()

    monkeypatch.setattr(at.time, "sleep", lambda s: None)
    with pytest.raises(httpx.WriteTimeout):
        at.log_records({"argilla": {}}, Dataset(), ["r1"])


# ---------------------------------------------------------------- личные пулы и норма

def test_credited_counts_submitted_records_only():
    rows = [row("p-1", "a4", "submitted"), row("p-2", "a4", "submitted"), row("p-3", "a4", "draft"),
            row("p-4", "a4", "discarded"), row("p-1", "a7", "submitted")]
    assert at.credited_counts(rows, ["a4", "a5", "a7"]) == {"a4": 2, "a5": 0, "a7": 1}


def test_plan_pools_fills_to_norm_with_own_drafts_first():
    remaining = [f"p-{i:03d}" for i in range(30)]
    credited = {"a4": 6, "a6": 7, "a7": 15, "a8": 0}
    drafts = {"a6": {"p-005", "p-017"}, "a7": set()}
    personal, common = at.plan_pools(remaining, credited, drafts, ["a4", "a6", "a7", "a8"], norm=10, seed=1)
    assert {u: len(ids) for u, ids in personal.items()} == {"a4": 4, "a6": 3, "a8": 10}
    assert {"p-005", "p-017"} <= set(personal["a6"])
    assert "a7" not in personal                                  # норма выполнена — пула нет
    used = [i for ids in personal.values() for i in ids] + common
    assert sorted(used) == remaining and len(set(used)) == len(used)   # каждая запись ровно в одном пуле


def test_plan_pools_is_reproducible_and_fails_when_short():
    remaining = [f"p-{i:03d}" for i in range(12)]
    a = at.plan_pools(remaining, {}, {}, ["a5", "a8"], norm=5, seed=7)
    assert a == at.plan_pools(list(reversed(remaining)), {}, {}, ["a5", "a8"], norm=5, seed=7)
    with pytest.raises(ValueError, match="не хватает"):
        at.plan_pools(remaining, {}, {}, ["a5", "a8", "a9"], norm=5, seed=7)


def pools_doc():
    return {"norm": 40, "experts": ["a4", "a7", "a8"], "credited": {"a4": 10, "a7": 52, "a8": 0},
            "pools": [{"name": "a4", "kind": "personal", "workspace": "expert-a4", "dataset": "1. a4",
                       "members": ["a4"], "records": ["p-002", "s-004"]},
                      {"name": "a8", "kind": "personal", "workspace": "expert-a8", "dataset": "1. a8",
                       "members": ["a8"], "records": ["p-001"]},
                      {"name": "common", "kind": "common", "workspace": "expert-common", "dataset": "2. общие",
                       "members": ["a4", "a8"], "records": ["r-003"]}]}


def test_apply_pool_restricts_dataset_and_members(pool, tmp_path, monkeypatch):
    import json
    monkeypatch.setattr(at, "REPO_ROOT", tmp_path)
    (tmp_path / "pools.json").write_text(json.dumps(pools_doc()), encoding="utf-8")
    cfg = {"paths": {"pools": "pools.json"}, "argilla": {"workspace": "golden-set", "dataset": "expert-v1.0"}}
    a4 = at.apply_pool(cfg, "a4")
    assert (a4["argilla"]["workspace"], a4["argilla"]["dataset"], a4["argilla"]["annotators"]) == \
        ("expert-a4", "1. a4", ["a4"])
    assert [p["position_id"] for p in at.dataset_positions(a4)] == ["p-002", "s-004"]
    assert cfg["argilla"]["dataset"] == "expert-v1.0"           # исходная конфигурация не меняется
    with pytest.raises(RuntimeError, match="нет пула"):
        at.apply_pool(cfg, "a7")


def test_drafts_restored_only_to_pool_members():
    rows = [row("p-121", "a3", "draft"), row("p-037", "a6", "draft")]
    assert at.drafts_to_restore(rows, {"p-121", "p-037"}, {"a6"}) == [rows[1]]


def test_norm_table_counts_credited_personal_and_common():
    table = {r["user"]: r for r in at.norm_table(pools_doc(), {"a4": {"a4": 2}, "common": {"a4": 1, "a8": 1}})}
    assert table["a4"] == {"user": "a4", "credited": 10, "personal_done": 2, "personal_total": 2, "common_done": 1,
                           "total": 13, "left": 27}
    assert table["a7"]["left"] == 0 and table["a7"]["personal_total"] == 0
    assert table["a8"]["total"] == 1


def test_pool_commands_require_pool(tmp_path, monkeypatch):
    with pytest.raises(SystemExit, match="--pool"):
        at.main(["push", "--config", "code/configs/annotation_expert.yaml"])
