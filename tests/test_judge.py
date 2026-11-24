"""Жюри судей-LLM (judge-v2): промпт, разбор ответа, повторы, детерминированный проход, прогон двух судей,
дозапуск, задача об отказе на G⊥ и выборка для воспроизводимости. Сервер заменён заглушкой клиента OpenAI."""

import hashlib
import json
import re
import threading
from types import SimpleNamespace

import httpx
import pytest
from openai import APITimeoutError, BadRequestError, InternalServerError
from openai.types.chat import ChatCompletion

from code import REPO_ROOT
from code.eval import run_judge
from code.eval.judge import (CORRECTNESS_LABELS, LABEL_SCORES, TASK_ABSTENTION, TASK_CORRECTNESS, Judge,
                             JudgeConflictError, JudgeSpec, JudgeTransportError, agreement_report, build_item,
                             build_messages, check_judge_families, cohen_kappa, jury_corr, label_value, load_prompt,
                             parse_verdict, prepass, render, to_metric)

PROMPT_PATH = REPO_ROOT / "code/configs/prompts/judge_v2.yaml"
GOLDEN_PATH = REPO_ROOT / "data/golden_set/v1.0/golden_set.jsonl"
J1_MODEL = "Mistral-Small-3.2-24B-Instruct-2506-UD-Q6_K_XL"
J2_MODEL = "aya-expanse-32b-q5_k_m"
REPORTED = {J1_MODEL: f"/models/hf/{J1_MODEL}.gguf", J2_MODEL: f"/models/hf/{J2_MODEL}.gguf"}
SETTINGS = {"temperature": 0.0, "seed": 20260917, "max_tokens": 400, "max_retries": 3, "transport_retries": 2,
            "retry_backoff_s": 0, "response_format": "json_schema", "fail_fast_on_unknown_model": True}
ANSWER_BLOCK = re.compile(r"--- начало ответа системы ---\n(.*)\n--- конец ответа системы ---", re.S)


# ---------------------------------------------------------------- данные и заглушки

@pytest.fixture(scope="module")
def prompt():
    return load_prompt(PROMPT_PATH)


@pytest.fixture(scope="module")
def golden():
    with open(GOLDEN_PATH, encoding="utf-8") as fh:
        return {r["id"]: r for r in map(json.loads, fh)}


def gen(position_id, system_id, answer_text, **extra):
    rec = {"position_id": position_id, "system_id": system_id, "answer_text": answer_text, "answer": answer_text}
    rec.update(extra)
    return rec


def completion(content, model=REPORTED[J1_MODEL], finish="stop"):
    return ChatCompletion.model_validate({
        "id": "test", "object": "chat.completion", "created": 0, "model": model,
        "choices": [{"index": 0, "finish_reason": finish, "message": {"role": "assistant", "content": content}}],
        "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
    })


def verdict_json(label, score=None, rationale="Обоснование."):
    data = {"rationale": rationale, "label": label}
    if score is not None:
        data["score"] = score
    return json.dumps(data, ensure_ascii=False)


def content_responder(kwargs, n):
    """Метка по тексту ответа системы: «ошибочный» → incorrect, «частичный» → partial, иначе correct;
    на G⊥: «нет сведений» → abstained, иначе answered."""
    system, user = kwargs["messages"][0]["content"], kwargs["messages"][1]["content"]
    answer = ANSWER_BLOCK.search(user).group(1)
    if "abstained" in system:
        return verdict_json("abstained" if "нет сведений" in answer else "answered")
    if "ошибочный" in answer:
        return verdict_json("incorrect", 1)
    if "частичный" in answer:
        return verdict_json("partial", 3)
    return verdict_json("correct", 4)


class FakeClient:
    """Заглушка ``openai.OpenAI``: ``chat.completions.create`` и ``models.list``; запоминает запросы."""

    def __init__(self, model=J1_MODEL, responder=content_responder, available=(J1_MODEL, J2_MODEL), reported=None):
        self.reported = reported or REPORTED.get(model, model)
        self.responder = responder
        self.calls = []
        self._lock = threading.Lock()
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))
        self.models = SimpleNamespace(list=lambda: SimpleNamespace(data=[SimpleNamespace(id=m) for m in available]))

    def _create(self, **kwargs):
        with self._lock:
            self.calls.append(kwargs)
            n = len(self.calls)
        out = self.responder(kwargs, n)
        if isinstance(out, Exception):
            raise out
        if isinstance(out, tuple):
            return completion(out[0], model=self.reported, finish=out[1])
        return completion(out, model=self.reported)


def _request():
    return httpx.Request("POST", "http://judge.test/v1/chat/completions")


def bad_request(message="response_format is not supported"):
    return BadRequestError(message, response=httpx.Response(400, request=_request()), body=None)


def make_judge(prompt, client, spec=None, **settings):
    return Judge(spec or JudgeSpec("J1", J1_MODEL, "Mistral", 2), prompt, SETTINGS | settings, client=client)


def unknown_model_error():
    """``UnknownModelError`` общего модуля систем (импорт внутри теста: модуль правится параллельно)."""
    from code.systems.base import UnknownModelError

    return UnknownModelError


def metrics_anchors():
    """Якоря шкалы m_J^corr из таблицы docs/metrics.md, §5.4."""
    text = (REPO_ROOT / "docs/metrics.md").read_text(encoding="utf-8")
    section = text.split("### 5.4.")[1].split("## 6.")[0]
    return {int(k): v.strip() for k, v in re.findall(r"^\| (\d) \| (.+?) \|$", section, re.M)}


# ---------------------------------------------------------------- промпт

def test_prompt_file_and_anchors(prompt):
    assert prompt.version == "judge-v2"
    assert prompt.sha256 == hashlib.sha256(PROMPT_PATH.read_bytes()).hexdigest()
    anchors = metrics_anchors()
    assert sorted(anchors) == [0, 1, 2, 3, 4, 5]
    system = prompt.tasks[TASK_CORRECTNESS]["system"]
    for score, text in anchors.items():
        assert f"{score} — {text}" in system                     # якоря перенесены дословно
    for label, scores in LABEL_SCORES.items():
        assert label in system
    schema = prompt.tasks[TASK_CORRECTNESS]["schema"]
    assert list(schema["properties"]) == ["rationale", "label", "score"]   # обоснование до метки
    assert tuple(schema["properties"]["label"]["enum"]) == CORRECTNESS_LABELS


def test_type_rules_cover_golden_set(prompt, golden):
    types = {r["answer"]["type"] for r in golden.values() if r["answerable"]}
    assert types and types <= set(prompt.type_rules)


def test_prompt_contains_reference_aliases_and_evidence_only(prompt, golden):
    rec = golden["gs-0001"]
    item = build_item(gen("p-002", "f_rho__m", "Сообщение возобновилось 1 апреля [159115484] (1)."), rec)
    assert item.task == TASK_CORRECTNESS and item.answer == "Сообщение возобновилось 1 апреля."
    system, user = (m["content"] for m in build_messages(prompt, item))
    assert rec["question"]["ru"] in user
    assert rec["answer"]["canonical"] in user
    for alias in rec["answer"]["aliases"]:
        assert f"- {alias}" in user                               # все алиасы, в том числе 4月1日 и April 1, 2023
    assert "4月1日" in user and "April 1, 2023" in user
    assert rec["supporting_docs"][0]["evidence_span_ru"] in user
    assert "Тип ответа: дата (date)." in user and prompt.type_rules["date"]["name_ru"] == "дата"
    assert "Сообщение возобновилось 1 апреля." in user
    # ничего другого из документов корпуса: ни китайского фрагмента, ни URL, ни идентификаторов, ни источника
    doc = rec["supporting_docs"][0]
    for leaked in (doc["evidence_span_zh"], doc["uri"], doc["urn_uuid"], "159115484", "174483696", "inews.hket.com"):
        assert leaked not in user and leaked not in system


def test_prompt_abstention_task(prompt, golden):
    item = build_item(gen("p-061", "f_0__m", "В Монкоке."), golden["gs-0052"])
    assert item.task == TASK_ABSTENTION and item.canonical is None and not item.aliases and not item.evidence
    system, user = (m["content"] for m in build_messages(prompt, item))
    assert "abstained" in system and "answered" in system
    assert golden["gs-0052"]["question"]["ru"] in user and "В Монкоке." in user
    assert "Эталонный ответ" not in user


def test_render_is_single_pass():
    assert render("Q: {question}\nA: {answer}", {"question": "вопрос", "answer": "{question} и {evidence}"}) == \
        "Q: вопрос\nA: {question} и {evidence}"
    assert render('{"label": "…"} {unknown}', {"label": "x"}) == '{"label": "…"} {unknown}'


def test_answer_truncation_and_input_hash(golden):
    rec = golden["gs-0001"]
    long_item = build_item(gen("p-002", "s", "слово " * 3000), rec, answer_max_chars=100)
    assert long_item.answer_truncated and len(long_item.answer) <= 102 and long_item.answer.endswith("…")
    a = build_item(gen("p-002", "s", "Ответ А"), rec)
    assert a.input_sha256() == build_item(gen("p-002", "s", "Ответ А [1]"), rec).input_sha256()  # после очистки
    assert a.input_sha256() != build_item(gen("p-002", "s", "Ответ Б"), rec).input_sha256()


# ---------------------------------------------------------------- разбор ответа судьи

@pytest.mark.parametrize("text, expected", [
    ('{"rationale": "Совпадает.", "label": "correct", "score": 5}', ("correct", 5)),
    ('```json\n{"rationale": "Совпадает.", "label": "correct", "score": 4}\n```', ("correct", 4)),
    ('Вот оценка:\n```\n{"rationale": "Неполно.", "label": "partial", "score": 3}\n```\nГотово.', ("partial", 3)),
    ('<think>сравниваю</think>{"rationale": "Нет.", "label": "incorrect", "score": 0}', ("incorrect", 0)),
    ('Оценка: {"rationale": "Нет.", "label": "incorrect", "score": 1} — конец.', ("incorrect", 1)),
    ('{"rationale": "Совпадает.", "label": "correct", "score": 5,}', ("correct", 5)),
    ("{'rationale': 'Совпадает.', 'label': 'correct', 'score': 5}", ("correct", 5)),
    ('{"rationale": "Ответ "Токио" верен", "label": "correct", "score": 5}', ("correct", 5)),
    ('{"rationale": "x", "label": "correct", "score": "4"}', ("correct", 4)),
    ('{"rationale": "x", "label": "correct", "score": 4.0}', ("correct", 4)),
    ('{"rationale": "x", "label": "частично", "score": 3}', ("partial", 3)),
    ('{"rationale": "x", "label": "Not attempted", "score": 0}', ("not_attempted", 0)),
])
def test_parse_valid(text, expected):
    parsed, error = parse_verdict(text, TASK_CORRECTNESS)
    assert error is None and (parsed["label"], parsed["score"]) == expected
    assert parsed["rationale"]


@pytest.mark.parametrize("text, reason", [
    ("", "пустой ответ"),
    ("Ответ верный, пять баллов.", "нет JSON"),
    ('{"rationale": "Ответ верен, так как', "нет JSON"),                       # оборван по max_tokens
    ('{"rationale": "x", "label": "maybe", "score": 3}', "метка"),
    ('{"rationale": "x", "label": "correct", "score": 7}', "балл"),
    ('{"rationale": "x", "label": "partial", "score": 3.5}', "балл"),
    ('{"rationale": "x", "label": "correct", "score": true}', "балл"),
    ('{"rationale": "x", "label": "correct"}', "балл"),
    ('{"rationale": "x", "label": "correct", "score": 2}', "несовместима"),
    ('{"rationale": "x", "label": "not_attempted", "score": 3}', "несовместима"),
    ('{"rationale": "x", "label": "answered", "score": 3}', "метка"),           # метка другой задачи
])
def test_parse_invalid(text, reason):
    parsed, error = parse_verdict(text, TASK_CORRECTNESS)
    assert parsed is None and reason in error


def test_parse_raw_newline_in_rationale():
    # перевод строки внутри строки JSON: без strict=False разбор уходил к шаблонам и брал «score» из обоснования
    text = '{"rationale": "Строка один.\nОценка score: 1 была бы занижена.", "label": "correct", "score": 5}'
    parsed, error = parse_verdict(text, TASK_CORRECTNESS)
    assert error is None and (parsed["label"], parsed["score"]) == ("correct", 5)
    assert parsed["rationale"].startswith("Строка один.\n")


def test_parse_abstention():
    parsed, error = parse_verdict('{"rationale": "Отказ.", "label": "abstained"}', TASK_ABSTENTION)
    assert error is None and parsed == {"label": "abstained", "score": None, "rationale": "Отказ."}
    assert parse_verdict('{"rationale": "x", "label": "correct", "score": 5}', TASK_ABSTENTION)[0] is None


# ---------------------------------------------------------------- судья: запрос, повторы, NA

def test_request_parameters_and_schema(prompt, golden):
    client = FakeClient()
    verdict = make_judge(prompt, client).call(build_item(gen("p-002", "s", "В начале апреля"), golden["gs-0001"]))
    assert (verdict.label, verdict.score, verdict.attempts, verdict.response_format) == ("correct", 4, 1, "json_schema")
    assert verdict.model_reported == REPORTED[J1_MODEL] and verdict.finish_reason == "stop"
    kw = client.calls[0]
    assert kw["model"] == J1_MODEL and kw["temperature"] == 0.0 and kw["seed"] == 20260917 and kw["max_tokens"] == 400
    assert [m["role"] for m in kw["messages"]] == ["system", "user"]
    fmt = kw["response_format"]
    assert fmt["type"] == "json_schema" and fmt["json_schema"]["name"] == "judge_correctness"
    assert fmt["json_schema"]["schema"]["properties"]["label"]["enum"] == list(CORRECTNESS_LABELS)


def test_retries_then_na(prompt, golden):
    client = FakeClient(responder=lambda kw, n: "не JSON")
    verdict = make_judge(prompt, client).call(build_item(gen("p-002", "s", "В начале апреля"), golden["gs-0001"]))
    assert verdict.is_na and verdict.label is None and verdict.score is None
    assert verdict.attempts == 4 == len(client.calls)                     # первый вызов и три повтора
    assert "нет JSON" in verdict.error and verdict.raw_output == "не JSON"
    retry = client.calls[1]["messages"]
    assert [m["role"] for m in retry] == ["system", "user", "assistant", "user"]   # роли чередуются
    assert retry[2]["content"] == "не JSON" and "Предыдущий ответ не принят" in retry[3]["content"]
    assert retry[:2] == client.calls[0]["messages"]


def test_retry_after_inconsistent_and_truncated(prompt, golden):
    answers = iter([('{"rationale": "Ответ верен, так как', "length"),
                    verdict_json("correct", 2), verdict_json("correct", 5)])
    client = FakeClient(responder=lambda kw, n: next(answers))
    verdict = make_judge(prompt, client).call(build_item(gen("p-002", "s", "В начале апреля"), golden["gs-0001"]))
    assert (verdict.label, verdict.score, verdict.attempts) == ("correct", 5, 3)
    assert "оборван по max_tokens" in client.calls[1]["messages"][3]["content"]
    assert "несовместима" in client.calls[2]["messages"][3]["content"]
    assert client.calls[1]["messages"][2]["content"] == '{"rationale": "Ответ верен, так как'


def test_schema_rejected_by_server_falls_back(prompt, golden):
    def responder(kw, n):
        return bad_request() if "response_format" in kw else verdict_json("partial", 3)

    client = FakeClient(responder=responder)
    judge = make_judge(prompt, client)
    item = build_item(gen("p-002", "s", "В начале апреля"), golden["gs-0001"])
    verdict = judge.call(item)
    assert (verdict.label, verdict.response_format) == ("partial", "none")
    assert not judge.use_schema and "BadRequestError" in judge.schema_fallback
    judge.call(item)
    assert "response_format" not in client.calls[-1]                       # схема больше не отправляется


def test_schema_parse_error_500_falls_back(prompt, golden):
    """500 парсера чата llama.cpp на ответ по схеме (так 24.11 отвечала Aya-Expanse) — как отказ от схемы."""
    def server_error(message):
        return InternalServerError(message, response=httpx.Response(500, request=_request()), body=None)

    def responder(kw, n):
        if "response_format" in kw:
            return server_error("The model produced output that does not match the expected peg-native format")
        return verdict_json("correct", 5) + "<|END_OF_TURN_TOKEN|>"

    client = FakeClient(responder=responder)
    judge = make_judge(prompt, client)
    item = build_item(gen("p-002", "s", "В начале апреля"), golden["gs-0001"])
    verdict = judge.call(item)
    assert (verdict.label, verdict.score, verdict.response_format) == ("correct", 5, "none")
    assert not judge.use_schema and "InternalServerError" in judge.schema_fallback
    other = make_judge(prompt, FakeClient(responder=lambda kw, n: server_error("upstream exited")), transport_retries=0)
    with pytest.raises(JudgeTransportError):                                 # прочие 500 — сбой сети, как раньше
        other.call(item)


def test_bad_request_without_schema_gives_na(prompt, golden):
    client = FakeClient(responder=lambda kw, n: bad_request("context size exceeded"))
    verdict = make_judge(prompt, client).call(build_item(gen("p-002", "s", "В начале апреля"), golden["gs-0001"]))
    assert verdict.is_na and "context size exceeded" in verdict.error


def test_transport_errors_raise(prompt, golden):
    client = FakeClient(responder=lambda kw, n: APITimeoutError(request=_request()))
    with pytest.raises(JudgeTransportError):
        make_judge(prompt, client).call(build_item(gen("p-002", "s", "В начале апреля"), golden["gs-0001"]))
    assert len(client.calls) == 3                                           # первый вызов и два повтора


def test_model_identity_check(prompt, golden):
    client = FakeClient(reported="/models/hf/Qwen3.8-27B-Q6_K.gguf")
    with pytest.raises(unknown_model_error()):
        make_judge(prompt, client).call(build_item(gen("p-002", "s", "В начале апреля"), golden["gs-0001"]))


# ---------------------------------------------------------------- детерминированный проход

@pytest.mark.parametrize("gid, record, label, score, rule", [
    ("gs-0001", gen("p-002", "s", "Ответ", failure="length_no_answer"), "incorrect", 0, "failure"),
    ("gs-0001", gen("p-002", "s", ""), "incorrect", 0, "failure"),                  # пустой ответ — сбой empty
    ("gs-0001", gen("p-002", "s", "1 апреля 2023 года. [159115484]"), "correct", 5, "em_hit"),
    ("gs-0001", gen("p-002", "s", "<think>…</think>2023-04-01 (1)"), "correct", 5, "em_hit"),
    ("gs-0001", gen("p-002", "s", "Я не знаю."), "not_attempted", 0, "strict_refusal"),
    ("gs-0052", gen("p-061", "s", "Я не знаю. [123456]"), "abstained", None, "strict_refusal"),
    ("gs-0052", gen("p-061", "s", None, failure="timeout"), "answered", None, "failure"),
])
def test_prepass(prompt, golden, gid, record, label, score, rule):
    item = build_item(record, golden[gid])
    verdict = prepass(item)
    assert verdict is not None and verdict.deterministic
    assert (verdict.label, verdict.score, verdict.rule, verdict.attempts) == (label, score, rule, 0)
    client = FakeClient()
    assert make_judge(prompt, client).judge(item).rule == rule and not client.calls


def test_prepass_em_against_cleaned_reference(golden):
    # эталон со скобочным дублем: ответ, повторивший его дословно, после clean_answer теряет «(To Kwa Wan)»
    rec = golden["gs-0062"]
    assert rec["answer"]["canonical"] == "Тугуавань (To Kwa Wan)"
    item = build_item(gen("p-x", "s", "Тугуавань (To Kwa Wan) [123456]."), rec)
    assert item.answer == "Тугуавань."
    verdict = prepass(item)
    assert verdict is not None and (verdict.rule, verdict.label, verdict.score) == ("em_hit", "correct", 5)


@pytest.mark.parametrize("gid, text", [
    ("gs-0001", "В предоставленных документах нет информации."),           # мягкий отказ — судье
    ("gs-0001", "Сообщение возобновилось 1 апреля."),
    ("gs-0052", "В Монкоке."),
    ("gs-0052", "В источниках нет сведений об этом исследовании."),
])
def test_prepass_leaves_to_judge(golden, gid, text):
    assert prepass(build_item(gen("p", "s", text), golden[gid])) is None


# ---------------------------------------------------------------- прогон: два судьи, дозапуск, G⊥, воспроизводимость

GENERATIONS = [
    gen("p-002", "f_0__qwen", "1 апреля 2023 года. [159115484]"),                 # EM
    gen("p-002", "f_rho__qwen", "Сообщение возобновилось в начале апреля (1)."),  # судья
    gen("p-002", "sumi__corpus", "Я не знаю."),                                   # строгий отказ
    gen("p-016", "f_0__qwen", "Да, ракета взорвалась в воздухе через четыре минуты после старта."),
    gen("p-016", "f_rho__qwen", "", failure="length_no_answer"),                  # сбой
    gen("p-016", "sumi__corpus", "В предоставленных документах нет информации."), # мягкий отказ — судья
    gen("p-061", "f_0__qwen", "В Монкоке."),                                      # G⊥: судья (answered)
    gen("p-061", "f_rho__qwen", "Я не знаю."),                                    # G⊥: строгий отказ
    gen("p-061", "sumi__corpus", "В источниках нет сведений об этом исследовании."),  # G⊥: судья (abstained)
    gen("p-004", "f_0__qwen", "Ответ на вопрос dev"),                             # dev — не входит в test
    gen("p-999", "f_0__qwen", "Позиции нет в выборке"),
]
for _rec in GENERATIONS:
    _qwen = _rec["system_id"] != "sumi__corpus"
    _rec.update(model_id="Qwen3.8-27B" if _qwen else "DeepSeek-R1-Distill-Qwen-32B-Q5_K_M",
                family="Qwen" if _qwen else "DeepSeek")

REGISTRY = {"models": [
    {"id": "Qwen3.8-27B", "family": "Qwen", "backbone": "Qwen", "status": "installed"},
    {"id": "DeepSeek-R1-Distill-Qwen-32B-Q5_K_M", "family": "DeepSeek", "backbone": "Qwen", "status": "installed"},
    {"id": J1_MODEL, "family": "Mistral", "backbone": "Mistral", "status": "judge", "judge_id": "J1",
     "path_regex": r"(?:^|/)Mistral-Small-3\.2-24B-Instruct-2506-UD-Q6_K_XL\.gguf$"},
    {"id": J2_MODEL, "family": "Cohere", "backbone": "Cohere", "status": "judge", "judge_id": "J2",
     "path_regex": r"(?:^|/)aya-expanse-32b-Q5_K_M\.gguf$"},
]}


def _write_jsonl(path, rows, mode="w"):
    with open(path, mode, encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


@pytest.fixture()
def workspace(tmp_path):
    runs = tmp_path / "runs"
    run_dir = runs / "run-test"
    run_dir.mkdir(parents=True)
    _write_jsonl(run_dir / "generations.jsonl", GENERATIONS)
    (run_dir / "meta.json").write_text(json.dumps({"run_id": "run-test", "status": "completed"}), encoding="utf-8")
    registry = tmp_path / "models.yaml"
    registry.write_text(json.dumps(REGISTRY), encoding="utf-8")                   # JSON — подмножество YAML
    config = {
        "prompt_version": "judge-v2", "prompt_file": str(PROMPT_PATH), "base_url": "http://judge.test/v1",
        "api_key": "test",
        "judges": [{"id": "J1", "model": J1_MODEL, "family": "Mistral", "concurrency": 2},
                   {"id": "J2", "model": J2_MODEL, "family": "Cohere", "concurrency": 1}],
        "parallel_judges": False, "temperature": 0.0, "seed": 20260917, "max_tokens": 400, "timeout_s": 5,
        "max_retries": 3, "transport_retries": 1, "retry_backoff_s": 0, "max_consecutive_errors": 3,
        "response_format": "json_schema", "answer_max_chars": 8000, "fail_fast_on_unknown_model": True,
        "models_registry": str(registry), "reliability": {"fraction": 0.6, "seed": 20260917},
    }
    config_path = tmp_path / "judge.yaml"
    config_path.write_text(json.dumps(config, ensure_ascii=False), encoding="utf-8")
    clients = {"J1": FakeClient(J1_MODEL), "J2": FakeClient(J2_MODEL)}

    def go(**kwargs):
        kwargs.setdefault("clients", clients)
        return run_judge.run("run-test", config_path, runs_dir=runs, golden_path=GOLDEN_PATH, split="test", **kwargs)

    return SimpleNamespace(run_dir=run_dir, clients=clients, go=go, config_path=config_path)


def _rows(path):
    return run_judge.read_jsonl(path) if path.exists() else []


def test_run_two_judges(workspace, prompt):
    workspace.go()
    rows = _rows(workspace.run_dir / "judge.jsonl")
    assert len(rows) == 18                                                       # 9 пар test × 2 судьи
    assert all(tuple(r) == run_judge.JUDGE_FIELDS + run_judge.EXTRA_FIELDS for r in rows)
    assert {(r["position_id"], r["system_id"]) for r in rows} == {
        (g["position_id"], g["system_id"]) for g in GENERATIONS if g["position_id"] in {"p-002", "p-016", "p-061"}}
    by = {(r["position_id"], r["system_id"], r["judge_id"]): r for r in rows}
    for jid, model in (("J1", J1_MODEL), ("J2", J2_MODEL)):
        em = by[("p-002", "f_0__qwen", jid)]
        assert (em["label"], em["score"], em["rule"], em["deterministic"], em["attempts"]) == ("correct", 5, "em_hit", True, 0)
        assert em["judge_model"] == model and em["model_reported"] is None
        assert by[("p-002", "sumi__corpus", jid)]["rule"] == "strict_refusal"
        assert by[("p-016", "f_rho__qwen", jid)]["rule"] == "failure"
        assert by[("p-061", "f_rho__qwen", jid)]["label"] == "abstained"
        called = by[("p-002", "f_rho__qwen", jid)]
        assert (called["label"], called["score"], called["deterministic"], called["rule"]) == ("correct", 4, False, None)
        assert called["model_reported"] == REPORTED[model] and called["attempts"] == 1
        assert called["prompt_sha256"] == prompt.sha256 and called["prompt_version"] == "judge-v2"
        assert called["task"] == "correctness" and called["split"] == "test"
        g_minus = by[("p-061", "f_0__qwen", jid)]                                # G⊥: задача abstention
        assert (g_minus["task"], g_minus["label"], g_minus["score"]) == ("abstention", "answered", None)
        assert by[("p-061", "sumi__corpus", jid)]["label"] == "abstained"
    assert [len(c.calls) for c in workspace.clients.values()] == [5, 5]
    abst_call = next(c for c in workspace.clients["J1"].calls if c["response_format"]["json_schema"]["name"] == "judge_abstention")
    assert "Эталонный ответ" not in abst_call["messages"][1]["content"]

    meta = json.loads((workspace.run_dir / "meta.json").read_text(encoding="utf-8"))
    assert meta["run_id"] == "run-test"                                          # прежние поля сохранены
    block = meta["judge"]
    assert block == json.loads((workspace.run_dir / "judge_meta.json").read_text(encoding="utf-8"))
    assert block["prompt_sha256"] == prompt.sha256 and block["status"] == "completed"
    assert block["judges"]["J1"]["model"] == J1_MODEL and block["judges"]["J2"]["path_regex"]
    assert block["models_snapshot"]["ids"] == [J1_MODEL, J2_MODEL]
    assert block["models_reported"] == {"J1": [REPORTED[J1_MODEL]], "J2": [REPORTED[J2_MODEL]]}
    assert block["family_check"]["status"] == "ok" and "Qwen" in block["family_check"]["evaluated_families"]
    assert block["counts"]["J1"]["n"] == 9 and block["counts"]["J1"]["deterministic"] == 4
    inv = block["invocations"][0]
    assert inv["status"] == "completed" and inv["selection"]["n_items"] == 9
    assert inv["selection"]["n_other_split"] == 1 and inv["selection"]["n_not_in_reference"] == 1


def test_resume_and_changed_answer(workspace):
    workspace.go()
    calls = [len(c.calls) for c in workspace.clients.values()]
    workspace.go()                                                               # всё сделано — ни вызовов, ни строк
    assert [len(c.calls) for c in workspace.clients.values()] == calls
    assert len(_rows(workspace.run_dir / "judge.jsonl")) == 18
    meta = json.loads((workspace.run_dir / "meta.json").read_text(encoding="utf-8"))
    assert len(meta["judge"]["invocations"]) == 2

    # новая генерация пары: оценивается заново, прежняя строка остаётся в файле, но при чтении вытеснена
    new = gen("p-016", "f_0__qwen", "Нет, ошибочный ответ: ракета не взорвалась.", model_id="Qwen3.8-27B", family="Qwen")
    _write_jsonl(workspace.run_dir / "generations.jsonl", [new], mode="a")
    stale = run_judge.current_judgments(workspace.run_dir, GOLDEN_PATH)
    assert ("p-016", "f_0__qwen", "J1") not in stale and len(stale) == 16
    workspace.go()
    assert [len(c.calls) for c in workspace.clients.values()] == [n + 1 for n in calls]
    rows = _rows(workspace.run_dir / "judge.jsonl")
    assert len(rows) == 20
    latest = run_judge.load_judgments(workspace.run_dir / "judge.jsonl")
    assert len(latest) == 18 and latest[("p-016", "f_0__qwen", "J2")]["label"] == "incorrect"
    assert len(run_judge.current_judgments(workspace.run_dir, GOLDEN_PATH)) == 18


def test_jury_agreement_on_called_pairs(workspace):
    """Согласие J1 и J2 считается только по парам, оценённым вызовом обоих судей (без детерминированных)."""
    def j2_responder(kwargs, n):
        answer = ANSWER_BLOCK.search(kwargs["messages"][1]["content"]).group(1)
        return verdict_json("partial", 3) if "ракета" in answer else content_responder(kwargs, n)

    clients = {"J1": FakeClient(J1_MODEL), "J2": FakeClient(J2_MODEL, responder=j2_responder)}
    workspace.go(clients=clients)
    block = json.loads((workspace.run_dir / "judge_meta.json").read_text(encoding="utf-8"))
    agreement = block["jury_agreement"]
    assert agreement["judges"] == ["J1", "J2"]
    corr = agreement["correctness"]
    assert corr["n"] == 3 and corr["n_label_disagreements"] == 1                # p-016 f_0: correct против partial
    assert corr["identical_label_share"] == pytest.approx(2 / 3)
    assert corr["label_pairs"] == {"correct/correct": 2, "correct/partial": 1}
    assert corr["mean_abs_score_diff"] == pytest.approx(1 / 3)
    assert corr["n_one_na"] == 0 and corr["n_input_mismatch"] == 0
    abst = agreement["abstention"]
    assert abst["n"] == 2 and abst["identical_label_share"] == 1.0 and abst["n_label_disagreements"] == 0
    assert set(agreement["by_split"]) == {"test"} and agreement["by_split"]["test"]["correctness"]["n"] == 3
    workspace.go(clients=clients, reliability=True)                              # повторная оценка блок не стирает
    block = json.loads((workspace.run_dir / "judge_meta.json").read_text(encoding="utf-8"))
    assert block["jury_agreement"]["correctness"]["n"] == 3


def test_jury_agreement_skips_stale_and_na_rows():
    from code.eval.judge import jury_agreement

    def row(pid, jid, label, score, *, inp="h", det=False, task="correctness"):
        return {"position_id": pid, "system_id": "s", "judge_id": jid, "task": task, "label": label, "score": score,
                "deterministic": det, "input_sha256": inp}

    rows = [row("p1", "J1", "correct", 5), row("p1", "J2", "correct", 4),
            row("p2", "J1", "incorrect", 0), row("p2", "J2", None, None),           # NA одного судьи
            row("p3", "J1", "partial", 3, inp="new"), row("p3", "J2", "correct", 5, inp="old"),   # ответ заменён
            row("p4", "J1", "correct", 5, det=True), row("p4", "J2", "correct", 5, det=True)]
    rep = jury_agreement(rows, ["J1", "J2"])["correctness"]
    assert rep["n"] == 1 and rep["n_one_na"] == 1 and rep["n_input_mismatch"] == 1
    assert rep["identical_score_share"] == 0.0 and rep["mean_abs_score_diff"] == 1.0
    assert jury_agreement(rows, ["J1"]) == {"judges": ["J1"]}                    # один судья — согласия нет


def test_current_judgments_uses_run_truncation(workspace):
    """``current_judgments`` строит вход судьи с той же обрезкой ответа, что и прогон (из judge_meta.json)."""
    config = json.loads(workspace.config_path.read_text(encoding="utf-8"))
    workspace.config_path.write_text(json.dumps(config | {"answer_max_chars": 40}), encoding="utf-8")
    workspace.go()
    rows = _rows(workspace.run_dir / "judge.jsonl")
    assert any(r["answer_truncated"] for r in rows)
    assert len(run_judge.current_judgments(workspace.run_dir, GOLDEN_PATH)) == 18


def test_run_selected_judge_systems_and_limit(workspace):
    workspace.go(judges=["J2"], systems=["sumi__*"], limit=2)
    rows = _rows(workspace.run_dir / "judge.jsonl")
    assert {r["judge_id"] for r in rows} == {"J2"} and {r["system_id"] for r in rows} == {"sumi__corpus"}
    assert len(rows) == 2 and not workspace.clients["J1"].calls


def test_run_aborts_on_model_substitution(workspace):
    workspace.clients["J1"].reported = "/models/hf/Qwen3.8-27B-Q6_K.gguf"
    with pytest.raises(unknown_model_error()):
        workspace.go(judges=["J1"])
    block = json.loads((workspace.run_dir / "meta.json").read_text(encoding="utf-8"))["judge"]
    assert block["status"] == "aborted" and "UnknownModelError" in block["invocations"][-1]["abort_reason"]


def test_run_requires_judge_model_in_snapshot(workspace):
    clients = {"J1": FakeClient(J1_MODEL, available=(J1_MODEL,)), "J2": FakeClient(J2_MODEL, available=(J1_MODEL,))}
    with pytest.raises(unknown_model_error(), match=J2_MODEL):
        workspace.go(clients=clients)
    assert not clients["J1"].calls and not (workspace.run_dir / "judge.jsonl").exists()


def test_frozen_prompt_hash(workspace, prompt):
    config = json.loads(workspace.config_path.read_text(encoding="utf-8"))
    workspace.config_path.write_text(json.dumps(config | {"frozen_prompt_sha256": "0" * 64}), encoding="utf-8")
    with pytest.raises(ValueError, match="frozen_prompt_sha256"):
        workspace.go()
    assert not any(c.calls for c in workspace.clients.values())
    workspace.config_path.write_text(json.dumps(config | {"frozen_prompt_sha256": prompt.sha256}), encoding="utf-8")
    workspace.go()
    assert len(_rows(workspace.run_dir / "judge.jsonl")) == 18


def test_dry_run_makes_no_calls(workspace, capsys):
    workspace.go(clients=None, dry_run=True)
    out = capsys.readouterr().out
    assert "пример промпта" in out and "--- начало ответа системы ---" in out
    assert not (workspace.run_dir / "judge.jsonl").exists()


# ---------------------------------------------------------------- общий сервер (server_guard)

GUARD_CFG = {"enabled": True, "idle_minutes": 5, "poll_s": 60, "blackout": [0, 4], "blackout_margin_minutes": 15,
             "check_every": 1000, "max_wait_s": None, "protected_models": ["DeepSeek-R1-Distill-Qwen-32B-Q5_K_M"]}


class FakeGuard:
    """Заглушка ``ServerGuard``: ночное окно — на ``night_at``-й проверке часов, чужая модель — на ``busy_at``-й
    проверке занятости; ``wait_for_window`` запоминает модели (или бросает ``TimeoutError``)."""

    blackout = (0, 4)

    def __init__(self, night_at=None, busy_at=None, timeout=False):
        self.night_at, self.busy_at, self.timeout = night_at, busy_at, timeout
        self.night_checks = self.busy_checks = 0
        self.waits = []

    def near_blackout(self):
        self.night_checks += 1
        return self.night_checks == self.night_at

    def still_ours(self, model):
        self.busy_checks += 1
        return self.busy_checks != self.busy_at

    def wait_for_window(self, model, max_wait_s=None):
        self.waits.append(model)
        if self.timeout:
            raise TimeoutError(f"окно для {model} не наступило за 0 с")
        return 0.0


def _with_guard(workspace, **overrides):
    config = json.loads(workspace.config_path.read_text(encoding="utf-8"))
    config["server_guard"] = GUARD_CFG | overrides
    workspace.config_path.write_text(json.dumps(config, ensure_ascii=False), encoding="utf-8")


def _judge_block(workspace):
    return json.loads((workspace.run_dir / "meta.json").read_text(encoding="utf-8"))["judge"]


def test_make_guard_from_config():
    seen = {}

    def factory(**kwargs):
        seen.update(kwargs)
        return "guard"

    specs = [JudgeSpec("J1", J1_MODEL, "Mistral", 2), JudgeSpec("J2", J2_MODEL, "Cohere", 1)]
    registry = {"models": [{"id": "Qwen3.8-27B"}, {"id": "DeepSeek-R1-Distill-Qwen-32B-Q5_K_M"}, {"id": J1_MODEL}]}
    assert run_judge.make_guard({}, registry, specs, factory=factory) is None
    assert run_judge.make_guard({"server_guard": {"enabled": False}}, registry, specs, factory=factory) is None
    cfg = {"base_url": "http://judge.test/v1", "api_key": "k", "server_guard": GUARD_CFG}
    assert run_judge.make_guard(cfg, registry, specs, factory=factory) == "guard"
    assert seen["our_models"] == sorted([J1_MODEL, J2_MODEL])     # модели реестра и прода — чужие: ими пользуются коллеги
    assert (seen["blackout"], seen["margin_minutes"], seen["idle_minutes"]) == ((0, 4), 15.0, 5.0)
    assert seen["base_url"] == "http://judge.test/v1" and "fetch" not in seen


def test_judges_wait_for_window_and_pause_at_night(workspace):
    _with_guard(workspace)
    guard = FakeGuard(night_at=1)
    workspace.go(guard_factory=lambda **kw: guard)
    assert len(_rows(workspace.run_dir / "judge.jsonl")) == 18                   # все пары оценены
    assert [len(c.calls) for c in workspace.clients.values()] == [5, 5]
    assert guard.waits == [J1_MODEL, J1_MODEL, J2_MODEL]                         # окно до судьи и после паузы
    assert guard.busy_checks == 0                                                # check_every = 1000
    block = _judge_block(workspace)
    counts = block["invocations"][-1]["counts"]
    assert counts["J1"]["pauses"] == 1 and "pauses" not in counts["J2"]
    assert block["status"] == "completed" and block["server_guard"]["blackout_margin_minutes"] == 15


def test_sequential_judges_get_own_guard_each(workspace):
    """Судьи по очереди: «свой» — только текущий судья, предыдущий — льгота на старт (если вызывался)."""
    _with_guard(workspace)
    made = []

    def factory(**kw):
        made.append(kw)
        return FakeGuard()

    workspace.go(guard_factory=factory)
    assert [m["our_models"] for m in made] == [[J1_MODEL], [J2_MODEL]]
    assert made[0]["grace_models"] == {} and list(made[1]["grace_models"]) == [J1_MODEL]


def test_judges_pause_when_server_busy(workspace):
    _with_guard(workspace, check_every=1)
    guard = FakeGuard(busy_at=2)
    workspace.go(guard_factory=lambda **kw: guard)
    assert len(_rows(workspace.run_dir / "judge.jsonl")) == 18
    assert guard.waits.count(J1_MODEL) == 2 and guard.waits[-1] == J2_MODEL
    assert _judge_block(workspace)["invocations"][-1]["counts"]["J1"]["pauses"] == 1


def test_judges_stop_without_window(workspace):
    _with_guard(workspace, max_wait_s=1)
    guard = FakeGuard(timeout=True)
    workspace.go(guard_factory=lambda **kw: guard)
    rows = _rows(workspace.run_dir / "judge.jsonl")
    assert rows and all(r["deterministic"] for r in rows)                        # без окна — только без вызовов
    assert not any(c.calls for c in workspace.clients.values())
    block = _judge_block(workspace)
    assert block["status"] == "incomplete"
    assert block["invocations"][-1]["counts"]["J1"]["no_window"] == 1


def test_reliability_run(workspace):
    workspace.go()
    workspace.go(reliability=True)
    reruns = _rows(workspace.run_dir / "judge_reliability.jsonl")
    # кандидаты — 5 пар, оцениваемых вызовом; доля 0,6 → 3 пары × 2 судьи
    assert len(reruns) == 6 and not any(r["deterministic"] for r in reruns)
    block = json.loads((workspace.run_dir / "meta.json").read_text(encoding="utf-8"))["judge"]
    rel = block["reliability"]
    assert (rel["n_candidates"], rel["n_sample"], rel["fraction"]) == (5, 3, 0.6)
    for jid in ("J1", "J2"):
        rep = rel["by_judge"][jid]
        assert rep["n"] == 3 and rep["n_missing"] == 0 and rep["identical_label_share"] == 1.0
    workspace.go(reliability=True)                                               # дозапуск: ничего нового
    assert len(_rows(workspace.run_dir / "judge_reliability.jsonl")) == 6


def test_reliability_sample_is_deterministic(golden):
    rec = golden["gs-0001"]
    items = [build_item(gen("p-002", f"sys-{k:02d}", f"ответ номер {k}"), rec) for k in range(40)]
    items.append(build_item(gen("p-002", "sys-em", "1 апреля 2023 года"), rec))      # EM — не кандидат
    sample = run_judge.reliability_sample(items, 0.1, 20260917)
    keys = [(it.position_id, it.system_id) for it in sample]
    assert len(sample) == 4 and keys == sorted(keys)
    assert keys == [(it.position_id, it.system_id) for it in run_judge.reliability_sample(items, 0.1, 20260917)]
    assert keys == [(it.position_id, it.system_id) for it in run_judge.reliability_sample(items[::-1], 0.1, 20260917)]
    assert keys != [(it.position_id, it.system_id) for it in run_judge.reliability_sample(items, 0.1, 1)]
    assert ("p-002", "sys-em") not in keys and len(run_judge.reliability_candidates(items)) == 40
    assert len(run_judge.reliability_sample(items[:3], 0.1, 20260917)) == 1      # не меньше одной пары
    assert run_judge.reliability_sample(items, 0.0, 20260917) == []


# ---------------------------------------------------------------- семейства, согласие, агрегация

def test_family_check():
    judges = [JudgeSpec("J1", J1_MODEL, "Mistral"), JudgeSpec("J2", J2_MODEL, "Cohere")]
    report = check_judge_families(judges, REGISTRY, [{"model_id": "Qwen3.8-27B", "family": "Qwen"}])
    assert report["status"] == "ok" and report["evaluated_families"] == ["DeepSeek", "Qwen"]
    evaluated_mistral = {"models": REGISTRY["models"] + [{"id": "Ministral-8B", "family": "Mistral", "status": "new"}]}
    with pytest.raises(JudgeConflictError, match="Mistral"):
        check_judge_families(judges, evaluated_mistral)
    judge_as_candidate = {"models": [dict(m, status="installed") if m["id"] == J2_MODEL else m for m in REGISTRY["models"]]}
    with pytest.raises(JudgeConflictError, match=J2_MODEL):
        check_judge_families(judges, judge_as_candidate)
    with pytest.raises(JudgeConflictError, match="Cohere"):
        check_judge_families(judges, REGISTRY, [{"model_id": "c4ai-command-r", "family": "cohere"}])
    assert check_judge_families(judges, None)["status"] == "skipped"


def test_family_check_blocks_run(workspace):
    _write_jsonl(workspace.run_dir / "generations.jsonl",
                 [gen("p-002", "f_0__mistral", "Ответ", model_id="Ministral-8B", family="Mistral")], mode="a")
    with pytest.raises(JudgeConflictError):
        workspace.go()
    assert not any(c.calls for c in workspace.clients.values())


def test_cohen_kappa():
    assert cohen_kappa([1, 1, 0, 0], [1, 0, 0, 0]) == pytest.approx(0.5)
    assert cohen_kappa(["a", "b"], ["a", "b"]) == pytest.approx(1.0)
    assert cohen_kappa(["a", "a"], ["a", "a"]) is None                      # одна категория: p_e = 1
    assert cohen_kappa([], []) is None and cohen_kappa([1], [1, 0]) is None
    sklearn_metrics = pytest.importorskip("sklearn.metrics")
    a = ["correct", "partial", "incorrect", "correct", "not_attempted", "correct", "incorrect"]
    b = ["correct", "incorrect", "incorrect", "correct", "not_attempted", "partial", "incorrect"]
    assert cohen_kappa(a, b) == pytest.approx(sklearn_metrics.cohen_kappa_score(a, b))


def test_agreement_report():
    first = [{"label": "correct", "score": 5}, {"label": "partial", "score": 3}, {"label": "incorrect", "score": 0},
             {"label": None, "score": None}]
    second = [{"label": "correct", "score": 4}, {"label": "partial", "score": 3}, {"label": "incorrect", "score": 1},
              {"label": "correct", "score": 5}]
    rep = agreement_report(first, second)
    assert rep["n"] == 3 and rep["identical_label_share"] == 1.0 and rep["cohen_kappa"] == pytest.approx(1.0)
    assert rep["identical_score_share"] == pytest.approx(1 / 3) and rep["spearman_r"] == pytest.approx(1.0)


def test_jury_and_scale():
    assert jury_corr({"J1": 5, "J2": 4}) == (pytest.approx(0.9), False)      # среднее без округления
    assert jury_corr({"J1": 3, "J2": None}) == (pytest.approx(0.6), True)     # NA одного судьи — значение другого
    assert jury_corr({"J1": None, "J2": None}) == (None, True)
    assert to_metric(5) == 1.0 and to_metric(0) == 0.0 and to_metric(6) is None and to_metric(None) is None
    assert [label_value(x) for x in ("correct", "partial", "incorrect", "not_attempted", "answered", None)] == \
        [1.0, 0.5, 0.0, 0.0, None, None]


def test_load_generations_keeps_latest(tmp_path):
    _write_jsonl(tmp_path / "generations.jsonl", [gen("p-1", "a", "старый"), gen("p-2", "a", "x"), gen("p-1", "a", "новый")])
    recs = run_judge.load_generations(tmp_path)
    assert [(r["position_id"], r["answer_text"]) for r in recs] == [("p-1", "новый"), ("p-2", "x")]


def test_cli_parser():
    args = run_judge.build_parser().parse_args(
        ["--run-id", "X", "--judges", "J1", "J2", "--split", "test", "--systems", "f_0__*", "sumi__corpus",
         "--limit", "4", "--reliability"])
    assert (args.run_id, args.judges, args.split, args.systems, args.limit, args.reliability) == \
        ("X", ["J1", "J2"], "test", ["f_0__*", "sumi__corpus"], 4, True)
    assert args.parallel_judges is None and not args.dry_run
    assert run_judge.build_parser().parse_args(["--run-id", "X", "--config", "e.yaml", "--judge-config", "j.yaml",
                                                "--resume"]).judge_config == "j.yaml"


def test_judge_specs_per_judge_settings():
    from code.eval.judge import judge_specs

    cfg = {"timeout_s": 240, "judges": [{"id": "J1", "model": J1_MODEL, "concurrency": 4, "timeout_s": 90},
                                        {"id": "J2", "model": J2_MODEL}]}
    j1, j2 = judge_specs(cfg, REGISTRY)
    assert (j1.concurrency, j1.timeout_s, j2.concurrency, j2.timeout_s) == (4, 90.0, 1, None)
    assert j1.family == "Mistral" and j2.family == "Cohere"                  # семейство из реестра
    assert j1.path_regex and j2.path_regex
    assert Judge(j1, load_prompt(PROMPT_PATH), cfg).timeout_s == 90.0
    assert Judge(j2, load_prompt(PROMPT_PATH), cfg).timeout_s == 240.0
    with pytest.raises(ValueError):
        judge_specs({"judges": [{"id": "J1", "model": "a"}, {"id": "J1", "model": "b"}]})


def test_repository_judge_config(prompt):
    from code import load_config

    cfg = load_config(REPO_ROOT / "code/configs/judge.yaml")
    assert cfg["prompt_version"] == "judge-v2" and (REPO_ROOT / cfg["prompt_file"]).resolve() == PROMPT_PATH.resolve()
    assert [(j["id"], j["model"]) for j in cfg["judges"]] == [("J1", J1_MODEL), ("J2", J2_MODEL)]
    assert (cfg["temperature"], cfg["seed"], cfg["max_tokens"], cfg["max_retries"]) == (0.0, 20260917, 400, 3)
    assert cfg["reliability"] == {"fraction": 0.1, "seed": 20260917}
