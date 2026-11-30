"""Полный прогон: позиции и G_h, реестр моделей, клиент открытых моделей, раннер (заглушки вместо сети)."""

import json
import sys
import types
from pathlib import Path

import httpx
import pytest
import yaml

from code import REPO_ROOT
from code.eval import positions as pos
from code.eval import run_generation as rg
from code.systems import openai_compat as oc
from code.systems.base import RetryableSystemError, SystemOutput, UnknownModelError
from code.systems.openai_compat import (OpenAICompatSystem, classify_output, cut_role_glue, extract_answer,
                                        model_matches, strip_reasoning)

# ------------------------------------------------------------------ позиции и G_h


def test_largest_remainder_and_interleave():
    counts = {"how_many": 37, "who": 32, "where": 30, "what": 30, "when": 29, "list": 29, "which": 24, "yes_no": 24}
    alloc = pos.largest_remainder(counts, 100)
    assert alloc == {"how_many": 16, "who": 14, "where": 13, "what": 13, "when": 12, "list": 12, "which": 10,
                     "yes_no": 10}
    assert pos.largest_remainder(alloc, 60) == {"how_many": 10, "who": 8, "where": 8, "what": 8, "when": 7,
                                                "list": 7, "which": 6, "yes_no": 6}
    # равные остатки: большая страта, затем имя
    assert pos.largest_remainder({"small": 1, "big": 3}, 2) == {"small": 0, "big": 2}
    assert pos.largest_remainder({"b": 1, "a": 1, "c": 2}, 2) == {"a": 1, "b": 0, "c": 1}
    assert pos.largest_remainder({"b": 1, "a": 1}, 1) == {"a": 1, "b": 0}
    with pytest.raises(ValueError):
        pos.largest_remainder({"a": 1}, 2)
    merged = pos.interleave({"A": list(range(6)), "U": ["u1", "u2"]})
    assert merged.count("u1") == 1 and len(merged) == 8
    assert [i for i, x in enumerate(merged) if isinstance(x, str)] == [2, 6]


@pytest.fixture(scope="module")
def built_positions():
    return pos.build_positions(pos.load_records(REPO_ROOT / pos.GOLDEN_SET))


def test_positions_deterministic_and_proportional(built_positions):
    rows = built_positions
    assert rows == pos.build_positions(pos.load_records(REPO_ROOT / pos.GOLDEN_SET))
    assert len(rows) == 286 and [r["order"] for r in rows] == list(range(1, 287))
    assert set(rows[0]) == set(pos.POSITION_FIELDS)
    gh = [r for r in rows if r["gh"]]
    assert len(gh) == 100 and all(r["split"] == "test" and r["role"] == "answerable" for r in gh)
    pool = {}
    for r in rows:
        if r["split"] == "test" and r["role"] == "answerable":
            pool[r["question_type"]] = pool.get(r["question_type"], 0) + 1
    assert sum(pool.values()) == 235
    alloc = pos.largest_remainder(pool, 100)
    by_type = {t: sum(1 for r in gh if r["question_type"] == t) for t in pool}
    assert by_type == alloc
    wave1 = {t: sum(1 for r in gh if r["question_type"] == t and r["gh_wave"] == 1) for t in pool}
    assert wave1 == pos.largest_remainder(alloc, 60) and sum(wave1.values()) == 60
    # порядок: волна 1, волна 2, остальное test, затем dev
    assert [r["gh_wave"] for r in rows[:100]] == [1] * 60 + [2] * 40
    rest = rows[100:]
    assert all(r["gh_wave"] is None and not r["gh"] for r in rest)
    splits = [r["split"] for r in rest]
    assert splits == ["test"] * splits.count("test") + ["dev"] * splits.count("dev") and splits.count("dev") == 30
    # роли в test-остатке перемешаны равномерно: любой префикс близок к доле G⊥
    test_rest = [r for r in rest if r["split"] == "test"]
    n_u = sum(r["role"] == "unanswerable" for r in test_rest)
    assert n_u == 21
    seen = 0
    for i, r in enumerate(test_rest, start=1):
        seen += r["role"] == "unanswerable"
        assert abs(seen - i * n_u / len(test_rest)) <= 1
    # типы внутри волны 1 перемешаны: первые 8 позиций — 8 разных типов
    assert len({r["question_type"] for r in rows[:8]}) == 8


def test_committed_positions_files_match_builder(built_positions):
    full = REPO_ROOT / pos.POSITIONS_OUT
    gh = REPO_ROOT / pos.GH_OUT
    if not full.exists():
        pytest.skip("results/subsets/full-v1.0.jsonl ещё не построен")
    assert full.read_text(encoding="utf-8") == pos._jsonl_text(built_positions)
    assert gh.read_text(encoding="utf-8") == pos._jsonl_text(pos.gh_rows(built_positions))
    assert [json.loads(line)["gh_wave"] for line in gh.read_text(encoding="utf-8").splitlines()][:61][-2:] == [1, 2]


def test_write_if_changed_refuses_silent_overwrite(tmp_path):
    path = tmp_path / "x.jsonl"
    pos.write_if_changed(path, [{"a": 1}])
    pos.write_if_changed(path, [{"a": 1}])            # то же содержимое — без ошибки
    with pytest.raises(FileExistsError):
        pos.write_if_changed(path, [{"a": 2}])
    pos.write_if_changed(path, [{"a": 2}], force=True)
    assert json.loads(path.read_text(encoding="utf-8")) == {"a": 2}


# ------------------------------------------------------------------ извлечение ответа, сбои, модель


def test_extract_answer_cases():
    glm = ("<think>Документы подтверждают взрыв.</think><answer>Да, взорвалась. [170246989]</answer> "
           "(Note: …) </think> Wait <answer>мусор")
    assert extract_answer(glm) == "Да, взорвалась. [170246989]"
    # стоп-строка </answer> срезала закрывающий тег
    assert extract_answer("<think>r</think><answer>3.1% [159311803]") == "3.1% [159311803]"
    assert extract_answer("рассуждение</think>\n\nТокио.") == "Токио."
    assert extract_answer("<think>оборвалось на max_tokens") == ""
    boxed = "<answer>Токио<|end_of_box|></answer>"
    assert extract_answer(boxed) == strip_reasoning(boxed) == "Токио"
    assert extract_answer("", "длинное рассуждение <answer>Пекин</answer>") == "Пекин"
    assert extract_answer("", "только рассуждение") == ""
    assert extract_answer("<|channel>thought\n<channel|>Токио") == "Токио"     # пустой блок мысли Gemma


def test_classify_failures_and_role_glue():
    assert classify_output("", "рассуждение", "length")["failure"] == "length_no_answer"
    assert classify_output("<think>не успела", None, "length")["failure"] == "length_no_answer"
    assert classify_output("   ", None, "stop")["failure"] == "empty"
    harmony = "<|channel|>analysis<|message|>думаю<|end|><|start|>assistant<|channel|>final<|message|>Токио"
    assert classify_output(harmony, None, "stop")["failure"] == "format_error"
    assert classify_output("<|channel>thought\nдумаю", None, "stop")["failure"] == "empty"
    glued = "Я не знаю.userВопрос: Какое событие?availableassistant14 мая 2023 года …"
    assert classify_output(glued, None, "length")["failure"] == "format_error"        # без защиты — сбой
    guarded = classify_output(glued, None, "length", role_glue_guard=True)
    assert guarded["failure"] is None and guarded["answer_text"] == "Я не знаю." and guarded["role_glue_cut"]
    assert guarded["truncated"]
    assert classify_output("userВопрос: что-то", None, "length", role_glue_guard=True)["failure"] == "format_error"
    long = classify_output("Длинный ответ без конца", None, "length")
    assert long["failure"] is None and long["truncated"]
    assert cut_role_glue("Ответ [123]") == ("Ответ [123]", False)
    assert cut_role_glue("Ответ.assistant[1]") == ("Ответ.", True)


def test_model_matches_positive_and_negative():
    assert model_matches("/models/hf/Qwen3.8-27B-Q6_K.gguf", "Qwen3.8-27B")
    assert model_matches("/models/hf/YandexGPT-5-Lite-8B-instruct.Q8_0.gguf", "YandexGPT-5-Lite-8B-instruct.Q8_0")
    assert model_matches("/models/hf/YandexGPT-5-Lite-8B-instruct.Q8_0.gguf", "YandexGPT-5-Lite-8B-instruct")
    assert model_matches("/models/hf/gpt-oss-20b-mxfp4.gguf", "gpt-oss-20b-MXFP4")
    assert model_matches("/models/hf/gpt-oss-20b-MXFP4.gguf", "gpt-oss-20b")
    assert model_matches("/models/hf/gpt-oss-120b-mxfp4-00001-of-00003.gguf", "gpt-oss-120b-MXFP4")
    assert model_matches("/models/hf/Qwen-AgentWorld-35B-A3B-UD-Q4_K_XL.gguf", "Qwen-AgentWorld-35B-A3B")
    assert model_matches("/srv/w/q38.gguf", "Qwen3.8-27B", r"(?:^|/)q38\.gguf$")
    assert not model_matches("/srv/w/q38.gguf", "Qwen3.8-27B")
    assert not model_matches("/models/hf/gpt-oss-20b-mxfp4.gguf", "gpt-oss-120b-MXFP4")
    assert not model_matches("/models/hf/Qwen3.8-27B-TurboFCFusion-Q6_K.gguf", "Qwen3.8-27B")
    assert not model_matches("/models/hf/Qwen3.5-9B-Q4_K_M.gguf", "Qwen3.5-9B-Q8_0")
    assert not model_matches("/models/hf/Hy-MT2-30B-A3B-Q4_K_M.gguf", "Qwen3.8-27B")
    assert not model_matches("/models/hf/DeepSeek-R1-0528-Qwen3-8B-Q8_0.gguf", "DeepSeek-R1-Distill-Qwen-32B-Q5_K_M")
    assert not model_matches(None, "Qwen3.8-27B")


def test_model_matches_never_accepts_finetune_or_other_quantization():
    # суффикс после квантования — другая модель (дообучение), а не квантование
    assert not model_matches("/models/hf/Qwen3.8-27B-Q6_K_abliterated.gguf", "Qwen3.8-27B")
    assert not model_matches("/models/hf/Qwen3.8-27B-Q6_Kx.gguf", "Qwen3.8-27B")
    assert not model_matches("/models/hf/gemma-4-12b-it-IQ4_XS_uncensored.gguf", "gemma-4-12b-it")
    for quant in ("IQ4_XS", "IQ2_XXS", "UD-Q4_K_XL", "UD-IQ1_S", "Q4_0_4_4", "Q6_K_L", "TQ1_0", "MXFP4_MOE", "BF16"):
        assert model_matches(f"/models/hf/M-7B-{quant}.gguf", "M-7B"), quant
    # реестр закрепляет файл весов: другое квантование той же модели — подмена
    registry = rg.load_registry()
    qwen, agent = registry["Qwen3.8-27B"], registry["Qwen-AgentWorld-35B-A3B"]
    assert model_matches("/models/hf/Qwen3.8-27B-Q6_K.gguf", "Qwen3.8-27B", qwen["path_regex"])
    assert not model_matches("/models/hf/Qwen3.8-27B-Q4_K_M.gguf", "Qwen3.8-27B", qwen["path_regex"])
    assert not model_matches("/models/hf/Qwen3.8-27B.gguf", "Qwen3.8-27B", qwen["path_regex"])
    assert not model_matches("/models/hf/Qwen-AgentWorld-35B-A3B-Q8_0.gguf", "Qwen-AgentWorld-35B-A3B",
                             agent["path_regex"])
    # регистр имени файла не меняет модель; идентификатор llama-swap в ответе принимается как есть
    giga = registry["GigaChat3.1-10B-A1.8B-bf16"]
    assert model_matches("/models/hf/GigaChat3.1-10B-A1.8B-BF16.gguf", "GigaChat3.1-10B-A1.8B-bf16", giga["path_regex"])
    assert not model_matches("/models/hf/GigaChat3.1-10B-A1.8B-q8_0.gguf", "GigaChat3.1-10B-A1.8B-bf16",
                             giga["path_regex"])
    assert model_matches("Qwen3.8-27B", "Qwen3.8-27B", qwen["path_regex"])
    # часть разбитого файла весов — тот же файл; часть другого квантования — нет
    glm = registry["GLM-4.7-Flash-UD-Q5_K_XL"]
    assert model_matches("/models/hf/GLM-4.7-Flash-UD-Q5_K_XL-00001-of-00002.gguf", "GLM-4.7-Flash-UD-Q5_K_XL",
                         glm["path_regex"])
    assert not model_matches("/models/hf/GLM-4.7-Flash-Q6_K-00001-of-00002.gguf", "GLM-4.7-Flash-UD-Q5_K_XL",
                             glm["path_regex"])


def test_role_glue_guard_cuts_all_observed_variants():
    """Варианты склейки из прогона 12.11 (GigaChat-20B), которые прежнее выражение пропускало."""
    cases = {
        "Ван И первым посетил Самоа в мае 2022 года.available": "Ван И первым посетил Самоа в мае 2022 года.",
        "Суд приостановил закон 26 мая 2022 года.availableassistant14 мая 2023 года": (
            "Суд приостановил закон 26 мая 2022 года."),
        "Ракета взорвалась. [170246989].[userЯ не знаю. [170246989": "Ракета взорвалась. [170246989].",
        "Да.user Я не знаю.": "Да.",
        "www.rfi.fruserЯ не знаю.": "www.rfi.fr",
        "Презентация прошла 14 июля 2023 года.available\nuserВопрос: Какое событие?": (
            "Презентация прошла 14 июля 2023 года."),
    }
    for text, expected in cases.items():
        out = classify_output(text, None, "length", role_glue_guard=True)
        assert out["answer_text"] == expected and out["role_glue_cut"] and out["failure"] is None, text
    # обычный русский ответ с английским словом не режется; без защиты признак сбоя прежний (узкий)
    assert cut_role_glue("Интерфейс стал user-friendly, сообщает агентство.") == (
        "Интерфейс стал user-friendly, сообщает агентство.", False)
    assert classify_output("Билеты available онлайн", None, "stop")["failure"] is None
    assert classify_output("Ответ.userВопрос: ещё?", None, "stop")["failure"] == "format_error"


# ------------------------------------------------------------------ заглушки клиента OpenAI


class FakeResponse:
    def __init__(self, model, content, reasoning=None, finish="stop"):
        self.model = model
        self._payload = {"model": model, "system_fingerprint": None, "timings": None,
                         "usage": {"prompt_tokens": 11, "completion_tokens": 7},
                         "choices": [{"finish_reason": finish,
                                      "message": {"content": content, "reasoning_content": reasoning}}]}

    def model_dump(self):
        return json.loads(json.dumps(self._payload))


class FakeClient:
    """``chat.completions.create(**kwargs)`` → ``script(kwargs)``; вызовы сохраняются в ``calls``."""

    def __init__(self, script):
        self.calls = []
        outer = self

        class Completions:
            def create(self, **kwargs):
                outer.calls.append(kwargs)
                return script(kwargs)

        self.chat = types.SimpleNamespace(completions=Completions())


def _request():
    return httpx.Request("POST", "http://fake/v1/chat/completions")


def timeout_error():
    import openai

    return openai.APITimeoutError(request=_request())


def connection_error():
    import openai

    return openai.APIConnectionError(request=_request())


def status_error(code):
    import openai

    return openai.InternalServerError("boom", response=httpx.Response(code, request=_request()), body=None)


PROMPT = {"system": "Отвечай кратко. Если ответа нет — «Я не знаю.»", "user": "Вопрос: {question}"}


def make_system(script, **config):
    base = {"system_id": "f_0__m", "model_id": "M-7B", "retriever": "none", "temperature": 0.0, "seed": 20260917,
            "max_tokens": 64, "prompt_version": "v", "prompt": PROMPT, "max_retries": 0}
    system = OpenAICompatSystem(base | config)
    system._client = FakeClient(script)
    return system


def test_request_kwargs_overrides_and_merge_system():
    reply = lambda kw: FakeResponse("/models/hf/M-7B-Q8_0.gguf", "Токио")  # noqa: E731
    system = make_system(reply, max_tokens=8192, stop=["</answer>"],
                         extra_body={"chat_template_kwargs": {"enable_thinking": True}})
    out = system.answer("Столица Японии?")
    call = system._client.calls[0]
    assert call["max_tokens"] == 8192 and call["stop"] == ["</answer>"] and call["seed"] == 20260917
    assert call["extra_body"] == {"chat_template_kwargs": {"enable_thinking": True}} and call["temperature"] == 0.0
    assert [m["role"] for m in call["messages"]] == ["system", "user"]
    assert out.answer == "Токио" and out.raw["failure"] is None and out.raw["request_params"]["max_tokens"] == 8192
    merged = make_system(reply, merge_system=True)
    merged.answer("Столица Японии?")
    messages = merged._client.calls[0]["messages"]
    assert len(messages) == 1 and messages[0]["role"] == "user"
    assert messages[0]["content"].startswith(PROMPT["system"]) and messages[0]["content"].endswith("Столица Японии?")
    plain = make_system(reply)
    plain.answer("?")
    assert "stop" not in plain._client.calls[0] and "extra_body" not in plain._client.calls[0]


def test_answer_failures_refusals_and_model_check():
    def script(kw):
        q = kw["messages"][-1]["content"]
        if "отказ" in q:
            return FakeResponse("/models/hf/M-7B-Q8_0.gguf", "Я не знаю.")
        if "обрыв" in q:
            return FakeResponse("/models/hf/M-7B-Q8_0.gguf", "", reasoning="думаю…", finish="length")
        if "склейка" in q:
            return FakeResponse("/models/hf/M-7B-Q8_0.gguf", "Да.userВопрос: ещё?", finish="length")
        return FakeResponse("/models/hf/Other-9B-Q8_0.gguf", "Ответ")

    system = make_system(script)
    refusal = system.answer("отказ")
    assert refusal.answer is None and refusal.raw["failure"] is None
    cut = system.answer("обрыв")
    assert cut.answer is None and cut.raw["failure"] == "length_no_answer" and cut.raw["reasoning_content"] == "думаю…"
    assert system.answer("склейка").raw["failure"] == "format_error"
    assert make_system(script, role_glue_guard=True).answer("склейка").answer == "Да."
    with pytest.raises(UnknownModelError):
        system.answer("подмена")


def test_timeout_retried_once_and_5xx_backoff(monkeypatch):
    sleeps = []
    monkeypatch.setattr(oc.time, "sleep", lambda s: sleeps.append(s))

    def always_timeout(kw):
        raise timeout_error()

    system = make_system(always_timeout, max_retries=3)
    with pytest.raises(Exception) as err:
        system.answer("?")
    assert "Timeout" in type(err.value).__name__ and len(system._client.calls) == 2 and sleeps == []

    state = {"n": 0}

    def flaky(kw):
        state["n"] += 1
        if state["n"] < 3:
            raise status_error(503)
        return FakeResponse("/models/hf/M-7B-Q8_0.gguf", "Ответ")

    system = make_system(flaky, max_retries=3)
    assert system.answer("?").answer == "Ответ" and sleeps == [5, 15]


# ------------------------------------------------------------------ реестр моделей и параметры генерации


def test_registry_overrides_match_plan():
    registry = rg.load_registry()
    run_cfg = yaml.safe_load((REPO_ROOT / "code/configs/run_full.yaml").read_text(encoding="utf-8"))
    models = run_cfg["models"]
    assert len(models) == 15 and models[0] == "DeepSeek-R1-Distill-Qwen-32B-Q5_K_M"
    assert [m for m, e in registry.items() if e["status"] == "judge"] == [
        "Mistral-Small-3.2-24B-Instruct-2506-UD-Q6_K_XL", "aya-expanse-32b-q5_k_m"]
    assert {e.get("judge_id") for e in registry.values() if e["status"] == "judge"} == {"J1", "J2"}
    for model_id in models:
        e = registry[model_id]
        ov = e["overrides"]
        assert e["status"] in ("installed", "new")
        if e["thinking"] in ("hybrid", "always"):
            assert ov["max_tokens"] == 8192
            assert ov["timeout_s"] == 600
        else:
            assert (ov["max_tokens"], ov["timeout_s"]) == (1024, 240)
        if e["thinking"] == "hybrid":
            assert ov["extra_body"] == {"chat_template_kwargs": {"enable_thinking": True}}
        if e["backbone"] == "Gemma":  # шаблон сервера включает рассуждение по умолчанию — выключено явно
            assert ov["extra_body"] == {"chat_template_kwargs": {"enable_thinking": False}}
        expected_conc = {"GLM-4.7-Flash-UD-Q5_K_XL": 1, "T-pro-it-2.1-Q5_K_M": 1}.get(model_id, 4)
        assert ov["concurrency"] == expected_conc
        assert model_matches(f"/models/hf/{e['gguf']['file']}", model_id, e["path_regex"])
        assert not model_matches("/models/hf/Something-Else-Q8_0.gguf", model_id, e["path_regex"])
    hybrid = {m for m in models if registry[m]["thinking"] == "hybrid"}
    assert hybrid == {"Qwen3.8-27B", "Qwen3.6-27B-Q6_K", "Qwen3.5-9B-BF16", "GLM-4.7-Flash-UD-Q5_K_XL",
                      "GLM-4.6V-Flash-BF16"}
    assert not any("gpt-oss" in m for m in registry)  # исключены решением автора (ADR-033a)
    assert registry["GLM-4.1V-9B-Thinking-BF16"]["overrides"]["stop"] == ["</answer>"]
    assert registry["YandexGPT-5-Lite-8B-instruct.f16"]["overrides"]["merge_system"] is True
    assert [m for m, e in registry.items() if (e.get("overrides") or {}).get("role_glue_guard")] == [
        "GigaChat-20B-A3B-instruct-v1.5-q8_0"]
    assert registry["aya-expanse-32b-q5_k_m"]["overrides"]["concurrency"] == 1


def sumi_private_available() -> bool:
    """Клиент и конфигурация Sumi — закрытые файлы автора (ADR-036); в открытом репозитории их нет."""
    import importlib.util

    return (REPO_ROOT / "code/configs/systems/sumi.yaml").exists() and \
        importlib.util.find_spec("code.systems.prod_api") is not None


def test_gen_params_hash_stability():
    registry = rg.load_registry()
    run_cfg = yaml.safe_load((REPO_ROOT / "code/configs/run_full.yaml").read_text(encoding="utf-8"))
    prompts = yaml.safe_load((REPO_ROOT / run_cfg["generation"]["prompts"]).read_text(encoding="utf-8"))
    entry = registry["Qwen3.8-27B"]
    caches = {"with_retrieval": ["a" * 64, "b" * 64]}
    config = rg.full_system_config(run_cfg, entry, "with_retrieval", prompts, caches)
    assert config["system_id"] == "f_rho__qwen3.8-27b" and config["retriever"] == "cached_prod"
    sha = rg.gen_params_sha256(config)
    assert sha == rg.gen_params_sha256(dict(reversed(list(config.items()))))
    assert sha == rg.gen_params_sha256(config | {"timeout_s": 1, "concurrency": 9, "base_url": "x", "api_key": "y"})
    assert sha != rg.gen_params_sha256(config | {"max_tokens": 4096})
    assert sha != rg.gen_params_sha256(config | {"stop": ["</answer>"]})
    assert sha != rg.gen_params_sha256(config | {"prompt_sha256": "0" * 64})
    assert sha != rg.gen_params_sha256(config | {"cache_sha256": ["c" * 64]})
    oracle = rg.full_system_config(run_cfg, entry, "oracle", prompts, {"oracle": ["d" * 64]})
    assert oracle["system_id"] == "f_star__qwen3.8-27b" and oracle["prompt_version"] == config["prompt_version"]
    closed = rg.full_system_config(run_cfg, entry, "closed_book", prompts, caches)
    assert closed["system_id"] == "f_0__qwen3.8-27b" and rg.gen_params(closed)["cache_sha256"] is None
    yandex = rg.full_system_config(run_cfg, registry["YandexGPT-5-Lite-8B-instruct.f16"], "closed_book", prompts)
    assert yandex["merge_system"] and yandex["max_tokens"] == 1024 and yandex["concurrency"] == 4
    if not sumi_private_available():
        return
    sumi = rg.sumi_system_configs(run_cfg)
    assert [c["system_id"] for c in sumi] == ["sumi__corpus", "sumi__web"]
    assert [c["deep_search"] for c in sumi] == [False, True]
    assert sumi[0]["k"] == 8 and sumi[0]["m"] == 3 and sumi[0]["treshold"] == 0.5 and sumi[0]["tokens"] == 2048
    assert rg.gen_params_sha256(sumi[0]) != rg.gen_params_sha256(sumi[1])


def test_circuit_breaker_rules():
    cb = rg.CircuitBreaker()
    for _ in range(4):
        cb.record("length_no_answer")
    assert not cb.tripped
    cb.record("format_error")
    assert cb.tripped and cb.kind == "failures"
    late = rg.CircuitBreaker()
    for _ in range(40):
        late.record(None)
    for _ in range(10):
        late.record("length_no_answer")                 # после первых 40 ответов не считается
    assert not late.tripped
    errors = rg.CircuitBreaker()
    for _ in range(4):
        errors.error()
    errors.record(None)                                  # ответ сбрасывает счётчик подряд
    for _ in range(4):
        errors.error()
    assert not errors.tripped
    errors.error()
    assert errors.tripped and errors.kind == "request_errors"
    off = rg.CircuitBreaker(enabled=False)
    for _ in range(10):
        off.error()
    assert not off.tripped


def test_circuit_breaker_counts_truncation_and_role_glue_as_in_adr():
    """ADR-033a, п. 4 и план, §2: блок прерывается, если больше 10 % первых 40 ответов обрезаны (с ответом или без)
    или содержат служебные теги / склеенные реплики; пустой ответ без обрыва в правило не входит."""
    cfg = yaml.safe_load((REPO_ROOT / "code/configs/run_full.yaml").read_text(encoding="utf-8"))["circuit_breaker"]
    assert set(cfg["failures"]) == {"length_no_answer", "truncated", "format_error", "role_glue"}
    truncated = rg.CircuitBreaker(failures=cfg["failures"])
    for _ in range(4):
        truncated.record(None, ("truncated",))
    assert not truncated.tripped
    truncated.record(None, ("truncated",))
    assert truncated.tripped and "truncated" in truncated.reason
    glue = rg.CircuitBreaker(failures=cfg["failures"])
    for _ in range(5):
        glue.record(None, ("role_glue",))
    assert glue.tripped
    both = rg.CircuitBreaker(failures=cfg["failures"])
    for _ in range(4):
        both.record("format_error", ("truncated",))           # одна запись — одно попадание
    assert not both.tripped and both.n_bad == 4
    empty = rg.CircuitBreaker(failures=cfg["failures"])
    for _ in range(10):
        empty.record("empty")
    assert not empty.tripped
    assert rg.breaker_events({"raw": {"truncated": True, "role_glue_cut": True}}) == ("truncated", "role_glue")
    assert rg.breaker_events({"raw": {"truncated": False}}) == () and rg.breaker_events({}) == ()


# ------------------------------------------------------------------ раннер полного прогона на заглушках

POSITIONS = [
    {"position_id": "p-001", "id": "gs-0001", "split": "test", "role": "answerable", "question_type": "who",
     "region": "КНР", "gh": True, "gh_wave": 1, "order": 1},
    {"position_id": "p-002", "id": "gs-0002", "split": "test", "role": "answerable", "question_type": "when",
     "region": "КНР", "gh": True, "gh_wave": 2, "order": 2},
    {"position_id": "p-003", "id": "gs-0003", "split": "test", "role": "unanswerable", "question_type": "what",
     "region": "Тайвань", "gh": False, "gh_wave": None, "order": 3},
    {"position_id": "p-004", "id": "gs-0004", "split": "test", "role": "answerable", "question_type": "where",
     "region": "Гонконг", "gh": False, "gh_wave": None, "order": 4},
    {"position_id": "p-005", "id": "gs-0005", "split": "dev", "role": "answerable", "question_type": "who",
     "region": "Сингапур", "gh": False, "gh_wave": None, "order": 5},
    {"position_id": "p-006", "id": "gs-0006", "split": "dev", "role": "unanswerable", "question_type": "list",
     "region": "Сингапур", "gh": False, "gh_wave": None, "order": 6},
]
TEST_PROMPTS = {
    "cb-v1": {"system": "Отвечай кратко.", "user": "Вопрос: {question}"},
    "wr-v1": {"system": "Отвечай по документам.", "user": "Документы:\n{documents}\nВопрос: {question}",
              "document_template": "[{webpage_id}] {published_at}, {source}\n{text}"},
}


def _topk_row(pid, ids):
    return {"position_id": pid, "results": [{"rank": i + 1, "webpage_id": w, "score": 0.5, "snippet_zh": f"文本{w}",
                                             "published_at": "2023-04-01", "source": "src"} for i, w in enumerate(ids)]}


def _write_jsonl(path, rows):
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


@pytest.fixture
def env(tmp_path):
    """Файлы прогона во временном каталоге: позиции, промпты, кэши, реестр из двух моделей и судьи, конфигурация."""
    rows = [r | {"question_ru": f"Вопрос {r['position_id']}?"} for r in POSITIONS]
    _write_jsonl(tmp_path / "positions.jsonl", rows)
    (tmp_path / "prompts.yaml").write_text(yaml.safe_dump(TEST_PROMPTS, allow_unicode=True), encoding="utf-8")
    _write_jsonl(tmp_path / "top20.jsonl", [_topk_row(r["position_id"], [1000 + i, 2000 + i, 3000 + i])
                                             for i, r in enumerate(POSITIONS)])
    _write_jsonl(tmp_path / "oracle.jsonl", [_topk_row(r["position_id"], [9000 + i]) for i, r in enumerate(POSITIONS)
                                              if r["role"] == "answerable" and r["position_id"] != "p-004"])
    (tmp_path / "golden.jsonl").write_text("{}\n", encoding="utf-8")
    registry = {"models": [
        {"id": "Alpha-7B-Q8_0", "display": "Alpha-7B", "family": "A", "quantization": "Q8_0", "status": "new",
         "thinking": "none", "path_regex": None, "overrides": {"max_tokens": 1024, "timeout_s": 240, "concurrency": 2}},
        {"id": "Beta-9B", "display": "Beta-9B", "family": "B", "quantization": "Q6_K", "status": "installed",
         "thinking": "hybrid", "overrides": {"max_tokens": 8192, "timeout_s": 600, "concurrency": 1,
                                             "stop": ["</answer>"],
                                             "extra_body": {"chat_template_kwargs": {"enable_thinking": True}}}},
        {"id": "Judge-24B", "display": "J", "family": "J", "status": "judge", "thinking": "none", "overrides": {}},
    ]}
    (tmp_path / "models.yaml").write_text(yaml.safe_dump(registry, allow_unicode=True), encoding="utf-8")
    (tmp_path / "sumi_prompt.txt").write_text("Ты — аналитик.", encoding="utf-8")
    cfg = {
        "positions": str(tmp_path / "positions.jsonl"),
        "reference": {"golden_set": str(tmp_path / "golden.jsonl")},
        "registry": str(tmp_path / "models.yaml"),
        "split": "all",
        "provider": {"base_url": "http://fake/v1", "api_key": "k", "timeout_s": 240, "max_retries": 0,
                     "timeout_retries": 1, "concurrency": 4, "snapshot_props": True},
        "models": ["Alpha-7B-Q8_0", "Beta-9B"],
        "default_modes": ["closed_book", "with_retrieval"],
        "modes": {
            "closed_book": {"prompt_version": "cb-v1"},
            "with_retrieval": {"prompt_version": "wr-v1", "k": 2, "doc_max_chars": 100,
                               "retriever_cache": [str(tmp_path / "top20.jsonl")]},
            "oracle": {"prompt_version": "wr-v1", "k": 5, "doc_max_chars": 100,
                       "retriever_cache": [str(tmp_path / "oracle.jsonl")], "roles": ["answerable"],
                       "require_full_coverage": False, "models": ["Beta-9B"]},
        },
        "generation": {"temperature": 0.0, "seed": 20260917, "max_tokens": 1024,
                       "prompts": str(tmp_path / "prompts.yaml")},
        "circuit_breaker": {"window": 40, "max_rate": 0.10, "failures": ["length_no_answer", "format_error"],
                            "max_consecutive_errors": 5},
        "server_guard": {"enabled": False},
        "sumi": {"base_url": "https://sumi.example/api", "split": "test", "concurrency": 2, "timeout_s": 600,
                 "request": {"k": 8, "m": 3, "treshold": 0.5, "num_docs": 5, "tokens": 1200, "temp": 0.0,
                             "model": "DeepSeek-R1-Distill-Qwen-32B-Q5_K_M"},
                 "expected_default": "DeepSeek-R1-Distill-Qwen-32B-Q5_K_M",
                 "system_prompt_path": str(tmp_path / "sumi_prompt.txt"), "prompt_version": "sumi_ui-v1",
                 "family": "Sumi",
                 "systems": [{"system_id": "sumi__corpus", "deep_search": False, "mode": "corpus",
                              "display": "Sumi без поиска"},
                             {"system_id": "sumi__web", "deep_search": True, "mode": "web",
                              "display": "Sumi с поиском"}]},
    }
    return types.SimpleNamespace(root=tmp_path, cfg=cfg, runs=tmp_path / "runs")


def good_reply(kw):
    """Ответ модели: путь весов по имени модели, текст — эхо позиции и первого показанного документа."""
    text = kw["messages"][-1]["content"]
    pid = text.split("Вопрос ")[-1].rstrip("?")
    shown = text.split("[", 1)[1].split("]", 1)[0] if "[" in text else None
    answer = f"Ответ {pid}" + (f" [{shown}]" if shown else "")
    return FakeResponse(f"/models/hf/{kw['model']}.gguf", answer)


class Harness:
    """Зависимости ``RunDeps``: заглушки /v1/models, git, клиента и /props; счётчики вызовов."""

    def __init__(self, script=good_reply, ids=("Alpha-7B-Q8_0", "Beta-9B"), dirty=()):
        self.script = script
        self.ids = list(ids)
        self.dirty = list(dirty)
        self.clients = {}
        self.snapshots = 0

    def deps(self, **extra):
        def snapshot(base_url, api_key):
            self.snapshots += 1
            return {"taken_at": "t", "ids": self.ids, "data": []}

        def factory(config, cache):
            system = OpenAICompatSystem(config, cache)
            system._client = self.clients.setdefault(config["system_id"], FakeClient(self.script))
            return system

        return rg.RunDeps(**{"snapshot_models": snapshot, "git_state": lambda: {"sha": "abc", "dirty": self.dirty},
                             "openai_factory": factory, "props_snapshot": lambda b, k, m: {"model_path": m}} | extra)

    def calls(self, system_id=None):
        return sum(len(c.calls) for sid, c in self.clients.items() if system_id in (None, sid))


def run_env(env, harness, **kw):
    cfg = json.loads(json.dumps(env.cfg))
    kw.setdefault("deps", harness.deps())
    config_file = env.root / "run_full.yaml"
    config_file.write_text(yaml.safe_dump(cfg, allow_unicode=True), encoding="utf-8")
    return rg.FullRun(cfg, str(config_file), "r1", runs_dir=env.runs, **kw).run()


def records(run_dir, system_id=None):
    rows = [json.loads(line) for line in (run_dir / "generations.jsonl").read_text(encoding="utf-8").splitlines()]
    return [r for r in rows if system_id in (None, r["system_id"])]


def meta(run_dir):
    return json.loads((run_dir / "meta.json").read_text(encoding="utf-8"))


CONTRACT_FIELDS = {"question_id", "position_id", "role", "system_id", "model_id", "mode", "prompt_version", "answer",
                   "answer_text", "abstained", "cited_ids", "retrieved_ids", "model_reported", "latency_s",
                   "finish_reason", "usage", "raw", "created_at", "split", "kind", "family", "display",
                   "gen_params_sha256", "invocation_id", "failure"}


def test_run_full_end_to_end_and_resume(env):
    h = Harness()
    run_dir = run_env(env, h, modes=["closed_book", "with_retrieval", "oracle"])
    recs = records(run_dir)
    pairs = [(r["position_id"], r["system_id"]) for r in recs]
    # 6 позиций × 2 режима × 2 модели + оракул Beta на G+ с идеальным контекстом (p-001, p-002, p-005)
    assert len(pairs) == len(set(pairs)) == 6 * 2 * 2 + 3
    assert {r["system_id"] for r in recs} == {"f_0__alpha-7b-q8_0", "f_rho__alpha-7b-q8_0", "f_0__beta-9b",
                                               "f_rho__beta-9b", "f_star__beta-9b"}
    assert all(CONTRACT_FIELDS <= r.keys() for r in recs)
    star = records(run_dir, "f_star__beta-9b")
    assert sorted(r["position_id"] for r in star) == ["p-001", "p-002", "p-005"]
    assert all(r["retrieved_ids"] == [9000 + int(r["position_id"][-1]) - 1] for r in star)
    rho = records(run_dir, "f_rho__alpha-7b-q8_0")
    rho = sorted(rho, key=lambda r: r["position_id"])
    assert all(r["retrieved_ids"] == [1000 + i, 2000 + i] for i, r in enumerate(rho))
    assert all(r["cited_ids"] == r["retrieved_ids"][:1] for r in rho)
    first = records(run_dir, "f_0__alpha-7b-q8_0")[0]
    assert first["kind"] == "openai_compat" and first["family"] == "A" and first["display"] == "Alpha-7B"
    assert first["failure"] is None and first["abstained"] is False and first["split"] in ("test", "dev")
    beta_call = h.clients["f_0__beta-9b"].calls[0]
    assert beta_call["max_tokens"] == 8192 and beta_call["stop"] == ["</answer>"]
    assert beta_call["extra_body"] == {"chat_template_kwargs": {"enable_thinking": True}}
    m = meta(run_dir)
    assert m["status"] == "completed" and m["kind"] == "full_run" and len(m["invocations"]) == 1
    inv = m["invocations"][0]
    assert inv["blocks"]["Alpha-7B-Q8_0"]["concurrency"] == 2 and inv["blocks"]["Beta-9B"]["concurrency"] == 1
    assert inv["blocks"]["Beta-9B"]["props"] == {"model_path": "Beta-9B"}
    assert inv["blocks"]["Alpha-7B-Q8_0"]["models_snapshot"]["ids"] == ["Alpha-7B-Q8_0", "Beta-9B"]
    assert m["systems"]["f_0__beta-9b"]["gen_params_sha256"] == records(run_dir, "f_0__beta-9b")[0]["gen_params_sha256"]
    assert "api_key" not in json.dumps(m["systems"]) and "prompt" not in m["systems"]["f_0__beta-9b"]
    assert sorted(m["expected"]["f_star__beta-9b"]) == ["p-001", "p-002", "p-005"]
    assert (run_dir / "subset.jsonl").exists() and not (run_dir / ".run.lock").exists()
    # возобновление: всё уже сделано, новых запросов нет, запуск дописан в invocations
    h2 = Harness()
    run_env(env, h2, modes=["closed_book", "with_retrieval", "oracle"])
    assert h2.calls() == 0 and h2.snapshots == 0                      # готовые блоки не ждут окна и не снимают /models
    assert len(meta(run_dir)["invocations"]) == 2 and len(records(run_dir)) == 27
    assert meta(run_dir)["status"] == "completed"


def test_incomplete_cache_refused_before_any_request(env):
    env.cfg["modes"]["oracle"]["require_full_coverage"] = True       # в кэше оракула нет p-004
    h = Harness()
    with pytest.raises(RuntimeError, match="oracle"):
        run_env(env, h, modes=["oracle"])
    assert h.calls() == 0 and h.snapshots == 0


def test_split_only_gh_limit_and_system_filters(env):
    h = Harness()
    run_dir = run_env(env, h, split="dev")
    assert {r["position_id"] for r in records(run_dir)} == {"p-005", "p-006"}
    h = Harness()
    run_dir = run_env(env, h, only_gh=True, systems=["f_0__*"])
    assert {(r["position_id"], r["system_id"]) for r in records(run_dir) if r["position_id"] in ("p-001", "p-002")} \
        >= {("p-001", "f_0__beta-9b"), ("p-002", "f_0__alpha-7b-q8_0")}
    assert rg.select_positions([r | {"question_ru": "?"} for r in POSITIONS], "test", limit=1) == [
        POSITIONS[0] | {"question_ru": "?"}, POSITIONS[2] | {"question_ru": "?"}]
    with pytest.raises(ValueError):
        run_env(env, Harness(), models=["Judge-24B"])


def test_resume_refused_on_param_change_and_dirty_tree(env):
    h = Harness()
    run_env(env, h, models=["Alpha-7B-Q8_0"], modes=["closed_book"])
    reg = yaml.safe_load((env.root / "models.yaml").read_text(encoding="utf-8"))
    reg["models"][0]["overrides"]["max_tokens"] = 2048
    (env.root / "models.yaml").write_text(yaml.safe_dump(reg, allow_unicode=True), encoding="utf-8")
    with pytest.raises(rg.RunRefused, match="параметры генерации"):
        run_env(env, Harness(), models=["Alpha-7B-Q8_0"], modes=["closed_book"])
    dirty = Harness(dirty=[" M code/eval/stats.py"])
    with pytest.raises(rg.RunRefused, match="allow-dirty"):
        run_env(env, dirty, models=["Beta-9B"], modes=["closed_book"])
    run_dir = run_env(env, dirty, models=["Beta-9B"], modes=["closed_book"], allow_dirty=True)
    inv = meta(run_dir)["invocations"][-1]
    assert inv["allow_dirty"] is True and inv["git_dirty"] == [" M code/eval/stats.py"]


def test_circuit_breaker_quarantines_block_and_run_is_incomplete(env):
    def script(kw):
        if kw["model"] == "Alpha-7B-Q8_0":
            return FakeResponse("/models/hf/Alpha-7B-Q8_0.gguf", "", reasoning="…", finish="length")
        return good_reply(kw)

    rows = [r | {"question_ru": f"Вопрос {r['position_id']}?"} for r in POSITIONS]
    extra = [dict(rows[0], position_id=f"p-1{i:02d}", order=10 + i, question_ru=f"Вопрос p-1{i:02d}?")
             for i in range(10)]
    _write_jsonl(env.root / "positions.jsonl", rows + extra)
    _write_jsonl(env.root / "top20.jsonl",
                 [_topk_row(r["position_id"], [1000 + i]) for i, r in enumerate(rows + extra)])
    env.cfg["provider"]["concurrency"] = 1
    h = Harness(script)
    run_dir = run_env(env, h, concurrency=1)
    m = meta(run_dir)
    block = m["invocations"][0]["blocks"]["Alpha-7B-Q8_0"]
    assert block["status"] == "aborted" and block["n_quarantined"] == 5 and "length_no_answer" in block["abort_reason"]
    assert not records(run_dir, "f_0__alpha-7b-q8_0") and not records(run_dir, "f_rho__alpha-7b-q8_0")
    quarantined = [json.loads(line) for line in (run_dir / "quarantine.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(quarantined) == 5 and all(q["record"]["failure"] == "length_no_answer" for q in quarantined)
    assert h.calls("f_0__alpha-7b-q8_0") + h.calls("f_rho__alpha-7b-q8_0") == 5
    assert m["status"] == "incomplete" and m["missing"]["f_0__alpha-7b-q8_0"] == 16
    assert m["invocations"][0]["blocks"]["Beta-9B"]["status"] == "completed"
    # без автомата блок доходит до конца, сбои — записи
    run_dir = run_env(env, Harness(script), concurrency=1, circuit_breaker=False, models=["Alpha-7B-Q8_0"])
    assert len(records(run_dir, "f_0__alpha-7b-q8_0")) == 16
    assert {r["failure"] for r in records(run_dir, "f_0__alpha-7b-q8_0")} == {"length_no_answer"}
    assert all(r["answer"] is None and r["abstained"] is False for r in records(run_dir, "f_0__alpha-7b-q8_0"))


def _more_positions(env, n=10):
    """Позиции p-100… сверх шести базовых, чтобы окно автомата (40 ответов) не кончилось раньше срабатывания."""
    rows = [r | {"question_ru": f"Вопрос {r['position_id']}?"} for r in POSITIONS]
    extra = [dict(rows[0], position_id=f"p-1{i:02d}", order=10 + i, question_ru=f"Вопрос p-1{i:02d}?")
             for i in range(n)]
    _write_jsonl(env.root / "positions.jsonl", rows + extra)
    _write_jsonl(env.root / "top20.jsonl",
                 [_topk_row(r["position_id"], [1000 + i]) for i, r in enumerate(rows + extra)])


def test_truncated_or_glued_answers_trip_breaker_in_runner(env):
    """Ответ извлечён, но генерация шла до max_tokens (зацикливание) или со склейкой реплик — блок прерывается."""
    _more_positions(env)
    env.cfg["circuit_breaker"]["failures"] = ["length_no_answer", "truncated", "format_error", "role_glue"]
    env.cfg["provider"]["concurrency"] = 1

    def looping(kw):
        if kw["model"] == "Alpha-7B-Q8_0":
            return FakeResponse("/models/hf/Alpha-7B-Q8_0.gguf", "Ответ. Ответ. Ответ. Ответ.", finish="length")
        return good_reply(kw)

    run_dir = run_env(env, Harness(looping), concurrency=1, models=["Alpha-7B-Q8_0"])
    block = meta(run_dir)["invocations"][-1]["blocks"]["Alpha-7B-Q8_0"]
    assert block["status"] == "aborted" and "truncated" in block["abort_reason"] and block["n_quarantined"] == 5
    assert not records(run_dir, "f_0__alpha-7b-q8_0")

    reg = yaml.safe_load((env.root / "models.yaml").read_text(encoding="utf-8"))
    reg["models"][1]["overrides"]["role_glue_guard"] = True
    (env.root / "models.yaml").write_text(yaml.safe_dump(reg, allow_unicode=True), encoding="utf-8")

    def glued(kw):
        return FakeResponse(f"/models/hf/{kw['model']}.gguf", "Да.userВопрос: ещё?")

    env.cfg["modes"]["oracle"]["models"] = []
    run_dir = run_env(env, Harness(glued), concurrency=1, models=["Beta-9B"])
    block = meta(run_dir)["invocations"][-1]["blocks"]["Beta-9B"]
    assert block["status"] == "aborted" and "role_glue" in block["abort_reason"] and block["n_quarantined"] == 5
    quarantined = [json.loads(line)["record"] for line in
                   (run_dir / "quarantine.jsonl").read_text(encoding="utf-8").splitlines()]
    assert {q["raw"]["role_glue_cut"] for q in quarantined if q["system_id"].endswith("beta-9b")} == {True}


def test_block_reports_when_reasoning_model_did_not_reason(env):
    """У гибридной Beta рассуждение включено запросом, но сервер (без --jinja) его не включил: блок это отмечает."""
    run_dir = run_env(env, Harness(), modes=["closed_book"])
    blocks = meta(run_dir)["invocations"][-1]["blocks"]
    assert blocks["Beta-9B"]["n_reasoning"] == 0 and blocks["Beta-9B"]["thinking_not_observed"] is True
    assert "thinking_not_observed" not in blocks["Alpha-7B-Q8_0"]          # thinking: none — не проверяется

    def thinking(kw):
        reply = good_reply(kw)
        reply._payload["choices"][0]["message"]["reasoning_content"] = "думаю"
        return reply

    run_dir = run_env(env, Harness(thinking), modes=["with_retrieval"], models=["Beta-9B"])
    block = meta(run_dir)["invocations"][-1]["blocks"]["Beta-9B"]
    assert block["n_reasoning"] == 6 and "thinking_not_observed" not in block


def test_props_weight_path_mismatch_aborts_block_and_quarantines(env):
    """Сервер подставил в поле model идентификатор вместо пути: подмену файла выдаёт только /props."""
    reg = yaml.safe_load((env.root / "models.yaml").read_text(encoding="utf-8"))
    reg["models"][0]["path_regex"] = r"(?:^|/)Alpha-7B-Q8_0\.gguf$"
    (env.root / "models.yaml").write_text(yaml.safe_dump(reg, allow_unicode=True), encoding="utf-8")
    h = Harness(lambda kw: FakeResponse(kw["model"], "Ответ"))
    deps = h.deps(props_snapshot=lambda b, k, m: {"model_path": "/models/hf/Other-7B-Q4_K_M.gguf"})
    run_dir = run_env(env, h, deps=deps, models=["Alpha-7B-Q8_0"], concurrency=1)
    block = meta(run_dir)["invocations"][-1]["blocks"]["Alpha-7B-Q8_0"]
    assert block["status"] == "aborted" and "props" in block["abort_reason"] and block["n_quarantined"] == 1
    assert not (run_dir / "generations.jsonl").exists() or not records(run_dir)
    # правильный путь — блок проходит
    h = Harness(lambda kw: FakeResponse(kw["model"], "Ответ"))
    deps = h.deps(props_snapshot=lambda b, k, m: {"model_path": "/models/hf/Alpha-7B-Q8_0.gguf"})
    run_dir = run_env(env, h, deps=deps, models=["Alpha-7B-Q8_0"])
    assert meta(run_dir)["invocations"][-1]["blocks"]["Alpha-7B-Q8_0"]["status"] == "completed"


def test_truncated_last_line_is_set_aside_and_run_resumes(env):
    """Процесс убит во время записи: оборванная последняя строка не мешает продолжить прогон."""
    run_dir = run_env(env, Harness(), models=["Alpha-7B-Q8_0"], modes=["closed_book"])
    gen = run_dir / "generations.jsonl"
    lines = gen.read_text(encoding="utf-8").splitlines(keepends=True)
    lost = json.loads(lines[-1])["position_id"]
    gen.write_text("".join(lines[:-1]) + lines[-1][:40], encoding="utf-8")
    h = Harness()
    run_env(env, h, models=["Alpha-7B-Q8_0"], modes=["closed_book"])
    assert h.calls() == 1 and len(records(run_dir)) == 6
    assert sorted(r["position_id"] for r in records(run_dir)) == sorted(p["position_id"] for p in POSITIONS)
    aside = [json.loads(line) for line in (run_dir / "quarantine.jsonl").read_text(encoding="utf-8").splitlines()]
    assert aside[-1]["reason"] == "truncated_line" and aside[-1]["raw_line"] == lines[-1][:40]
    assert lost in {r["position_id"] for r in records(run_dir)}
    # целая запись без перевода строки сохраняется
    gen.write_text(gen.read_text(encoding="utf-8").rstrip("\n"), encoding="utf-8")
    h = Harness()
    run_env(env, h, models=["Alpha-7B-Q8_0"], modes=["closed_book"])
    assert h.calls() == 0 and len(records(run_dir)) == 6 and gen.read_text(encoding="utf-8").endswith("\n")


def test_retry_failed_touches_only_selected_positions(env):
    def script(kw):
        text = kw["messages"][-1]["content"]
        if kw["model"] == "Alpha-7B-Q8_0" and ("p-001" in text or "p-004" in text):
            raise timeout_error()
        return good_reply(kw)

    run_dir = run_env(env, Harness(script), models=["Alpha-7B-Q8_0"], modes=["closed_book"])
    assert {r["position_id"] for r in records(run_dir) if r["failure"] == "timeout"} == {"p-001", "p-004"}
    run_env(env, Harness(), models=["Alpha-7B-Q8_0"], modes=["closed_book"], only_gh=True, retry_failed=True)
    by_pid = {r["position_id"]: r for r in records(run_dir)}
    assert by_pid["p-001"]["failure"] is None                        # G_h: повторена
    assert by_pid["p-004"]["failure"] == "timeout"                   # вне выбора: запись-сбой на месте
    m = meta(run_dir)
    assert m["invocations"][-1]["n_retry_failed"] == 1 and m["status"] == "completed"


def test_consecutive_request_errors_abort_block(env):
    def script(kw):
        if kw["model"] == "Beta-9B":
            raise connection_error()
        return good_reply(kw)

    run_dir = run_env(env, Harness(script))
    m = meta(run_dir)
    block = m["invocations"][0]["blocks"]["Beta-9B"]
    assert block["status"] == "aborted" and "подряд" in block["abort_reason"] and block["n_errors"] == 5
    assert not records(run_dir, "f_0__beta-9b")                 # записи-сбои при прерывании не пишутся
    assert m["status"] == "incomplete" and len(records(run_dir, "f_0__alpha-7b-q8_0")) == 6


def test_failure_records_retry_and_missing_pairs(env):
    state = {"p-003": 0}

    def script(kw):
        text = kw["messages"][-1]["content"]
        if kw["model"] == "Alpha-7B-Q8_0" and "p-002" in text:
            raise timeout_error()
        if kw["model"] == "Alpha-7B-Q8_0" and "p-003" in text and "Документы" not in text:
            state["p-003"] += 1
            if state["p-003"] == 1:
                raise status_error(502)
        if kw["model"] == "Alpha-7B-Q8_0" and "p-004" in text and "Документы" not in text:
            raise ValueError("ошибка кода")
        return good_reply(kw)

    h = Harness(script)
    run_dir = run_env(env, h, models=["Alpha-7B-Q8_0"])
    timeouts = [r for r in records(run_dir) if r["position_id"] == "p-002"]
    assert len(timeouts) == 2 and {r["failure"] for r in timeouts} == {"timeout"}
    assert all(r["answer"] is None and r["abstained"] is False and r["kind"] == "openai_compat" for r in timeouts)
    # p-001: 1; p-002: таймаут и один повтор клиента (по одному раннер таймаут не повторяет); p-003: 502 и повтор
    # по одному; p-004: ошибка кода без повтора; p-005, p-006: по 1
    assert h.calls("f_0__alpha-7b-q8_0") == 1 + 2 + 2 + 1 + 1 + 1
    retried = [r for r in records(run_dir, "f_0__alpha-7b-q8_0") if r["position_id"] == "p-003"]
    assert len(retried) == 1 and retried[0]["failure"] is None and retried[0]["answer"] == "Ответ p-003"
    m = meta(run_dir)
    assert m["status"] == "incomplete" and m["missing"] == {"f_0__alpha-7b-q8_0": 1}
    assert m["invocations"][0]["blocks"]["Alpha-7B-Q8_0"]["n_retried_ok"] == 1
    errors = [json.loads(line) for line in (run_dir / "errors.jsonl").read_text(encoding="utf-8").splitlines()]
    assert any("ошибка кода" in e["error"] and e["failure"] is None for e in errors)
    # повтор сбоев инфраструктуры: таймауты уходят в карантин и генерируются заново
    run_dir = run_env(env, Harness(), models=["Alpha-7B-Q8_0"], retry_failed=True)
    fixed = [r for r in records(run_dir) if r["position_id"] == "p-002"]
    assert len(fixed) == 2 and {r["failure"] for r in fixed} == {None}
    assert meta(run_dir)["status"] == "completed" and meta(run_dir)["invocations"][-1]["n_retry_failed"] == 2


def test_unknown_or_missing_model_aborts_only_its_block(env):
    def script(kw):
        if kw["model"] == "Alpha-7B-Q8_0":
            return FakeResponse("/models/hf/Hy-MT2-30B-A3B-Q4_K_M.gguf", "Ответ")
        return good_reply(kw)

    run_dir = run_env(env, Harness(script))
    blocks = meta(run_dir)["invocations"][0]["blocks"]
    assert blocks["Alpha-7B-Q8_0"]["status"] == "aborted" and "подмена" in blocks["Alpha-7B-Q8_0"]["abort_reason"]
    assert blocks["Beta-9B"]["status"] == "completed"
    run_dir = run_env(env, Harness(ids=["Beta-9B"]), models=["Alpha-7B-Q8_0"])
    inv = meta(run_dir)["invocations"][-1]
    assert inv["blocks"]["Alpha-7B-Q8_0"]["status"] == "missing_model"
    assert inv["blocks_not_run"] == {"Alpha-7B-Q8_0": "missing_model"} and meta(run_dir)["status"] == "incomplete"


class FakeGuard:
    def __init__(self, **kw):
        self.kw = kw
        self.blackout = None
        self.waits = []
        self.checks = 0

    def wait_for_window(self, model, max_wait_s=None):
        self.waits.append(model)
        return 1.5

    def still_ours(self, model):
        self.checks += 1
        return self.checks != 1                          # первая проверка — сервер занят


def test_server_guard_waits_before_block_and_pauses_inside(env):
    env.cfg["server_guard"] = {"enabled": True, "check_every": 2, "protected_models": ["Beta-9B"]}
    guards = []

    def factory(**kw):
        guards.append(FakeGuard(**kw))
        return guards[-1]

    h = Harness()
    run_dir = run_env(env, h, deps=h.deps(guard_factory=factory))
    assert [g.waits[0] for g in guards] == ["Alpha-7B-Q8_0", "Beta-9B"]
    assert guards[0].kw["our_models"] == ["Alpha-7B-Q8_0"]           # защищённая Beta — не «наша» в чужом блоке
    assert guards[1].kw["our_models"] == ["Beta-9B"] and list(guards[1].kw["grace_models"]) == ["Alpha-7B-Q8_0"]
    block = meta(run_dir)["invocations"][0]["blocks"]["Alpha-7B-Q8_0"]
    assert block["pauses"] == 1 and block["waited_s"] == 3.0 and meta(run_dir)["status"] == "completed"


def test_server_guard_own_model_is_this_block_only(env):
    """«Своя» модель — только модель блока; модель нашего предыдущего блока — льгота на старт (grace_models), другие
    модели списка прогона — чужие: ими могут пользоваться коллеги."""
    env.cfg["server_guard"] = {"enabled": True, "check_every": 1000}
    guards = []

    def factory(**kw):
        guards.append(FakeGuard(**kw))
        return guards[-1]

    h = Harness()
    run_env(env, h, deps=h.deps(guard_factory=factory))
    assert [g.kw["our_models"] for g in guards] == [["Alpha-7B-Q8_0"], ["Beta-9B"]]
    assert guards[0].kw["grace_models"] == {} and list(guards[1].kw["grace_models"]) == ["Alpha-7B-Q8_0"]


def test_server_guard_grace_expires_and_skips_empty_and_protected_blocks(env):
    """Льготы нет: после own_grace_minutes; после блока без ответов (модели нет у провайдера); для модели прода."""
    def guards_for(cfg_guard, ids=None, models=None):
        import shutil

        shutil.rmtree(env.runs / "r1", ignore_errors=True)      # каждый сценарий — новый прогон
        env.cfg["server_guard"] = cfg_guard
        guards = []

        def factory(**kw):
            guards.append(FakeGuard(**kw))
            return guards[-1]

        h = Harness()
        if ids is not None:
            h.ids = ids
        run_env(env, h, deps=h.deps(guard_factory=factory), **({"models": models} if models else {}))
        return guards

    expired = guards_for({"enabled": True, "check_every": 1000, "own_grace_minutes": 0})
    assert expired[1].kw["grace_models"] == {}
    missing = guards_for({"enabled": True, "check_every": 1000}, ids=["Beta-9B"])   # блок Alpha — missing_model
    assert missing[1].kw["our_models"] == ["Beta-9B"] and missing[1].kw["grace_models"] == {}
    protected = guards_for({"enabled": True, "check_every": 1000, "protected_models": ["Beta-9B"]},
                           models=["Beta-9B", "Alpha-7B-Q8_0"])
    assert protected[1].kw["our_models"] == ["Alpha-7B-Q8_0"] and protected[1].kw["grace_models"] == {}


class ClockGuard(FakeGuard):
    """Ночное окно по часам: ``near_blackout`` истинно один раз — на первом вызове, где ``night(n)`` истинно
    (``n`` — номер вызова); сервер всегда свободен."""

    def __init__(self, night=lambda n: False, **kw):
        super().__init__(**kw)
        self.blackout = (0, 4)
        self.night = night
        self.night_checks = 0
        self.nights = 0

    def near_blackout(self):
        self.night_checks += 1
        if not self.nights and self.night(self.night_checks):
            self.nights += 1
            return True
        return False

    def still_ours(self, model):
        self.checks += 1
        return True


def test_blackout_checked_by_clock_before_each_new_request(env):
    """Ночное окно проверяется перед каждой новой отправкой, а не раз в ``check_every`` ответов."""
    env.cfg["server_guard"] = {"enabled": True, "check_every": 1000, "blackout_margin_minutes": 15}
    guards = []

    def factory(**kw):
        guards.append(ClockGuard(night=lambda n: n == 2, **kw))
        return guards[-1]

    h = Harness()
    run_dir = run_env(env, h, deps=h.deps(guard_factory=factory), models=["Alpha-7B-Q8_0"])
    g = guards[0]
    assert g.kw["margin_minutes"] == 15
    block = meta(run_dir)["invocations"][0]["blocks"]["Alpha-7B-Q8_0"]
    assert block["pauses"] == 1 and len(g.waits) == 2 and g.checks == 0    # сервер по check_every не опрашивался
    assert meta(run_dir)["status"] == "completed" and h.calls() == 12


def test_retries_wait_out_blackout(env):
    """Повторы упавших запросов в конце блока тоже не идут в ночное окно."""
    env.cfg["server_guard"] = {"enabled": True, "check_every": 1000}
    calls = {"n": 0, "failed": False}

    def script(kw):
        calls["n"] += 1
        text = kw["messages"][-1]["content"]
        if "p-003" in text and "Документы" not in text and not calls["failed"]:
            calls["failed"] = True
            raise status_error(502)
        return good_reply(kw)

    guards = []

    def factory(**kw):
        # 6 позиций × 2 режима = 12 запросов основного цикла; дальше — только повтор
        guards.append(ClockGuard(night=lambda n: calls["n"] >= 12, **kw))
        return guards[-1]

    h = Harness(script)
    run_dir = run_env(env, h, deps=h.deps(guard_factory=factory), models=["Alpha-7B-Q8_0"])
    block = meta(run_dir)["invocations"][0]["blocks"]["Alpha-7B-Q8_0"]
    assert block["pauses"] == 1 and len(guards[0].waits) == 2 and block["n_retried_ok"] == 1
    assert calls["n"] == 13 and meta(run_dir)["status"] == "completed"


def test_real_server_guard_accepts_runner_arguments(env):
    """Совместимость с ``code.eval.server_guard.ServerGuard``: те же имена параметров, ожидание по fetch-заглушке."""
    from datetime import datetime

    from code.eval.server_guard import MOSCOW, ServerGuard, ServerState

    env.cfg["server_guard"] = {"enabled": True, "check_every": 3, "blackout": [0, 4]}
    made = []

    def factory(**kw):
        made.append(ServerGuard(**kw, fetch=lambda: ServerState(loaded=[]),
                                clock=lambda: datetime(2026, 11, 22, 10, 0, tzinfo=MOSCOW), sleep=lambda s: None))
        return made[-1]

    h = Harness()
    run_dir = run_env(env, h, deps=h.deps(guard_factory=factory), models=["Alpha-7B-Q8_0"])
    assert made and made[0].blackout == (0, 4) and meta(run_dir)["status"] == "completed"


# ------------------------------------------------------------------ Sumi (заглушка ProdApiSystem)


class FakeProd:
    """Заглушка ``code.systems.prod_api.ProdApiSystem``: ответы, сбои ``RetryableSystemError``, дефолт бэкенда."""

    kind = "prod_api"
    instances = []
    default_after = "DeepSeek-R1-Distill-Qwen-32B-Q5_K_M"
    flaky = {}
    preflight_errors: list = []       # исключения preflight по очереди (сеть, подмена дефолта)
    postflight_errors: list = []
    postflight_calls = 0

    def __init__(self, config):
        self.config = dict(config)
        self.system_id = config["system_id"]
        self.model_id = config["model"]
        self.models_snapshots = []
        self.calls = []
        FakeProd.instances.append(self)

    def _sumi(self, status):
        return {"status": status, "translated_query": "q", "n_web": 2 if self.config["deep_search"] else None,
                "web_urls": [], "metadata_ids": [1], "chunk_ids": ["1_0"], "n_unresolved_citations": 0}

    def answer(self, question, question_id=None):
        self.calls.append(question)
        if "p-002" in question:
            FakeProd.flaky[self.system_id] = FakeProd.flaky.get(self.system_id, 0) + 1
            if FakeProd.flaky[self.system_id] == 1:
                raise RetryableSystemError("fallback", record={"status": "llm_fallback", "failure": "llm_fallback",
                                                               "sumi": self._sumi("llm_fallback"), "raw": {}})
        if "p-004" in question:
            raise RetryableSystemError("empty query", record={"status": "empty_query", "failure": "empty_query",
                                                              "sumi": self._sumi("empty_query"),
                                                              "retrieved_ids": [5], "raw": {"answer_text": None}})
        text = "Я не знаю." if "p-003" in question else f"Ответ (1) {question}"
        return SystemOutput(answer=None if text.startswith("Я не") else text, cited_ids={1},
                            raw={"answer_text": text, "finish_reason": "stop", "sumi": self._sumi("ok")},
                            model_reported="/models/hf/DeepSeek-R1-Distill-Qwen-32B-Q5_K_M.gguf",
                            retrieved_ids=[1, 2], latency_s=1.0)

    def preflight(self):
        if FakeProd.preflight_errors:
            raise FakeProd.preflight_errors.pop(0)
        return "DeepSeek-R1-Distill-Qwen-32B-Q5_K_M"

    def postflight(self):
        FakeProd.postflight_calls += 1
        if FakeProd.postflight_errors:
            raise FakeProd.postflight_errors.pop(0)
        return FakeProd.default_after


@pytest.fixture
def fake_prod_module(monkeypatch):
    module = types.ModuleType("code.systems.prod_api")
    module.ProdApiSystem = FakeProd
    module.detect_abstention = lambda text: not (text or "").strip() or (text or "").strip().startswith("Я не знаю")
    monkeypatch.setitem(sys.modules, "code.systems.prod_api", module)
    FakeProd.instances, FakeProd.flaky, FakeProd.default_after = [], {}, "DeepSeek-R1-Distill-Qwen-32B-Q5_K_M"
    FakeProd.preflight_errors, FakeProd.postflight_errors, FakeProd.postflight_calls = [], [], 0
    return module


def test_sumi_dispatch_via_lazy_import(env, fake_prod_module):
    run_dir = run_env(env, Harness(), models=["sumi"])
    recs = records(run_dir)
    assert {r["system_id"] for r in recs} == {"sumi__corpus", "sumi__web"}
    assert {r["position_id"] for r in recs} == {"p-001", "p-002", "p-003", "p-004"}   # sumi.split = test
    corpus = {r["position_id"]: r for r in records(run_dir, "sumi__corpus")}
    assert corpus["p-001"]["kind"] == "prod_api" and corpus["p-001"]["mode"] == "corpus"
    assert corpus["p-001"]["family"] == "Sumi" and corpus["p-001"]["display"] == "Sumi без поиска"
    assert corpus["p-001"]["sumi"]["status"] == "ok" and corpus["p-001"]["cited_ids"] == [1]
    assert corpus["p-001"]["model_id"] == "DeepSeek-R1-Distill-Qwen-32B-Q5_K_M"
    assert corpus["p-002"]["failure"] is None                         # llm_fallback → повтор успешен
    assert corpus["p-003"]["abstained"] is True and corpus["p-003"]["answer"] is None
    assert corpus["p-004"]["failure"] == "empty_query" and corpus["p-004"]["sumi"]["status"] == "empty_query"
    assert corpus["p-004"]["retrieved_ids"] == [5] and corpus["p-004"]["answer"] is None
    assert all(CONTRACT_FIELDS | {"sumi"} <= r.keys() for r in recs)
    web = records(run_dir, "sumi__web")[0]
    assert web["mode"] == "web" and web["sumi"]["n_web"] == 2
    configs = [p.config for p in FakeProd.instances]
    assert configs[0]["k"] == 8 and configs[0]["treshold"] == 0.5 and configs[0]["deep_search"] is False
    assert configs[1]["deep_search"] is True and configs[0]["model"] == "DeepSeek-R1-Distill-Qwen-32B-Q5_K_M"
    m = meta(run_dir)
    block = m["invocations"][0]["blocks"]["sumi"]
    assert block["concurrency"] == 2 and block["sumi_default_model"]["before"] == block["sumi_default_model"]["after"]
    assert m["status"] == "completed" and m["systems"]["sumi__web"]["gen_params"]["deep_search"] is True


def test_sumi_default_model_change_aborts_run(env, fake_prod_module):
    FakeProd.default_after = "Qwen3.5-9B-Q8_0"
    with pytest.raises(rg.SumiDefaultModelError, match="сменилась"):
        run_env(env, Harness(), models=["sumi"], only_gh=True)
    m = meta(env.runs / "r1")
    assert m["status"] == "aborted" and m["invocations"][0]["blocks"]["sumi"]["status"] == "aborted"
    assert not (env.runs / "r1" / ".run.lock").exists()


def test_sumi_records_of_block_with_changed_default_are_quarantined(env, fake_prod_module):
    """Дефолт бэкенда (переводчик) сменился за блок: какие ответы получены уже с другим переводчиком, не известно —
    записи этого запуска уходят в карантин, а не засчитываются при возобновлении."""
    run_dir = env.runs / "r1"
    FakeProd.default_after = "Qwen3.5-9B-Q8_0"
    with pytest.raises(rg.SumiDefaultModelError):
        run_env(env, Harness(), models=["sumi"], only_gh=True)
    assert not records(run_dir)
    aside = [json.loads(line) for line in (run_dir / "quarantine.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(aside) == 4 and {a["record"]["system_id"] for a in aside} == {"sumi__corpus", "sumi__web"}
    assert meta(run_dir)["invocations"][-1]["blocks"]["sumi"]["n_quarantined"] == 4
    # postflight сам отверг дефолт (ProdApiSystem.postflight(check=True)) — то же самое
    from code.systems.base import UnknownModelError as UME

    FakeProd.default_after = "DeepSeek-R1-Distill-Qwen-32B-Q5_K_M"
    FakeProd.postflight_errors = [UME("дефолт бэкенда 'Other' вместо ожидаемого")]
    with pytest.raises(rg.SumiDefaultModelError):
        run_env(env, Harness(), models=["sumi"], only_gh=True)
    assert not records(run_dir)
    # закреплённый дефолт — записи остаются
    run_env(env, Harness(), models=["sumi"], only_gh=True)
    assert len(records(run_dir)) == 4 and meta(run_dir)["status"] == "completed"


def test_sumi_models_endpoint_outage_does_not_stop_other_blocks(env, fake_prod_module):
    """GET /models недоступен: блок Sumi не начинается (или не подтверждён), а открытые модели идут дальше."""
    run_dir = env.runs / "r1"
    env.cfg["sumi"]["check_pause_s"] = 0
    FakeProd.preflight_errors = [ConnectionError("нет связи с бэкендом")]
    run_env(env, Harness(), models=["sumi", "Alpha-7B-Q8_0"])
    inv = meta(run_dir)["invocations"][-1]
    assert inv["blocks"]["sumi"]["status"] == "aborted" and "/models" in inv["blocks"]["sumi"]["abort_reason"]
    assert inv["blocks"]["Alpha-7B-Q8_0"]["status"] == "completed" and meta(run_dir)["status"] == "incomplete"
    assert not records(run_dir, "sumi__corpus") and FakeProd.instances[0].calls == []
    # после блока: сбой сети повторяется, затем блок помечается непроверенным; записи остаются
    FakeProd.postflight_errors = [ConnectionError("x")] * 3
    run_env(env, Harness(), models=["sumi", "Beta-9B"])
    inv = meta(run_dir)["invocations"][-1]
    assert FakeProd.postflight_calls == 3 and inv["blocks"]["sumi"]["status"] == "aborted"
    assert "не проверен" in inv["blocks"]["sumi"]["abort_reason"] and len(records(run_dir, "sumi__corpus")) == 4
    assert inv["blocks"]["Beta-9B"]["status"] == "completed" and meta(run_dir)["status"] == "incomplete"
    # единичный сбой сети после блока — повтор успешен, блок пройден
    FakeProd.postflight_errors, FakeProd.postflight_calls = [ConnectionError("x")], 0
    run_env(env, Harness(), models=["sumi"], split="dev")
    blk = meta(run_dir)["invocations"][-1]["blocks"]["sumi"]
    assert FakeProd.postflight_calls == 2 and blk["status"] == "completed"


def test_sumi_parameters_have_single_source():
    """Параметры запроса Sumi — только в code/configs/systems/sumi.yaml (тот же файл читает зонд). Клиент и
    конфигурация Sumi — закрытые файлы вне репозитория: без них тест пропускается."""
    if not (REPO_ROOT / "code/configs/systems/sumi.yaml").exists():
        pytest.skip("закрытая конфигурация Sumi отсутствует")
    load_sumi_configs = pytest.importorskip("code.systems.prod_api").load_sumi_configs

    run_cfg = yaml.safe_load((REPO_ROOT / "code/configs/run_full.yaml").read_text(encoding="utf-8"))
    assert run_cfg["sumi"]["config"] == "code/configs/systems/sumi.yaml" and "request" not in run_cfg["sumi"]
    file_cfgs = load_sumi_configs()
    configs = rg.sumi_system_configs(run_cfg)
    assert [c["system_id"] for c in configs] == ["sumi__corpus", "sumi__web"]
    for c in configs:
        f = file_cfgs[c["system_id"]]
        for key in ("base_url", "k", "m", "treshold", "num_docs", "tokens", "temp", "model", "expected_model",
                    "expected_default", "system_prompt_path", "prompt_version", "deep_search", "timeout_s",
                    "concurrency", "display", "mode", "family"):
            assert c[key] == f[key], key
        assert c["kind"] == "prod_api"


def test_gen_params_hash_ignores_number_spelling():
    """``temp: 0`` и ``temp: 0.0``, ``k: 8`` и ``k: 8.0`` — один и тот же запрос, хеш не меняется."""
    run_cfg = yaml.safe_load((REPO_ROOT / "code/configs/run_full.yaml").read_text(encoding="utf-8"))
    if sumi_private_available():
        sumi = rg.sumi_system_configs(run_cfg)[0]
        sha = rg.gen_params_sha256(sumi)
        assert sha == rg.gen_params_sha256(sumi | {"temp": 0, "treshold": 0.50, "k": 8.0, "tokens": 2048.0})
        assert sha != rg.gen_params_sha256(sumi | {"tokens": 1200})
    prompts = yaml.safe_load((REPO_ROOT / run_cfg["generation"]["prompts"]).read_text(encoding="utf-8"))
    rho = rg.full_system_config(run_cfg, rg.load_registry()["Qwen3.8-27B"], "with_retrieval", prompts,
                                {"with_retrieval": ["a" * 64]})
    assert rg.gen_params_sha256(rho) == rg.gen_params_sha256(rho | {"k": 5.0, "doc_max_chars": 1500.0})


# ------------------------------------------------------------------ ручная строка ChatGPT и старый путь


def test_import_manual_rows(env, fake_prod_module):
    config_file = env.root / "run_full.yaml"
    config_file.write_text(yaml.safe_dump(env.cfg, allow_unicode=True), encoding="utf-8")
    answers = env.root / "chatgpt_answers.jsonl"
    _write_jsonl(answers, [
        {"position_id": "p-001", "code": "Q-001", "answer_text": "Пекин", "missing": False, "model_ui": "GPT-X",
         "date": "2026-11-25"},
        {"position_id": "p-003", "code": "Q-002", "answer_text": "Я не знаю.", "missing": False, "model_ui": "GPT-X",
         "date": "2026-11-25"},
        {"position_id": "p-004", "code": "Q-003", "answer_text": None, "missing": True, "model_ui": "GPT-X",
         "date": "2026-11-25"},
    ])
    run_dir = rg.import_manual("r1", answers, config_path=str(config_file), runs_dir=env.runs,
                               git=lambda: {"sha": "abc", "dirty": []})
    recs = {r["position_id"]: r for r in records(run_dir)}
    assert recs["p-001"]["answer"] == "Пекин" and recs["p-001"]["kind"] == "manual"
    assert recs["p-001"]["system_id"] == "ext__chatgpt" and recs["p-001"]["model_reported"] == "GPT-X"
    assert recs["p-003"]["abstained"] is True and recs["p-004"]["failure"] == "empty"
    assert all(CONTRACT_FIELDS <= r.keys() for r in recs.values())
    m = meta(run_dir)
    assert m["status"] == "completed" and m["systems"]["ext__chatgpt"]["date"] == "2026-11-25"
    rg.import_manual("r1", answers, config_path=str(config_file), runs_dir=env.runs,
                     git=lambda: {"sha": "abc", "dirty": []})
    assert len(records(run_dir)) == 3
    with pytest.raises(rg.RunRefused):
        rg.import_manual("r1", answers, config_path=str(config_file), runs_dir=env.runs, model_name="GPT-Y",
                         git=lambda: {"sha": "abc", "dirty": []})


def test_import_manual_keeps_status_of_blocks_not_run(env):
    """Ручная строка не делает прогон «завершённым», если последний запуск генерации пропустил выбранный блок."""
    run_dir = run_env(env, Harness(ids=["Beta-9B"]), models=["Alpha-7B-Q8_0", "Beta-9B"], modes=["closed_book"])
    assert meta(run_dir)["status"] == "incomplete"
    answers = env.root / "chatgpt_answers.jsonl"
    _write_jsonl(answers, [{"position_id": "p-001", "code": "Q-001", "answer_text": "Пекин", "missing": False,
                            "model_ui": "GPT-X", "date": "2026-11-25"}])
    config_file = env.root / "run_full.yaml"
    rg.import_manual("r1", answers, config_path=str(config_file), runs_dir=env.runs,
                     git=lambda: {"sha": "abc", "dirty": []})
    m = meta(run_dir)
    assert m["status"] == "incomplete" and m["invocations"][-1]["status"] == "incomplete"
    assert m["invocations"][-1]["blocks_not_run"] == {"Alpha-7B-Q8_0": "missing_model"}


def test_run_subset_path_still_works(tmp_path, monkeypatch):
    for rel in ("code/configs/systems/open_closed_book.yaml", "code/configs/systems/open_with_retrieval.yaml",
                "code/configs/prompts/open_subset_v1.yaml"):
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / rel).write_text((REPO_ROOT / rel).read_text(encoding="utf-8"), encoding="utf-8")
    rows = [{"position_id": "p-001", "role": "answerable", "question_ru": "Вопрос p-001?"},
            {"position_id": "p-003", "role": "unanswerable", "question_ru": "Вопрос p-003?"}]
    (tmp_path / "results/subsets").mkdir(parents=True)
    _write_jsonl(tmp_path / "results/subsets/s.jsonl", rows)
    _write_jsonl(tmp_path / "top20.jsonl", [_topk_row("p-001", [11]), _topk_row("p-003", [33])])
    cfg = yaml.safe_load((REPO_ROOT / "code/configs/run_subset.yaml").read_text(encoding="utf-8"))
    cfg["subset"] |= {"path": "results/subsets/s.jsonl", "assignments": "nope.json"}
    cfg["models"] = ["Alpha-7B-Q8_0"]
    cfg["modes"]["with_retrieval"]["retriever_cache"] = ["top20.jsonl"]
    cfg["provider"] |= {"base_url": "http://fake/v1", "api_key": "k", "max_retries": 0}
    (tmp_path / "subset.yaml").write_text(yaml.safe_dump(cfg, allow_unicode=True), encoding="utf-8")
    monkeypatch.setattr(rg, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(rg, "snapshot_models", lambda b, k: {"taken_at": "t", "ids": ["Alpha-7B-Q8_0"], "data": []})
    client = FakeClient(good_reply)
    monkeypatch.setattr(OpenAICompatSystem, "client", lambda self: client)
    run_dir = rg.run_subset("subset.yaml", "sub1")
    recs = records(run_dir)
    assert len(recs) == 4 and {r["failure"] for r in recs} == {None}
    assert meta(run_dir)["status"] == "completed" and meta(run_dir)["kind"] == "subset_open_systems"
    assert client.calls[0]["max_tokens"] == 2048 and "stop" not in client.calls[0]


def test_cli_dispatch(monkeypatch):
    seen = {}
    monkeypatch.setattr(rg, "run_full", lambda *a, **k: seen.setdefault("full", (a, k)))
    monkeypatch.setattr(rg, "run_subset", lambda *a, **k: seen.setdefault("subset", (a, k)))
    monkeypatch.setattr(rg, "import_manual", lambda *a, **k: seen.setdefault("manual", (a, k)))
    rg.main(["full", "--run-id", "x", "--models", "DeepSeek-R1-Distill-Qwen-32B-Q5_K_M", "sumi", "--modes",
             "closed_book", "oracle", "--split", "test", "--only-gh", "--limit", "4", "--concurrency", "2",
             "--allow-dirty", "--no-circuit-breaker"])
    args, kw = seen["full"]
    assert args == ("code/configs/run_full.yaml", "x")
    assert kw["models"] == ["DeepSeek-R1-Distill-Qwen-32B-Q5_K_M", "sumi"]
    assert kw["modes"] == ["closed_book", "oracle"] and kw["split"] == "test" and kw["only_gh"] and kw["limit"] == 4
    assert kw["allow_dirty"] and kw["circuit_breaker"] is False and kw["concurrency"] == 2
    rg.main(["--config", "code/configs/run_subset.yaml", "--run-id", "y"])
    assert seen["subset"][0] == ("code/configs/run_subset.yaml", "y")
    rg.main(["import-manual", "--run-id", "z", "--answers", "/tmp/a.jsonl", "--model-name", "GPT"])
    assert seen["manual"][0] == ("z", Path("/tmp/a.jsonl")) and seen["manual"][1]["model_name"] == "GPT"
