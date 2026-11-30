r"""Открытые модели провайдера ИВ РАН через OpenAI-совместимый API (``kind: openai_compat``).

Три режима по полю ``retriever``:

* ``none`` — $f_0^{(\ell)}(q) = (g_\ell(q), \varnothing)$: «без поиска», модель отвечает
  из собственных знаний; $\hat S = \varnothing$, ``retrieved_ids = []``;
* ``cached_prod`` — $f_\rho^{(\ell)}(q) = g_\ell(q, \rho_{\mathrm{cache}}(q))$: в промпт подаётся
  сохранённая выдача ретривера из ``RetrieverCache`` (фрагменты, помеченные ``[webpage_id]``),
  одинаковая для всех моделей, что изолирует вклад модели от вклада ретривера;
* ``oracle`` — $f_\star^{(\ell)}$: тот же промпт, контекст из кэша идеального контекста (опорный фрагмент
  и отвлекающие фрагменты в формате топ-20) — диагностика ретривера.

Провайдер (llama-swap) тихо подменяет неизвестную модель, поэтому перед прогоном
снимается ``/v1/models`` и проверяется наличие ``model_id``; поле ``model`` каждого
ответа сверяется с запрошенным (fail-fast). llama.cpp за llama-swap возвращает в ``model``
путь к файлу весов (``/models/hf/Qwen3.8-27B-Q6_K.gguf`` на запрос ``Qwen3.8-27B``), поэтому
совпадением считается (``model_matches``) равенство ``model`` запрошенному идентификатору, а дальше:

* если в реестре моделей задан ожидаемый путь ``path_regex`` — только совпадение с ним (без учёта регистра):
  реестр закрепляет файл весов, и другое квантование той же модели — тоже подмена;
* иначе — равенство имени файла без расширения и без номера части (``-00001-of-00003``) запрошенному
  идентификатору без учёта регистра либо идентификатор с суффиксом квантования через ``-``, ``.`` или ``_``
  (``-Q6_K``, ``.Q8_0``, ``-q8_0``, ``-UD-Q4_K_XL``, ``-BF16``, ``-MXFP4``); суффикс проверяется по грамматике
  имён квантований llama.cpp, поэтому ``-Q6_K_abliterated`` (дообученная модель) не проходит.

Любое другое имя — подмена.

Параметры запроса задаются для каждой модели (реестр ``code/configs/models.yaml``, раздел ``overrides``):
``max_tokens``, ``stop`` (стоп-строки), ``extra_body`` (например ``chat_template_kwargs`` llama.cpp для
режима рассуждения), ``merge_system`` (системный текст переносится в начало сообщения пользователя —
одна реплика ``user``), ``role_glue_guard`` (отсечение склеенных реплик, только GigaChat-20B), ``timeout_s``.
Таймаут повторяется один раз; ошибки 5xx, 429 и сетевые — до ``max_retries`` раз с паузой 5, 15, 45 с.

Ответ извлекается из ``content`` (``extract_answer``): первый блок ``<answer>…</answer>`` (или от
``<answer>`` до конца, если стоп-строка ``</answer>`` срезала закрывающий тег), иначе текст без
рассуждения (``strip_reasoning``). Рассуждение (``<think>…</think>``, закрытый блок Gemma
``<|channel>thought…<channel|>``, поле ``reasoning_content``) в ответ не входит, но сохраняется в ``raw``.
Непригодный ответ — сбой (``raw['failure']``, ``answer = None``), а не отказ:

* ``length_no_answer`` — генерация оборвана по ``max_tokens`` и ответа нет (бюджет ушёл на рассуждение);
* ``empty`` — генерация завершилась, но ответ пуст;
* ``format_error`` — в ответе остались служебные теги каналов (``<|channel|>``, ``<|channel>``) или
  склеенные реплики ролей (``userВопрос: …``); у GigaChat-20B (``role_glue_guard``) хвост со склейкой
  отсекается (шире: также ``…userЯ не знаю``, ``[user …``, ``…года.available`` в конце ответа), и сбоем
  считается только пустой остаток; отсечение отмечается в ``raw['role_glue_cut']``.

Обрезанный по ``max_tokens`` непустой ответ сбоем не считается (``raw['truncated'] = True``).
Цитаты открытых систем — ``[webpage_id]``: в промпте каждый документ помечен своим
идентификатором, поэтому $\hat S$ берётся из ответа напрямую, без ``source_map``.
"""

from __future__ import annotations

import hashlib
import re
import time
from pathlib import Path
from typing import Any, Mapping

from .base import System, SystemOutput, UnknownModelError
from .retriever_cache import RetrievedContext, RetrieverCache

THINK_BLOCK = re.compile(r"<think>.*?</think>", re.S)
GEMMA_THOUGHT = re.compile(r"<\|channel>thought.*?<channel\|>", re.S)
GEMMA_THOUGHT_OPEN = "<|channel>thought"
SPECIAL_TOKEN = re.compile(r"<\|[^|<>]{1,40}\|>")
ANSWER_TAG = re.compile(r"</?answer>")
ANSWER_OPEN, ANSWER_CLOSE = "<answer>", "</answer>"
CHANNEL_TAG = re.compile(r"<\|channel\|>|<\|channel>|<channel\|>")
ROLE_GLUE = re.compile(r"(?:user|available|assistant)(?=Вопрос|Документы|\[|\d)")
"""Склейка реплик — признак сбоя у моделей без защиты (узкое выражение: без ложных срабатываний на ответах)."""
ROLE_GLUE_CUT = re.compile(r"(?:(?:user|available|assistant)\s*)+(?=Вопрос|Документы|\[|\d|[А-ЯЁ]|$)")
"""Начало склеенного хвоста у моделей с ``role_glue_guard`` (GigaChat-20B, прогон 12.11): кроме ``ROLE_GLUE`` —
``userЯ не знаю``, ``user Я…``, ``availableassistant14…``, ``available\\nuserВопрос…`` и одиночное ``available`` в
конце ответа."""
QUANT_SUFFIX = re.compile(
    r"(?i)^(?:ud-)?(?:i?q\d(?:_(?:\d{1,2}|k|s|m|l|xl|xs|xxs|nl))*|tq\d_\d|bf16|fp16|f16|f32|fp8|mxfp4(?:_moe)?"
    r"|nvfp4)$")
"""Имя квантования llama.cpp целиком (``Q4_K_M``, ``IQ2_XXS``, ``UD-Q4_K_XL``, ``Q4_0_4_4``, ``TQ1_0``, ``MXFP4``):
после него в имени файла ничего не допускается."""
SHARD_SUFFIX = re.compile(r"-\d{5}-of-\d{5}$")
SHARD_PATH = re.compile(r"-\d{5}-of-\d{5}(\.gguf)$", re.IGNORECASE)
"""Номер части разбитого файла весов в пути (``…-Q6_K-00001-of-00002.gguf`` → ``…-Q6_K.gguf``)."""
RETRIEVAL_MODES = ("cached_prod", "oracle")
FAILURES = ("length_no_answer", "empty", "format_error")


def strip_reasoning(text: str | None) -> str:
    """Ответ без блока рассуждений: снимаются ``<think>…</think>``, незакрытый ``<think>…`` (обрыв
    по ``max_tokens``), всё до одиночного ``</think>`` (открывающий тег вставил шаблон чата),
    теги ``<answer>`` и служебные токены вида ``<|begin_of_box|>``."""
    text = THINK_BLOCK.sub("", text or "")
    if "<think>" in text:
        text = text.split("<think>", 1)[0]
    if "</think>" in text:
        text = text.rsplit("</think>", 1)[1]
    text = SPECIAL_TOKEN.sub("", ANSWER_TAG.sub("", text))
    return text.strip()


def _answer_block(text: str) -> str | None:
    """Первый блок ``<answer>…</answer>`` (до конца текста, если закрывающего тега нет) или ``None``."""
    start = text.find(ANSWER_OPEN)
    if start < 0:
        return None
    body = text[start + len(ANSWER_OPEN):]
    end = body.find(ANSWER_CLOSE)
    return body if end < 0 else body[:end]


def answer_candidate(content: str | None, reasoning_content: str | None = None) -> tuple[str, str]:
    """Сырой фрагмент ответа (до снятия служебных токенов) и его источник.

    Источник: ``answer_tag`` — первый блок ``<answer>`` в ``content`` вне рассуждения; ``content`` — текст
    без рассуждения; ``reasoning_answer_tag`` — блок ``<answer>`` внутри ``reasoning_content``, если
    ``content`` пуст (сервер отнёс к рассуждению всё, включая ответ); ``none`` — ответа нет.
    """
    text = GEMMA_THOUGHT.sub("", THINK_BLOCK.sub("", content or ""))
    for opener in ("<think>", GEMMA_THOUGHT_OPEN):  # незакрытое рассуждение: обрыв по max_tokens
        if opener in text:
            text = text.split(opener, 1)[0]
    block = _answer_block(text)
    if block is not None:
        return block, "answer_tag"
    if "</think>" in text:
        text = text.rsplit("</think>", 1)[1]
    if text.strip():
        return text, "content"
    block = _answer_block(reasoning_content or "")
    if block is not None and block.strip():
        return block, "reasoning_answer_tag"
    return "", "none"


def _clean(candidate: str) -> str:
    return SPECIAL_TOKEN.sub("", ANSWER_TAG.sub("", candidate)).strip()


def extract_answer(content: str | None, reasoning_content: str | None = None) -> str:
    """Текст ответа: первый блок ``<answer>…</answer>`` (или от ``<answer>`` до конца), иначе ``strip_reasoning``;
    служебные токены ``<|…|>`` и теги ``<answer>`` снимаются (см. ``answer_candidate``)."""
    return _clean(answer_candidate(content, reasoning_content)[0])


def cut_role_glue(text: str) -> tuple[str, bool]:
    """Отсекает хвост со склеенными репликами (``…userВопрос: …``, ``availableassistant14 мая…``).

    Применяется только к моделям с ``role_glue_guard`` (GigaChat-20B): сервер не распознаёт конец
    реплики и модель продолжает выдуманный диалог. Хвост начинается с первого совпадения ``ROLE_GLUE_CUT``;
    открывающая скобка перед ним (``…[userЯ не знаю``) отсекается вместе с хвостом. Возвращает остаток и признак
    отсечения.
    """
    m = ROLE_GLUE_CUT.search(text)
    if not m:
        return text, False
    return text[:m.start()].rstrip().rstrip("[(").rstrip(), True


def classify_output(content: str | None, reasoning_content: str | None, finish_reason: str | None,
                    role_glue_guard: bool = False) -> dict:
    """Извлечение ответа и класс сбоя (см. докстринг модуля).

    Возвращает ``answer_text`` (очищенный ответ), ``source`` (источник фрагмента), ``failure``
    (``None`` | ``length_no_answer`` | ``empty`` | ``format_error``), ``truncated`` (обрыв по
    ``max_tokens`` при непустом ответе), ``role_glue_cut`` (хвост отсечён).
    """
    candidate, source = answer_candidate(content, reasoning_content)
    text = _clean(candidate)
    glue_cut = False
    if role_glue_guard:
        text, glue_cut = cut_role_glue(text)
    if CHANNEL_TAG.search(candidate):
        failure = "format_error"
    elif not role_glue_guard and ROLE_GLUE.search(text):
        failure = "format_error"
    elif glue_cut and not text:
        failure = "format_error"
    elif not text:
        failure = "length_no_answer" if finish_reason == "length" else "empty"
    else:
        failure = None
    return {"answer_text": text, "source": source, "failure": failure,
            "truncated": finish_reason == "length" and failure is None, "role_glue_cut": glue_cut}


def model_matches(reported: str | None, requested: str, path_regex: str | None = None) -> bool:
    """Фактическая модель ответа совпадает с запрошенной (см. докстринг модуля): при заданном ``path_regex``
    решает только он (путь части разбитого файла сравнивается и без номера части), иначе — общие правила имени
    файла."""
    if not reported:
        return False
    if reported == requested:
        return True
    if path_regex:
        return any(re.search(path_regex, path, re.IGNORECASE) for path in (reported, SHARD_PATH.sub(r"\1", reported)))
    stem = Path(reported).name
    for ext in (".gguf", ".safetensors"):
        if stem.endswith(ext):
            stem = stem[: -len(ext)]
    stem = SHARD_SUFFIX.sub("", stem)
    s, r = stem.casefold(), requested.casefold()
    if s == r:
        return True
    if len(s) > len(r) + 1 and s.startswith(r) and s[len(r)] in "-._":
        return bool(QUANT_SUFFIX.match(stem[len(r) + 1:]))
    return False


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class OpenAICompatSystem(System):
    r"""$f_0^{(\ell)}$, $f_\rho^{(\ell)}$ или $f_\star^{(\ell)}$ в зависимости от ``retriever``.

    Конфигурация: ``system_id``, ``model_id``, ``retriever`` (``none`` | ``cached_prod`` | ``oracle``), ``k``,
    ``doc_max_chars``, ``base_url``, ``api_key``, ``temperature``, ``max_tokens``, ``seed``,
    ``prompt_version``, ``prompt`` (словарь ``system``/``user``/``document_template`` этой версии),
    ``timeout_s``, ``max_retries``, ``timeout_retries`` (по умолчанию 1), ``fail_fast_on_unknown_model``;
    параметры модели из реестра: ``stop``, ``extra_body``, ``merge_system``, ``role_glue_guard``, ``path_regex``.
    """

    kind = "openai_compat"

    def __init__(self, config: Mapping[str, Any], retriever_cache: RetrieverCache | None = None) -> None:
        super().__init__(config)
        self.model_id: str = str(config["model_id"])
        self.retriever_cache = retriever_cache
        if config.get("retriever") in RETRIEVAL_MODES and retriever_cache is None:
            raise ValueError(f"{self.system_id}: retriever={config.get('retriever')} требует RetrieverCache")
        self._client = None

    @property
    def with_retrieval(self) -> bool:
        return self.config.get("retriever") in RETRIEVAL_MODES

    def client(self):
        """Ленивое создание клиента ``openai.OpenAI(base_url, api_key)``."""
        if self._client is None:
            from openai import OpenAI

            if not self.config.get("base_url") or not self.config.get("api_key"):
                raise RuntimeError("нет IVRAN_LLM_BASE_URL или IVRAN_LLM_API_KEY в .env (см. code/README.md)")
            self._client = OpenAI(
                base_url=self.config["base_url"], api_key=self.config["api_key"],
                timeout=float(self.config.get("timeout_s", 900)), max_retries=0,
            )
        return self._client

    def list_models(self) -> list[str]:
        """Снимок ``/v1/models`` провайдера (сохраняется в ``meta.json`` прогона)."""
        return [m.id for m in self.client().models.list().data]

    def assert_model_available(self) -> None:
        """Fail-fast до прогона: ``model_id`` должен присутствовать в снимке ``/v1/models``."""
        ids = self.list_models()
        if self.model_id not in ids:
            raise UnknownModelError(f"модели {self.model_id} нет у провайдера; доступны: {', '.join(ids)}")

    def contexts_for(self, question_id: str | None) -> list[RetrievedContext]:
        r"""Top-``k`` контекстов из кэша ($\rho_{\mathrm{cache}}$ или идеальный контекст);
        пустой список для $f_0^{(\ell)}$."""
        if not self.with_retrieval:
            return []
        if question_id is None:
            raise ValueError(f"{self.system_id}: для режима с поиском нужен question_id (ключ кэша)")
        assert self.retriever_cache is not None
        return self.retriever_cache.top_k(question_id, int(self.config.get("k", 5)))

    def format_documents(self, contexts: list[RetrievedContext]) -> str:
        template = self.config["prompt"]["document_template"]
        limit = int(self.config.get("doc_max_chars", 1500))
        blocks = []
        for c in contexts:
            text = c.text.strip()
            if len(text) > limit:
                text = text[:limit].rstrip() + "…"
            blocks.append(template.format(
                webpage_id=c.webpage_id, published_at=c.published_at or "дата неизвестна",
                source=c.source or "источник неизвестен", text=text,
            ))
        return "\n\n".join(blocks)

    def build_messages(self, question: str, contexts: list[RetrievedContext] | None) -> list[dict]:
        r"""Собирает сообщения чата по ``prompt_version``.

        Для $f_0^{(\ell)}$ — системный промпт без контекста; для $f_\rho^{(\ell)}$ и $f_\star^{(\ell)}$ — документы,
        помеченные ``[webpage_id]``, и инструкция цитировать их. В обоих режимах разрешён ответ «Я не знаю.».
        При ``merge_system`` системный текст ставится в начало сообщения пользователя (одна реплика ``user``).
        """
        prompt = self.config["prompt"]
        user = prompt["user"].replace("{question}", question.strip())
        if self.with_retrieval:
            user = user.replace("{documents}", self.format_documents(contexts or []))
        if self.config.get("merge_system"):
            return [{"role": "user", "content": prompt["system"].rstrip() + "\n\n" + user}]
        return [{"role": "system", "content": prompt["system"]}, {"role": "user", "content": user}]

    def request_params(self) -> dict:
        """Параметры запроса сверх ``messages``: модель, температура, seed, бюджет, стоп-строки, ``extra_body``."""
        params: dict[str, Any] = {
            "model": self.model_id,
            "temperature": float(self.config.get("temperature", 0.0)),
            "seed": int(self.config["seed"]),
            "max_tokens": int(self.config.get("max_tokens", 2048)),
        }
        if self.config.get("stop"):
            params["stop"] = list(self.config["stop"])
        if self.config.get("extra_body"):
            params["extra_body"] = dict(self.config["extra_body"])
        return params

    def _complete(self, messages: list[dict]):
        """Запрос с повторами: таймаут — ``timeout_retries`` раз (по умолчанию один) без паузы; 5xx, 429 и обрыв
        соединения — ``max_retries`` раз с паузой 5, 15, 45 с; прочие 4xx — без повтора. Счётчики независимы."""
        from openai import APIConnectionError, APIStatusError, APITimeoutError

        max_retries = int(self.config.get("max_retries", 3))
        timeout_retries = int(self.config.get("timeout_retries", 1))
        params = self.request_params()
        n_timeouts = n_errors = 0
        while True:
            try:
                return self.client().chat.completions.create(messages=messages, **params)
            except APITimeoutError:  # подкласс APIConnectionError: проверяется первым
                n_timeouts += 1
                if n_timeouts > timeout_retries:
                    raise
                continue  # таймаут уже занял timeout_s — повтор без паузы
            except APIConnectionError as exc:
                error: Exception = exc
            except APIStatusError as exc:
                if exc.status_code < 500 and exc.status_code != 429:
                    raise
                error = exc
            n_errors += 1
            if n_errors > max_retries:
                raise error
            time.sleep(5 * 3 ** (n_errors - 1))

    def answer(self, question: str, question_id: str | None = None) -> SystemOutput:
        r"""Вычисляет $g_\ell(q)$ (или $g_\ell(q, \rho(q))$) при ``temperature = 0`` и фиксированном ``seed``.

        Цитаты ``[webpage_id]`` дают $\hat S$; для ``retriever: none`` $\hat S = \varnothing$
        (найденные в ответе скобки сохраняются в ``raw`` для разбора). ``answer`` — ``None`` при отказе
        и при сбое (класс сбоя — ``raw['failure']``).
        """
        from code.eval.metrics_citation import parse_bracket_citations
        from .abstention import detect_abstention

        contexts = self.contexts_for(question_id)
        messages = self.build_messages(question, contexts)
        started = time.perf_counter()
        resp = self._complete(messages)
        latency = time.perf_counter() - started
        payload = resp.model_dump()
        choice = payload["choices"][0]
        message = choice.get("message") or {}
        content = message.get("content") or ""
        reasoning = message.get("reasoning_content")
        if self.config.get("fail_fast_on_unknown_model", True) and not model_matches(
                resp.model, self.model_id, self.config.get("path_regex")):
            raise UnknownModelError(
                f"{self.system_id}: ожидалась модель {self.model_id!r}, ответ пришёл от {resp.model!r}"
            )
        parsed = classify_output(content, reasoning, choice.get("finish_reason"),
                                 role_glue_guard=bool(self.config.get("role_glue_guard")))
        answer_text = parsed["answer_text"]
        failure = parsed["failure"]
        cited = [] if failure else parse_bracket_citations(answer_text)
        shown = [c.webpage_id for c in contexts]
        params = self.request_params()
        raw = {
            "content": content,
            "reasoning_content": reasoning,
            "answer_text": answer_text,
            "answer_source": parsed["source"],
            "failure": failure,
            "truncated": parsed["truncated"],
            "role_glue_cut": parsed["role_glue_cut"],
            "finish_reason": choice.get("finish_reason"),
            "usage": payload.get("usage"),
            "timings": payload.get("timings"),
            "system_fingerprint": payload.get("system_fingerprint"),
            "prompt_sha256": sha256_text(repr(messages)),
            "request_params": params | {"merge_system": bool(self.config.get("merge_system")),
                                        "role_glue_guard": bool(self.config.get("role_glue_guard"))},
            "parsed_citations": cited,
            "cited_not_shown": [i for i in cited if i not in shown],
        }
        if failure:
            answer = None
        else:
            answer = None if detect_abstention(answer_text) else answer_text
        return SystemOutput(
            answer=answer,
            cited_ids=set(cited) if self.with_retrieval else set(),
            raw=raw,
            model_reported=str(resp.model),
            retrieved_ids=shown,
            latency_s=round(latency, 3),
        )
