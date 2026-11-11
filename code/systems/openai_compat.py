r"""Открытые модели провайдера ИВ РАН через OpenAI-совместимый API (``kind: openai_compat``).

Два режима по полю ``retriever``:

* ``none`` — $f_0^{(\ell)}(q) = (g_\ell(q), \varnothing)$: «без поиска», модель отвечает
  из собственных знаний; $\hat S = \varnothing$, ``retrieved_ids = []``;
* ``cached_prod`` — $f_\rho^{(\ell)}(q) = g_\ell(q, \rho_{\mathrm{prod}}(q))$: в промпт подаётся
  та же выдача ретривера прода из ``RetrieverCache`` (контексты с номерами ``(N)``),
  что изолирует вклад модели от вклада ретривера.

Провайдер (llama-swap) тихо подменяет неизвестную модель, поэтому перед прогоном
снимается ``/v1/models`` и проверяется наличие ``model_id``; поле ``model`` каждого
ответа сверяется с запрошенным (fail-fast). llama.cpp за llama-swap возвращает в ``model``
путь к файлу весов (``/models/hf/Qwen3.8-27B-Q6_K.gguf`` на запрос ``Qwen3.8-27B``), поэтому
совпадением считается равенство имени файла без расширения запрошенному идентификатору либо
идентификатору с суффиксом квантования (``-Q6_K``, ``-q8_0``, ``-BF16``); любое другое имя — подмена.

Цитаты открытых систем — ``[webpage_id]``: в промпте каждый документ помечен своим
идентификатором, поэтому $\hat S$ берётся из ответа напрямую, без ``source_map``. Блок
рассуждений (``<think>…</think>``, в том числе незакрытый, и поле ``reasoning_content``)
в ответ не входит, но сохраняется в ``raw``.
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
SPECIAL_TOKEN = re.compile(r"<\|[^|<>]{1,40}\|>")
ANSWER_TAG = re.compile(r"</?answer>")
QUANT_SUFFIX = re.compile(r"(?i)^(?:i?q\d\w*|ud-i?q\d\w*|bf16|fp16|f16|f32)$")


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


def model_matches(reported: str | None, requested: str) -> bool:
    """Фактическая модель ответа совпадает с запрошенной (см. докстринг модуля)."""
    if not reported:
        return False
    if reported == requested:
        return True
    stem = Path(reported).name
    for ext in (".gguf", ".safetensors"):
        if stem.endswith(ext):
            stem = stem[: -len(ext)]
    if stem == requested:
        return True
    if stem.startswith(requested + "-"):
        return bool(QUANT_SUFFIX.match(stem[len(requested) + 1:]))
    return False


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class OpenAICompatSystem(System):
    r"""$f_0^{(\ell)}$ или $f_\rho^{(\ell)}$ в зависимости от ``retriever``.

    Конфигурация: ``system_id``, ``model_id``, ``retriever`` (``none`` | ``cached_prod``), ``k``,
    ``doc_max_chars``, ``base_url``, ``api_key``, ``temperature``, ``max_tokens``, ``seed``,
    ``prompt_version``, ``prompt`` (словарь ``system``/``user``/``document_template`` этой версии),
    ``timeout_s``, ``max_retries``, ``fail_fast_on_unknown_model``.
    """

    kind = "openai_compat"

    def __init__(self, config: Mapping[str, Any], retriever_cache: RetrieverCache | None = None) -> None:
        super().__init__(config)
        self.model_id: str = str(config["model_id"])
        self.retriever_cache = retriever_cache
        if config.get("retriever") == "cached_prod" and retriever_cache is None:
            raise ValueError(f"{self.system_id}: retriever=cached_prod требует RetrieverCache")
        self._client = None

    @property
    def with_retrieval(self) -> bool:
        return self.config.get("retriever") == "cached_prod"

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
        r"""Top-``k`` контекстов $\rho_{\mathrm{prod}}(q)$ из кэша; пустой список для $f_0^{(\ell)}$."""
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

        Для $f_0^{(\ell)}$ — системный промпт без контекста; для $f_\rho^{(\ell)}$ — документы,
        помеченные ``[webpage_id]``, и инструкция цитировать их. В обоих режимах разрешён ответ «Я не знаю.».
        """
        prompt = self.config["prompt"]
        user = prompt["user"].replace("{question}", question.strip())
        if self.with_retrieval:
            user = user.replace("{documents}", self.format_documents(contexts or []))
        return [{"role": "system", "content": prompt["system"]}, {"role": "user", "content": user}]

    def _complete(self, messages: list[dict]):
        from openai import APIConnectionError, APIStatusError, APITimeoutError

        attempts = int(self.config.get("max_retries", 3)) + 1
        for attempt in range(attempts):
            try:
                return self.client().chat.completions.create(
                    model=self.model_id,
                    messages=messages,
                    temperature=float(self.config.get("temperature", 0.0)),
                    seed=int(self.config["seed"]),
                    max_tokens=int(self.config.get("max_tokens", 2048)),
                )
            except (APITimeoutError, APIConnectionError) as exc:
                error = exc
            except APIStatusError as exc:
                if exc.status_code < 500 and exc.status_code != 429:
                    raise
                error = exc
            if attempt + 1 < attempts:
                time.sleep(5 * 3 ** attempt)
        raise error

    def answer(self, question: str, question_id: str | None = None) -> SystemOutput:
        r"""Вычисляет $g_\ell(q)$ (или $g_\ell(q, \rho_{\mathrm{prod}}(q))$) при ``temperature = 0`` и фиксированном ``seed``.

        Цитаты ``[webpage_id]`` дают $\hat S$; для ``retriever: none`` $\hat S = \varnothing$
        (найденные в ответе скобки сохраняются в ``raw`` для разбора). ``answer`` — ``None`` при отказе.
        """
        from code.eval.metrics_citation import parse_bracket_citations
        from .prod_api import detect_abstention

        contexts = self.contexts_for(question_id)
        messages = self.build_messages(question, contexts)
        started = time.perf_counter()
        resp = self._complete(messages)
        latency = time.perf_counter() - started
        payload = resp.model_dump()
        choice = payload["choices"][0]
        message = choice.get("message") or {}
        content = message.get("content") or ""
        answer_text = strip_reasoning(content)
        if self.config.get("fail_fast_on_unknown_model", True) and not model_matches(resp.model, self.model_id):
            raise UnknownModelError(
                f"{self.system_id}: ожидалась модель {self.model_id!r}, ответ пришёл от {resp.model!r}"
            )
        cited = parse_bracket_citations(answer_text)
        shown = [c.webpage_id for c in contexts]
        raw = {
            "content": content,
            "reasoning_content": message.get("reasoning_content"),
            "answer_text": answer_text,
            "finish_reason": choice.get("finish_reason"),
            "usage": payload.get("usage"),
            "timings": payload.get("timings"),
            "system_fingerprint": payload.get("system_fingerprint"),
            "prompt_sha256": sha256_text(repr(messages)),
            "parsed_citations": cited,
            "cited_not_shown": [i for i in cited if i not in shown],
        }
        return SystemOutput(
            answer=None if detect_abstention(answer_text) else answer_text,
            cited_ids=set(cited) if self.with_retrieval else set(),
            raw=raw,
            model_reported=str(resp.model),
            retrieved_ids=shown,
            latency_s=round(latency, 3),
        )
