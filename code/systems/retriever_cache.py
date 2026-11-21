r"""Кэш выдачи ретривера прода $\rho_{\mathrm{prod}}(q)$ для систем $f_\rho^{(\ell)}$.

При прогоне $f_{\mathrm{prod}}$ для каждого вопроса $q_i$ сохраняется ранжированный список
контекстов (идентификатор документа, оценка близости, текст фрагмента). Системы
$f_\rho^{(\ell)}(q) = g_\ell(q, \rho_{\mathrm{prod}}(q))$ читают его вместо повторного поиска,
поэтому все модели видят одинаковый контекст и различие в $Q(f)$ относится к модели.

Формат — JSONL, одна строка на вопрос: ``{"question_id": ..., "retrieved_at": ..., "contexts": [...]}``;
хранится в ``results/runs/_retriever_cache/`` (каталог ``results/runs/`` не коммитится).

Читается и формат топ-20 разметки (``code.annotation.retrieve_topk``,
``data/_cache/retrieval/{main,pilot}_top20.jsonl``): ``{"position_id": ..., "results": [{"rank",
"webpage_id", "score", "snippet_zh", "snippet_ru", "uri", "published_at", "source", ...}]}``; ключ —
``position_id``, текст контекста — фрагмент оригинала ``snippet_zh`` (так его видит генератор прода).
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, fields
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, Sequence


@dataclass(frozen=True)
class RetrievedContext:
    r"""Один элемент выдачи $\rho_{\mathrm{prod}}(q)$."""

    rank: int              # позиция в выдаче, с 1
    webpage_id: int        # $\iota \in \mathcal{I}$
    score: float           # косинусная близость фрагмента к вопросу
    text: str              # текст фрагмента (перевод), подаётся в промпт
    urn_uuid: str | None = None
    uri: str | None = None
    published_at: str | None = None
    source: str | None = None
    origin: str = "qdrant"  # qdrant | searchapi | oracle

    def to_dict(self) -> dict:
        return asdict(self)


class RetrieverCache:
    r"""Хранилище $\{q_i \mapsto \rho_{\mathrm{prod}}(q_i)\}$ в JSONL с индексом в памяти.

    ``path`` — один файл или список файлов (например, топ-20 основного раунда и пилота); при
    повторе ключа побеждает первая встреченная запись. ``put`` дописывает в первый файл.
    """

    _CONTEXT_FIELDS = tuple(f.name for f in fields(RetrievedContext))

    def __init__(self, path: str | Path | Sequence[str | Path]) -> None:
        paths = [path] if isinstance(path, (str, Path)) else list(path)
        self.paths = [Path(p) for p in paths]
        self.path = self.paths[0]
        self._index: dict[str, list[RetrievedContext]] | None = None

    @classmethod
    def _from_topk_result(cls, item: dict) -> RetrievedContext:
        return RetrievedContext(
            rank=int(item["rank"]),
            webpage_id=int(item["webpage_id"]),
            score=float(item.get("score") or 0.0),
            text=str(item.get("snippet_zh") or item.get("text") or ""),
            uri=item.get("uri"),
            published_at=item.get("published_at"),
            source=item.get("source"),
        )

    @classmethod
    def _parse_line(cls, record: dict) -> tuple[str, list[RetrievedContext]]:
        if "results" in record:  # формат топ-20 разметки
            key = str(record.get("position_id") or record.get("question_id"))
            contexts = [cls._from_topk_result(r) for r in record["results"]]
        else:
            key = str(record["question_id"])
            contexts = [RetrievedContext(**{k: v for k, v in c.items() if k in cls._CONTEXT_FIELDS})
                        for c in record["contexts"]]
        return key, sorted(contexts, key=lambda c: c.rank)

    def load(self) -> None:
        """Читает файл кэша в память (пустой кэш при отсутствии файла)."""
        index: dict[str, list[RetrievedContext]] = {}
        for path in self.paths:
            if not path.exists():
                continue
            with path.open(encoding="utf-8") as fh:
                for line in fh:
                    if line.strip():
                        key, contexts = self._parse_line(json.loads(line))
                        index.setdefault(key, contexts)
        self._index = index

    def _ensure(self) -> dict[str, list[RetrievedContext]]:
        if self._index is None:
            self.load()
        assert self._index is not None
        return self._index

    def get(self, question_id: str) -> list[RetrievedContext] | None:
        r"""Возвращает $\rho_{\mathrm{prod}}(q_i)$ или ``None``, если вопрос ещё не кэширован."""
        return self._ensure().get(str(question_id))

    def put(self, question_id: str, contexts: Iterable[RetrievedContext]) -> None:
        """Дописывает выдачу для вопроса в файл и индекс (идемпотентно по ``question_id``)."""
        index = self._ensure()
        key = str(question_id)
        if key in index:
            return
        contexts = sorted(contexts, key=lambda c: c.rank)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        record = {
            "question_id": key,
            "retrieved_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "contexts": [c.to_dict() for c in contexts],
        }
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
        index[key] = list(contexts)

    def top_k(self, question_id: str, k: int) -> list[RetrievedContext]:
        """Первые ``k`` контекстов выдачи; ``KeyError``, если вопроса нет в кэше."""
        contexts = self.get(question_id)
        if contexts is None:
            raise KeyError(f"нет выдачи ретривера для {question_id!r} в {', '.join(map(str, self.paths))}")
        return contexts[:k]

    def ranked_ids(self, question_id: str, k: int | None = None) -> list[int]:
        r"""Ранжированный список ``webpage_id`` (top-$k$) — вход метрик Hit@K, Recall@K, MRR, nDCG@K."""
        contexts = self.get(question_id) or []
        return [c.webpage_id for c in (contexts if k is None else contexts[:k])]

    def coverage(self, question_ids: Iterable[str]) -> float:
        """Доля вопросов Golden Set, для которых кэш заполнен (должна быть 1 перед прогоном $f_\\rho^{(\\ell)}$)."""
        ids = [str(q) for q in question_ids]
        if not ids:
            return 0.0
        index = self._ensure()
        return sum(1 for q in ids if index.get(q)) / len(ids)
