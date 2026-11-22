r"""Проверка гипотезы об обрезке эмбеддингов индекса: 128 или 512 токенов на фрагмент.

Конфигурация модели ``distiluse-base-multilingual-cased-v2`` по умолчанию задаёт ``max_seq_length = 128`` (включая
служебные токены). Китайский текст токенизируется примерно по символу, медианный фрагмент индекса — 237 символов,
поэтому при настройке по умолчанию заметная часть текста фрагмента в вектор не попадает. Если индексатор
промышленной системы (``rag_module.py``, вне репозитория) настройку не менял, векторы коллекции Qdrant совпадут
с локальными при длине 128, а не 512.

Проверка (только чтение индекса):

1. выборка ``point_id`` из закэшированных топ-20 (``data/_cache/retrieval/{main,pilot}_top20.jsonl``) — $n$ точек
   с наименьшим $\mathrm{sha256}(\text{seed}{:}\text{point\_id})$, либо список из файла ``--point-ids``;
2. векторы этих точек и текст фрагмента из payload ``chunk`` — ``QdrantClient.retrieve`` с ``with_vectors``
   (коллекция — ``QDRANT_COLLECTION`` или ``code.annotation.corpus.DEFAULT_COLLECTION``); если в payload текста нет,
   берётся фрагмент из кэша топ-20 (обрезан до 300 символов, столбец ``text_source``);
3. те же тексты кодируются локально при ``max_seq_length`` 128 и 512; для каждой точки — число токенов фрагмента
   (со служебными) и косинус сохранённого вектора с локальным при каждой длине (косинус не зависит от нормировки,
   которую Qdrant применяет к векторам коллекции с косинусной метрикой).

Различают настройки только фрагменты длиннее 128 токенов (подмножество ``long``): у коротких (``short``) векторы
при обеих длинах одинаковы, и они служат контролем того, что локальная модель и текст совпадают с индексатором.
Настройка воспроизводит индекс (``reproduces = 1``), если медианный косинус на длинных фрагментах не ниже
$1 - \mathrm{tol}$, $\mathrm{tol} = 10^{-3}$ (запас на арифметику другой платформы), и только она: если порог
проходят несколько длин (фрагменты лишь немного длиннее 128 токенов), проверка настройки не различает и
``reproduces = 0`` у всех. Если ни одна настройка не воспроизводит индекс, а косинусы на коротких фрагментах тоже
ниже порога, индексатор кодировал другой текст (например, с заголовком) или другой моделью — гипотеза об обрезке
этой проверкой не решается.

Выход: ``results/prelim/embedding_truncation.csv`` — статистика косинусов (среднее, медиана, минимум, 5-й
перцентиль, доля не ниже $1 - \mathrm{tol}$) по подмножествам и настройкам; ``results/prelim/
embedding_truncation_points.csv`` — по точкам (``point_id``, документ, номер фрагмента, длины, косинусы, без
текстов); манифест ``results/prelim/embedding_truncation_manifest.json`` (модель и коммит из локального кэша,
коллекция, параметры, sha256 входов и выходов; адрес и учётные данные Qdrant не записываются).

Нужны туннель к Qdrant (``QDRANT_HOST``, ``QDRANT_PORT`` в ``.env``) и модель (первый запуск скачивает её);
запуск: ``python -m code.prelim.check_truncation [--n 200]``.
"""

from __future__ import annotations

import argparse
import hashlib
import math
import sys
from pathlib import Path
from typing import Iterable, Mapping, Protocol, Sequence

import numpy as np

from code import REPO_ROOT
from code.annotation.corpus import CHUNK_BITS, webpage_id_of
from code.audit.common import write_csv
from code.prelim import RESULTS_DIR
from code.prelim.oracle_contexts import SEED, TOP20, hf_snapshot, read_jsonl, rel, write_manifest

DEFAULT_MODEL = "sentence-transformers/distiluse-base-multilingual-cased-v2"
LENGTHS = (128, 512)
N_SAMPLE = 200
TOL = 1e-3
RETRIEVE_BATCH = 256
SUMMARY_CSV = RESULTS_DIR / "embedding_truncation.csv"
POINTS_CSV = RESULTS_DIR / "embedding_truncation_points.csv"
MANIFEST_PATH = RESULTS_DIR / "embedding_truncation_manifest.json"
COMMAND = "python -m code.prelim.check_truncation"
PACKAGES = ("numpy", "torch", "transformers", "sentence-transformers", "huggingface-hub", "qdrant-client")


class Embedder(Protocol):
    """Локальный кодировщик: векторы при заданной длине и число токенов текста (со служебными)."""

    def encode(self, texts: Sequence[str], max_seq_length: int) -> np.ndarray: ...

    def n_tokens(self, texts: Sequence[str]) -> list[int]: ...


class SentenceTransformerEmbedder:
    """Модель SentenceTransformers; ``max_seq_length`` выставляется перед каждым кодированием."""

    def __init__(self, model_name: str = DEFAULT_MODEL, *, revision: str | None = None, device: str | None = "cpu",
                 batch_size: int = 32) -> None:
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(model_name, revision=revision, device=device)
        self.default_max_seq_length = int(self.model.max_seq_length)
        self.batch_size = batch_size

    def encode(self, texts: Sequence[str], max_seq_length: int) -> np.ndarray:
        self.model.max_seq_length = int(max_seq_length)
        out = self.model.encode(list(texts), batch_size=self.batch_size, convert_to_numpy=True,
                                normalize_embeddings=False, show_progress_bar=False)
        return np.asarray(out, dtype=np.float64)

    def n_tokens(self, texts: Sequence[str]) -> list[int]:
        enc = self.model.tokenizer(list(texts), add_special_tokens=True, truncation=False, verbose=False)
        return [len(ids) for ids in enc["input_ids"]]


def cached_points(paths: Sequence[Path] = TOP20) -> dict[int, dict]:
    """Точки закэшированных топ-20: ``point_id`` → ``webpage_id`` и фрагмент ``snippet_zh`` (≤ 300 символов)."""
    out: dict[int, dict] = {}
    for path in paths:
        for row in read_jsonl(path):
            for h in row.get("results") or []:
                if h.get("point_id") is not None:
                    out.setdefault(int(h["point_id"]), {"webpage_id": int(h["webpage_id"]),
                                                        "snippet_zh": h.get("snippet_zh") or ""})
    return out


def sample_point_ids(point_ids: Iterable[int], n: int = N_SAMPLE, seed: int = SEED) -> list[int]:
    r"""$n$ точек с наименьшим $\mathrm{sha256}(\text{seed}{:}\text{point\_id})$, по возрастанию ``point_id``:
    выборка не зависит от порядка файлов и версий библиотек."""
    ids = {int(p) for p in point_ids}
    return sorted(sorted(ids, key=lambda p: hashlib.sha256(f"{seed}:{p}".encode("utf-8")).hexdigest())[:n])


def fetch_stored(client, collection: str, point_ids: Sequence[int], vector_name: str | None = None,
                 batch_size: int = RETRIEVE_BATCH) -> dict[int, dict]:
    """Векторы и тексты точек Qdrant (только чтение: ``retrieve`` с ``with_vectors``): ``point_id`` →
    ``{"vector": np.ndarray или None, "text": payload["chunk"] или None}``. Точек, которых нет в коллекции,
    в ответе нет."""
    ids = [int(p) for p in point_ids]
    out: dict[int, dict] = {}
    for start in range(0, len(ids), batch_size):
        records = client.retrieve(collection_name=collection, ids=ids[start:start + batch_size],
                                  with_payload=["chunk"], with_vectors=[vector_name] if vector_name else True)
        for rec in records:
            vec = rec.vector
            if isinstance(vec, Mapping):
                if vector_name is not None:
                    vec = vec.get(vector_name)
                elif len(vec) == 1:
                    vec = next(iter(vec.values()))
                else:
                    raise ValueError(f"у точки {rec.id} несколько векторов ({', '.join(vec)}): задайте --vector-name")
            out[int(rec.id)] = {"vector": None if vec is None else np.asarray(vec, dtype=np.float64),
                                "text": (rec.payload or {}).get("chunk")}
    return out


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
    return float(np.dot(a, b) / (na * nb)) if na and nb else math.nan


POINT_FIELDS = ("point_id", "webpage_id", "chunk", "status", "text_source", "n_chars", "n_tokens")


def compare(point_ids: Sequence[int], stored: Mapping[int, Mapping], cached: Mapping[int, Mapping],
            embedder: Embedder, lengths: Sequence[int] = LENGTHS) -> list[dict]:
    """Строка на точку: документ и номер фрагмента, статус (``ok`` | ``missing`` — точки нет в коллекции |
    ``no_vector`` | ``no_text``), источник текста, длина в символах и токенах, косинус сохранённого вектора с
    локальным при каждой длине (``cos_<L>``) и длина с наибольшим косинусом (``best``; ``tie`` — расхождение
    меньше $10^{-6}$)."""
    fields = (*POINT_FIELDS, *(f"cos_{n}" for n in lengths), "best")
    rows, texts, ok = [], [], []
    for pid in point_ids:
        row = dict.fromkeys(fields, "") | {"point_id": int(pid), "webpage_id": webpage_id_of(int(pid)),
                                           "chunk": int(pid) & ((1 << CHUNK_BITS) - 1)}
        rows.append(row)
        s = stored.get(int(pid))
        if s is None or s.get("vector") is None:
            row["status"] = "missing" if s is None else "no_vector"
            continue
        text, source = s.get("text"), "payload"
        if not text:
            text, source = (cached.get(int(pid)) or {}).get("snippet_zh") or "", "snippet"
        if not text:
            row["status"] = "no_text"
            continue
        row |= {"status": "ok", "text_source": source, "n_chars": len(text)}
        texts.append(text)
        ok.append(row)
    if not ok:
        return rows
    for row, n in zip(ok, embedder.n_tokens(texts)):
        row["n_tokens"] = int(n)
    vectors = {n: np.asarray(embedder.encode(texts, n), dtype=np.float64) for n in lengths}
    for j, row in enumerate(ok):
        cos = {n: cosine(np.asarray(stored[row["point_id"]]["vector"]), vectors[n][j]) for n in lengths}
        for n, c in cos.items():
            row[f"cos_{n}"] = round(c, 6)
        best = max(lengths, key=lambda n: cos[n])
        row["best"] = "tie" if max(cos.values()) - min(cos.values()) < 1e-6 else best
    return rows


def _stat(values: np.ndarray, fn) -> float | str:
    return round(float(fn(values)), 6) if len(values) else ""


def summarize(rows: Sequence[Mapping], lengths: Sequence[int] = LENGTHS, tol: float = TOL) -> tuple[list[dict], str]:
    """Статистика косинусов по подмножествам (``all``, ``long`` — длиннее наименьшей длины, ``short``) и длинам,
    и вывод одной строкой (см. докстринг модуля)."""
    ok = [r for r in rows if r["status"] == "ok"]
    shortest = min(lengths)
    subsets = {"all": ok, "long": [r for r in ok if int(r["n_tokens"]) > shortest],
               "short": [r for r in ok if int(r["n_tokens"]) <= shortest]}
    out = []
    for name, members in subsets.items():
        for n in lengths:
            v = np.array([float(r[f"cos_{n}"]) for r in members], dtype=float)
            v = v[np.isfinite(v)]
            out.append({"subset": name, "max_seq_length": n, "n": len(v), "mean": _stat(v, np.mean),
                        "median": _stat(v, np.median), "min": _stat(v, np.min),
                        "p05": _stat(v, lambda x: np.percentile(x, 5)),
                        "share_reproduced": _stat(v, lambda x: np.mean(x >= 1 - tol)), "tol": tol, "reproduces": 0})
    long_rows = [o for o in out if o["subset"] == "long" and o["n"]]
    if not ok:
        return out, "нет точек с вектором и текстом: проверка не проведена"
    if not long_rows:
        return out, f"нет фрагментов длиннее {shortest} токенов: настройки неразличимы"
    best = max(long_rows, key=lambda o: o["median"])
    if best["median"] < 1 - tol:
        return out, (f"ни одна длина не воспроизводит индекс: наибольший медианный косинус на длинных фрагментах "
                     f"{best['median']} при max_seq_length = {best['max_seq_length']}")
    passing = [o for o in long_rows if o["median"] >= 1 - tol]
    if len(passing) > 1:
        return out, (f"проверка не различает настройки: медианный косинус на длинных фрагментах не ниже 1 − tol при "
                     f"max_seq_length = {', '.join(str(o['max_seq_length']) for o in passing)}")
    best["reproduces"] = 1
    return out, (f"индекс воспроизводит max_seq_length = {best['max_seq_length']}: медианный косинус на "
                 f"{best['n']} длинных фрагментах {best['median']}")


def run(*, client=None, collection: str | None = None, embedder: Embedder | None = None,
        point_ids: Sequence[int] | None = None, n: int = N_SAMPLE, seed: int = SEED,
        lengths: Sequence[int] = LENGTHS, tol: float = TOL, model: str = DEFAULT_MODEL, revision: str | None = None,
        device: str | None = "cpu", vector_name: str | None = None, top20: Sequence[Path] = TOP20,
        summary_csv: Path = SUMMARY_CSV, points_csv: Path = POINTS_CSV, manifest: Path = MANIFEST_PATH,
        command: str = COMMAND) -> tuple[list[dict], str]:
    """Выборка точек, векторы из Qdrant, локальное кодирование, таблицы и манифест; ``client`` и ``embedder``
    подменяются в тестах. Сначала читается индекс (без туннеля — ошибка до загрузки модели)."""
    cached = cached_points(top20)
    ids = sorted({int(p) for p in point_ids}) if point_ids else sample_point_ids(cached, n, seed)
    if not ids:
        raise SystemExit("нет точек для проверки: пустая выборка и пустой список --point-ids")
    if client is None:
        from code.annotation.corpus import connect_qdrant

        client, default_collection = connect_qdrant()
        collection = collection or default_collection
    if not collection:
        raise ValueError("не задана коллекция Qdrant")
    stored = fetch_stored(client, collection, ids, vector_name)
    injected = embedder is not None
    embedder = embedder or SentenceTransformerEmbedder(model, revision=revision, device=device)
    rows = compare(ids, stored, cached, embedder, lengths)
    summary, verdict = summarize(rows, lengths, tol)
    write_csv(summary, summary_csv)
    write_csv(rows, points_csv)
    params = {"embedder": "injected" if injected else "sentence_transformers.SentenceTransformer", "model": model,
              "revision": revision, "snapshot": None if injected else hf_snapshot(model, revision),
              "default_max_seq_length": getattr(embedder, "default_max_seq_length", None),
              "collection": collection, "vector_name": vector_name, "lengths": list(lengths), "tol": tol,
              "sample": "given" if point_ids else {"n": n, "seed": seed}, "device": device}
    status = {s: sum(r["status"] == s for r in rows) for s in ("ok", "missing", "no_vector", "no_text")}
    write_manifest(manifest, "embedding_truncation", command, params, [(Path(p), False) for p in top20],
                   [(Path(summary_csv), True), (Path(points_csv), True)],
                   counts={"points": len(rows), **status, "verdict": verdict}, packages=PACKAGES)
    return summary, verdict


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog=COMMAND, description=__doc__.splitlines()[0])
    parser.add_argument("--n", type=int, default=N_SAMPLE, help="точек в выборке")
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--point-ids", type=Path, default=None, help="файл с point_id по одному в строке вместо выборки")
    parser.add_argument("--lengths", type=int, nargs="+", default=list(LENGTHS))
    parser.add_argument("--tol", type=float, default=TOL)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--revision", default=None)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--collection", default=None, help="по умолчанию QDRANT_COLLECTION или имя коллекции из docs")
    parser.add_argument("--vector-name", default=None, help="имя вектора, если в коллекции именованные векторы")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    args = build_parser().parse_args(argv)
    ids = None
    if args.point_ids is not None:
        path = args.point_ids if args.point_ids.is_absolute() else REPO_ROOT / args.point_ids
        ids = [int(line) for line in path.read_text(encoding="utf-8").split() if line.strip()]
    summary, verdict = run(collection=args.collection, point_ids=ids, n=args.n, seed=args.seed,
                           lengths=args.lengths, tol=args.tol, model=args.model, revision=args.revision,
                           device=args.device, vector_name=args.vector_name, command=" ".join([COMMAND, *argv]))
    for row in summary:
        print(", ".join(f"{k}={v}" for k, v in row.items()))
    print(verdict)
    print(f"таблицы: {rel(SUMMARY_CSV)}, {rel(POINTS_CSV)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
