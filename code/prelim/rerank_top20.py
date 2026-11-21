r"""Переранжирование топ-20 ретривера кросс-энкодером: потолок дешёвого исправления поиска.

Кандидаты — те же 20 документов топ-20 вопроса (``data/_cache/retrieval/{main,pilot}_top20.jsonl``,
``code.annotation.retrieve_topk``: объединение поиска по русской, английской и китайской формулировкам), поэтому
Hit@20 не меняется, а Hit@5 после переранжирования не превышает Hit@20 до него (на 263 записях $G^+$: 36,5 % для
$S^*_i$, 24,7 % для документа-источника). Кросс-энкодер (по умолчанию ``BAAI/bge-reranker-v2-m3`` через
``sentence_transformers.CrossEncoder``) оценивает пары «русский вопрос эталона — китайский фрагмент ``snippet_zh``»
(не длиннее 300 символов, как в промпте $f_\rho^{(\ell)}$); кандидаты упорядочиваются по убыванию оценки, при
равенстве — по исходному рангу.

Hit@K ($K \in \{1, 3, 5, 10, 20\}$) и MRR из ``code.eval.metrics_retrieval`` считаются до и после
переранжирования для $S^*_i$ и для $\{\iota_{\text{исх}}\}$ (``webpage_id`` черновика, как в
``code.annotation.golden_report``), по всем записям, по разбиению (test/dev) и по региону. Интервалы — 95%-е
перцентильные бутстреп-интервалы по записям ($B = 10^4$, seed 20260917); выборки записей общие для значений
до и после, поэтому интервал разности парный. ``n_up``/``n_down`` — записи, где метрика выросла/упала.
Дополнительные документы $S^*_i$ аннотаторы брали из того же топ-20, поэтому метрики по $S^*_i$ — оценка сверху;
чище метрика по документу-источнику.

Это диагностика, а не новая система: $\rho_{\mathrm{prod}}$ и контексты $f_\rho^{(\ell)}$ не меняются.

Этапы, как в ``code.prelim.compute_retrieval``:

* ``score`` (нужны закрытый кэш топ-20 и модель; первый запуск скачивает её с Hugging Face) пишет
  ``results/prelim/rerank_top20_scores.csv`` — позиция, исходный ранг, ``webpage_id``, исходное сходство, оценка
  кросс-энкодера, новый ранг (без текстов);
* ``metrics`` считает по этой таблице и открытым файлам эталона ``results/prelim/rerank_retrieval.csv``, поэтому
  повторяется без доступа к кэшу и модели.

Манифест ``results/prelim/rerank_manifest.json``: модель и коммит из локального кэша Hugging Face, параметры,
sha256 входов и выходов. Запуск: ``python -m code.prelim.rerank_top20 [--stage score|metrics|all] [--device mps]``.
"""

from __future__ import annotations

import argparse
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Callable, Mapping, Sequence

import numpy as np

from code import REPO_ROOT
from code.audit.common import read_csv, write_csv
from code.prelim import RESULTS_DIR
from code.prelim.oracle_contexts import DRAFTS, GOLDEN_DIR, SEED, TOP20, answerable_items, hf_snapshot, write_manifest

DEFAULT_MODEL = "BAAI/bge-reranker-v2-m3"
SCORES_CSV = RESULTS_DIR / "rerank_top20_scores.csv"
RETRIEVAL_CSV = RESULTS_DIR / "rerank_retrieval.csv"
MANIFEST_PATH = RESULTS_DIR / "rerank_manifest.json"
COMMAND = "python -m code.prelim.rerank_top20"
KS = (1, 3, 5, 10, 20)
METRICS = (*(f"hit@{k}" for k in KS), "mrr")
TARGETS = ("S*", "source")
B = 10_000
MAX_LENGTH = 512      # токенов на пару: вопрос и фрагмент ≤ 300 символов помещаются целиком
BATCH_SIZE = 16
PACKAGES = ("numpy", "torch", "transformers", "sentence-transformers", "huggingface-hub")

Scorer = Callable[[Sequence[tuple[str, str]]], Sequence[float]]


def cross_encoder_scorer(model_name: str = DEFAULT_MODEL, *, revision: str | None = None,
                         max_length: int = MAX_LENGTH, batch_size: int = BATCH_SIZE,
                         device: str | None = None) -> Scorer:
    """Оценщик пар (вопрос, фрагмент) на ``sentence_transformers.CrossEncoder``. Для ``bge-reranker-v2-m3``
    оценка — сигмоида логита релевантности; порядок кандидатов от монотонного преобразования не зависит."""
    from sentence_transformers import CrossEncoder

    model = CrossEncoder(model_name, revision=revision, max_length=max_length, device=device)

    def score(pairs: Sequence[tuple[str, str]]) -> list[float]:
        out = model.predict([(q, d) for q, d in pairs], batch_size=batch_size, show_progress_bar=False)
        return [float(s) for s in np.asarray(out, dtype=float).reshape(-1)]

    return score


def rerank(question: str, results: Sequence[Mapping], scorer: Scorer) -> list[dict]:
    """Строки таблицы оценок одного вопроса в исходном порядке: исходный ранг, ``webpage_id``, исходное сходство,
    оценка кросс-энкодера и новый ранг (по убыванию оценки, при равенстве — по исходному рангу)."""
    hits = sorted(results, key=lambda h: int(h["rank"]))
    scores = [float(s) for s in scorer([(question, str(h.get("snippet_zh") or "")) for h in hits])]
    if len(scores) != len(hits) or not all(math.isfinite(s) for s in scores):
        raise ValueError(f"оценщик вернул {len(scores)} оценок на {len(hits)} пар или нечисловые значения")
    order = sorted(range(len(hits)), key=lambda j: (-scores[j], int(hits[j]["rank"])))
    new_rank = {j: r for r, j in enumerate(order, 1)}
    return [{"rank": int(h["rank"]), "webpage_id": int(h["webpage_id"]), "score": float(h.get("score") or 0.0),
             "rerank_score": round(scores[j], 6), "rerank_rank": new_rank[j]} for j, h in enumerate(hits)]


def score_items(items: Sequence[Mapping], scorer: Scorer, log: bool = True) -> list[dict]:
    """Таблица оценок по записям (``answerable_items`` с топ-20); одна строка на кандидата."""
    rows = []
    for n, it in enumerate(items, 1):
        rows += [{"position_id": it["position_id"], **r} for r in rerank(it["question_ru"], it["top20"]["results"],
                                                                         scorer)]
        if log:
            print(f"[{n}/{len(items)}] {it['position_id']}", file=sys.stderr)
    return rows


def ranked_lists(rows: Sequence[Mapping]) -> dict[str, tuple[list[int], list[int]]]:
    """``position_id`` → (список ``webpage_id`` по исходному рангу, список по новому рангу)."""
    by: dict[str, list[Mapping]] = defaultdict(list)
    for r in rows:
        by[str(r["position_id"])].append(r)
    return {pid: ([int(r["webpage_id"]) for r in sorted(v, key=lambda r: int(r["rank"]))],
                  [int(r["webpage_id"]) for r in sorted(v, key=lambda r: int(r["rerank_rank"]))])
            for pid, v in by.items()}


def item_metrics(ranked_ids: Sequence[int], relevant: set[int]) -> dict[str, float | None]:
    """Hit@K и MRR одной выдачи (``code.eval.metrics_retrieval``)."""
    from code.eval.metrics_retrieval import hit_at_k, mrr

    out: dict[str, float | None] = {f"hit@{k}": hit_at_k(ranked_ids, relevant, k) for k in KS}
    out["mrr"] = mrr(ranked_ids, relevant)
    return out


def paired_bootstrap(before: Sequence[float], after: Sequence[float], B: int = B, seed: int = SEED) -> dict:
    r"""Средние до и после, разность и их 95%-е перцентильные бутстреп-интервалы. Выборки записей (матрица
    индексов $B \times n$ из ``numpy.random.default_rng(seed)``) общие для обеих величин, поэтому интервал
    разности парный; при одном ``seed`` и одном $n$ выборки совпадают для всех метрик группы."""
    b, a = np.asarray(before, dtype=float), np.asarray(after, dtype=float)
    n = len(b)
    if n == 0:
        return {name: math.nan for name in ("before", "after", "delta", "before_ci_low", "before_ci_high",
                                            "after_ci_low", "after_ci_high", "delta_ci_low", "delta_ci_high")}
    idx = np.random.default_rng(seed).integers(0, n, size=(B, n))
    mb, ma = b[idx].mean(axis=1), a[idx].mean(axis=1)
    out = {"before": float(b.mean()), "after": float(a.mean()), "delta": float(a.mean() - b.mean())}
    for name, sample in (("before", mb), ("after", ma), ("delta", ma - mb)):
        out[f"{name}_ci_low"] = float(np.percentile(sample, 2.5))
        out[f"{name}_ci_high"] = float(np.percentile(sample, 97.5))
    return out


def summarize(items: Sequence[Mapping], ranked: Mapping[str, tuple[list[int], list[int]]], B: int = B,
              seed: int = SEED) -> list[dict]:
    """Строки ``rerank_retrieval.csv``: группа (все, разбиение, регион) × цель ($S^*_i$, источник) × метрика."""
    per = []
    for it in items:
        lists = ranked.get(it["position_id"])
        if lists is None:
            continue
        for target, relevant in (("S*", set(it["s_star"])), ("source", {int(it["source"])})):
            per.append({"split": it["split"], "region": it["region"], "target": target,
                        "before": item_metrics(lists[0], relevant), "after": item_metrics(lists[1], relevant)})
    groups = [("all", "all")]
    for field in ("split", "region"):
        groups += [(field, v) for v in sorted({p[field] for p in per})]
    rows = []
    for field, value in groups:
        for target in TARGETS:
            members = [p for p in per if p["target"] == target and (field == "all" or p[field] == value)]
            for metric in METRICS:
                before = [p["before"][metric] for p in members]
                after = [p["after"][metric] for p in members]
                s = paired_bootstrap(before, after, B, seed)
                rows.append({"group": field, "value": value, "target": target, "metric": metric, "n": len(members),
                             **{k: round(v, 6) for k, v in s.items()},
                             "n_up": sum(a > b for a, b in zip(after, before)),
                             "n_down": sum(a < b for a, b in zip(after, before))})
    return rows


def run(stage: str = "all", *, scorer: Scorer | None = None, model: str = DEFAULT_MODEL, revision: str | None = None,
        max_length: int = MAX_LENGTH, batch_size: int = BATCH_SIZE, device: str | None = None,
        limit: int | None = None, golden_dir: Path = GOLDEN_DIR, drafts: Sequence[Path] = DRAFTS,
        top20: Sequence[Path] = TOP20, scores_csv: Path = SCORES_CSV, retrieval_csv: Path = RETRIEVAL_CSV,
        manifest: Path = MANIFEST_PATH, B: int = B, seed: int = SEED, command: str = COMMAND) -> list[Path]:
    """Этапы ``score`` и/или ``metrics``; ``scorer`` подменяет кросс-энкодер (тесты, другая модель)."""
    golden_dir = Path(golden_dir)
    public = [(golden_dir / "golden_set.jsonl", True), (golden_dir / "positions.jsonl", True),
              *[(Path(p), True) for p in drafts]]
    paths: list[Path] = []
    if stage in ("score", "all"):
        items = answerable_items(golden_dir, drafts, top20)[:limit]
        injected = scorer is not None
        scorer = scorer or cross_encoder_scorer(model, revision=revision, max_length=max_length,
                                                batch_size=batch_size, device=device)
        rows = score_items(items, scorer)
        write_csv(rows, scores_csv)
        params = {"scorer": "injected" if injected else "sentence_transformers.CrossEncoder", "model": model,
                  "revision": revision, "snapshot": None if injected else hf_snapshot(model, revision),
                  "max_length": max_length, "batch_size": batch_size, "device": device, "limit": limit,
                  "query": "question.ru", "document": "snippet_zh", "ties": "исходный ранг"}
        write_manifest(manifest, "score", command, params, public + [(Path(p), False) for p in top20],
                       [(Path(scores_csv), True)], counts={"positions": len(items), "pairs": len(rows)},
                       packages=PACKAGES)
        paths.append(Path(scores_csv))
    if stage in ("metrics", "all"):
        items = answerable_items(golden_dir, drafts, None)
        ranked = ranked_lists(read_csv(scores_csv))
        missing = [it["position_id"] for it in items if it["position_id"] not in ranked]
        if missing:
            print(f"нет оценок для {len(missing)} из {len(items)} записей G+: метрики по остальным", file=sys.stderr)
        write_csv(summarize(items, ranked, B, seed), retrieval_csv)
        write_manifest(manifest, "metrics", command, {"B": B, "seed": seed, "ks": list(KS), "targets": list(TARGETS)},
                       public + [(Path(scores_csv), True)], [(Path(retrieval_csv), True)],
                       counts={"positions": len(items) - len(missing), "missing": len(missing)}, packages=("numpy",))
        paths.append(Path(retrieval_csv))
    return paths


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog=COMMAND, description=__doc__.splitlines()[0])
    parser.add_argument("--stage", choices=("score", "metrics", "all"), default="all")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--revision", default=None, help="коммит или тег модели на Hugging Face")
    parser.add_argument("--max-length", type=int, default=MAX_LENGTH)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--device", default=None, help="cpu | mps | cuda (по умолчанию — выбор sentence_transformers)")
    parser.add_argument("--limit", type=int, default=None, help="не больше N записей (отладка)")
    parser.add_argument("--B", type=int, default=B)
    parser.add_argument("--seed", type=int, default=SEED)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    args = build_parser().parse_args(argv)
    paths = run(args.stage, model=args.model, revision=args.revision, max_length=args.max_length,
                batch_size=args.batch_size, device=args.device, limit=args.limit, B=args.B, seed=args.seed,
                command=" ".join([COMMAND, *argv]))
    for p in paths:
        print(p.relative_to(REPO_ROOT) if p.is_relative_to(REPO_ROOT) else p)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
