r"""Ретривер промышленной системы на черновиках: найдёт ли поиск документ, по которому составлен вопрос.

Для каждой из 300 позиций пула ``code.annotation.retrieve_topk`` (цели ``make topk`` и ``make main-topk``)
сохранил топ-20 документов коллекции Qdrant промышленной системы (эмбеддинги
``distiluse-base-multilingual-cased-v2``, без порога сходства) по трём формулировкам вопроса черновика:
русской, английской и китайской; фрагменты слиты по документу с максимумом сходства. Здесь измеряется,
на какой позиции этого списка стоит исходный документ черновика: Hit@K и MRR из
``code.eval.metrics_retrieval`` с релевантным множеством $\{\iota_{\text{исх}}\}$ и 95%-ми бутстреп-интервалами.

Ограничения, которые нужно повторять при цитировании чисел:

* это только плотный компонент ретривера $\rho_{\mathrm{prod}}$ (без SearchAPI и без порога 0,3), а список —
  объединение трёх формулировок, тогда как промышленная система ищет по одной переписанной;
* исходный документ — нижняя граница релевантности: в корпусе бывают перепечатки и другие статьи с тем же
  фактом, а опорные документы $S^*_i$ аннотаторы ещё не подтвердили;
* формулировка, нашедшая документ, известна только для документов из итогового топ-20 (поле ``langs``),
  поэтому доли «по формулировкам» — тоже нижние границы.

Этап 1 (нужен закрытый кэш ``data/_cache/retrieval/*.jsonl``) публикует без текстов
``retrieval_top20_ids.csv`` (позиция, ранг, идентификатор, сходство, формулировки, URL, дата, домен) и
``retrieval_positions.csv`` (позиция, роль, тип, регион, ранг исходного документа). Этап 2 считает метрики
только по этим опубликованным таблицам, поэтому его можно повторить без доступа к индексу ИВ РАН.
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

from code import REPO_ROOT
from code.audit.common import read_csv, share, write_csv
from code.eval.metrics_retrieval import hit_at_k, mrr
from code.prelim import RESULTS_DIR

IDS_CSV = RESULTS_DIR / "retrieval_top20_ids.csv"
POSITIONS_CSV = RESULTS_DIR / "retrieval_positions.csv"
LANGS = ("ru", "en", "zh")


def _read_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def _drafts(cfg: dict) -> dict[str, dict]:
    pc = cfg["pool"]
    rows = _read_jsonl(REPO_ROOT / pc["drafts_main"]) + _read_jsonl(REPO_ROOT / pc["drafts_pilot"])
    return {r["position_id"]: r for r in rows}


def _regions(cfg: dict) -> dict[str, str]:
    sampled = _read_jsonl(REPO_ROOT / cfg["pool"]["sampled"])
    return {str(r["webpage_id"]): r["region"] for r in sampled}


def extract(cfg: dict) -> list[Path]:
    """Этап 1: публикуемые таблицы из закрытого кэша (без фрагментов, заголовков и переводов)."""
    drafts = _drafts(cfg)
    regions = _regions(cfg)
    ids_rows, pos_rows = [], []
    for cache in cfg["retrieval"]["caches"]:
        for row in _read_jsonl(REPO_ROOT / cache):
            pid = row["position_id"]
            d = drafts.get(pid)
            if d is None:  # позиция заменена и в пул не входит
                continue
            src = int(row["webpage_id"])
            if int(d["webpage_id"]) != src:
                continue  # список устарел: документ позиции заменён после поиска
            src_hit = None
            for h in row["results"]:
                ids_rows.append({
                    "position_id": pid, "rank": h["rank"], "webpage_id": h["webpage_id"], "score": h["score"],
                    "langs": ";".join(h.get("langs", [])), "is_source": int(h["webpage_id"] == src),
                    "published_at": h.get("published_at", ""), "netloc": h.get("source", ""), "uri": h.get("uri", ""),
                })
                if h["webpage_id"] == src:
                    src_hit = h
            pos_rows.append({
                "position_id": pid, "source_webpage_id": src, "role": d["role"],
                "question_type": d["question_type"], "region": regions.get(str(src), ""),
                "origin": d["origin"], "pilot": str(d.get("pilot")) in ("True", "true", "1"),
                "retriever": row.get("retriever", ""), "k": row.get("k", ""), "checked_at": row.get("checked_at", ""),
                "n_results": len(row["results"]),
                "source_rank": src_hit["rank"] if src_hit else "",
                "source_score": src_hit["score"] if src_hit else "",
                "source_langs": ";".join(src_hit.get("langs", [])) if src_hit else "",
                "top1_score": row["results"][0]["score"] if row["results"] else "",
            })
    missing = sorted(set(drafts) - {r["position_id"] for r in pos_rows})
    if missing:
        raise SystemExit(f"нет топ-20 для позиций пула: {missing[:10]} … (всего {len(missing)})")
    pos_rows.sort(key=lambda r: r["position_id"])
    ids_rows.sort(key=lambda r: (r["position_id"], int(r["rank"])))
    return [write_csv(ids_rows, IDS_CSV), write_csv(pos_rows, POSITIONS_CSV)]


def _ranked(ids_rows: list[dict]) -> dict[str, list[int]]:
    out: dict[str, list[tuple[int, int]]] = defaultdict(list)
    for r in ids_rows:
        out[r["position_id"]].append((int(r["rank"]), int(r["webpage_id"])))
    return {pid: [w for _, w in sorted(v)] for pid, v in out.items()}


def metrics(cfg: dict, B: int, seed: int) -> list[Path]:
    """Этап 2: Hit@K и MRR по опубликованным таблицам."""
    pos = read_csv(POSITIONS_CSV)
    ranked = _ranked(read_csv(IDS_CSV))
    ks = [int(k) for k in cfg["retrieval"]["ks"]]

    def per_position(p: dict) -> dict:
        rel = {int(p["source_webpage_id"])}
        ids = ranked.get(p["position_id"], [])
        out = {f"hit@{k}": hit_at_k(ids, rel, k) for k in range(1, 21)}
        out["mrr"] = mrr(ids, rel)
        langs = set(filter(None, p["source_langs"].split(";")))
        for lang in LANGS:
            out[f"found_{lang}"] = float(lang in langs)
        return out

    vals = {p["position_id"]: per_position(p) for p in pos}
    # разбивки по типу, региону и происхождению — только по отвечаемым позициям
    answerable = [p for p in pos if p["role"] == "answerable"]
    groups: list[tuple[str, str, list[dict]]] = [("all", "all", pos)]
    for value in sorted({p["role"] for p in pos}):
        groups.append(("role", value, [p for p in pos if p["role"] == value]))
    for field in ("question_type", "region", "origin"):
        for value in sorted({p[field] for p in answerable}):
            groups.append((field, value, [p for p in answerable if p[field] == value]))

    summary = []
    for field, value, members in groups:
        for name in [f"hit@{k}" for k in ks] + ["mrr"] + [f"found_{lang}" for lang in LANGS]:
            s = share([vals[p["position_id"]][name] for p in members], B=B, seed=seed)
            summary.append({"group": field, "value": value, "metric": name, "n": s["n"],
                            "rate": round(s["rate"], 6), "ci_low": round(s["ci_low"], 6),
                            "ci_high": round(s["ci_high"], 6)})

    curve = []
    for role in ("answerable", "unanswerable_candidate", "dynamic_control"):
        members = [p for p in pos if p["role"] == role]
        for k in range(1, 21):
            s = share([vals[p["position_id"]][f"hit@{k}"] for p in members], B=B, seed=seed)
            curve.append({"role": role, "k": k, "n": s["n"], "rate": round(s["rate"], 6),
                          "ci_low": round(s["ci_low"], 6), "ci_high": round(s["ci_high"], 6)})
    return [write_csv(summary, RESULTS_DIR / "retrieval_summary.csv"),
            write_csv(curve, RESULTS_DIR / "retrieval_curve.csv")]


def inputs(cfg: dict) -> list[tuple[Path, bool]]:
    """Входы этапа: (путь, публичный ли файл)."""
    pc = cfg["pool"]
    return [(REPO_ROOT / c, False) for c in cfg["retrieval"]["caches"]] + [
        (REPO_ROOT / pc["drafts_main"], True), (REPO_ROOT / pc["drafts_pilot"], True), (REPO_ROOT / pc["sampled"], True)]


def run(cfg: dict, B: int, seed: int) -> list[Path]:
    caches = [REPO_ROOT / c for c in cfg["retrieval"]["caches"]]
    paths: list[Path] = []
    if all(c.exists() for c in caches):
        paths += extract(cfg)
    elif not (IDS_CSV.exists() and POSITIONS_CSV.exists()):
        raise SystemExit("нет ни закрытого кэша топ-20, ни опубликованных таблиц results/prelim/retrieval_*.csv")
    return paths + metrics(cfg, B, seed)
