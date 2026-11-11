r"""Сборка и заморозка эталонной выборки $G = G^+ \sqcup G^{\bot}$.

Запись JSONL (``data/golden_set/schema.json``): ``id, version, split, question{ru,zh,en},
question_type, category, answerable, answer{canonical, aliases, type, lang},
supporting_docs[{webpage_id, urn_uuid, uri, published_at, source, evidence_span_ru, evidence_span_zh}],
requires_multi_doc, time_invariance{label, anchor_date, votes, exclusion_rules_checked},
difficulty, provenance{draft_model, draft_prompt_id, draft, seed_pool_ref, annotators, adjudicated, expert,
created_at}``.

Вход — итоговая разметка ``aggregate`` (``annotations_final.jsonl``), черновики пилота и основного раунда и
метаданные документов из открытых файлов репозитория: ``data/seed_pool/sampled_documents.jsonl`` (документы
позиций), ``data/seed_pool/warc_to_webpage.csv`` и ``results/prelim/retrieval_top20_ids.csv`` (документы топ-20,
отмеченные аннотаторами в $S^*$). Запросы проверки отсутствия ответа у $G^{\bot}$ берутся из закрытого кэша
топ-20, если он есть (вопрос и его переводы), иначе — только вопрос.

Ограничения: $|S^*_i| \ge 1$ для $G^+$; $n \ge 150$ (цель 200–300); $n_{\bot} \approx 0.1\,n$;
разбиение dev (30) / test с фиксированным seed, стратифицированное по отвечаемости; заморозка версии —
sha256 файла в CHANGELOG. Выход — ``data/golden_set/<версия>/golden_set.jsonl`` и ``excluded.jsonl``.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
from pathlib import Path
from typing import Sequence

from code import REPO_ROOT
from code.annotation.aggregate import read_jsonl

RULES = ["E1", "E2", "E3", "E4", "E5"]
DRAFTS = ("data/golden_set/v0.1-pilot/drafts.jsonl", "data/golden_set/drafts/drafts.jsonl")
SAMPLED = "data/seed_pool/sampled_documents.jsonl"
WARC_MAP = "data/seed_pool/warc_to_webpage.csv"
TOP20_IDS = "results/prelim/retrieval_top20_ids.csv"
TOP20_CACHES = ("data/_cache/retrieval/pilot_top20.jsonl", "data/_cache/retrieval/main_top20.jsonl")
RETRIEVER = "prod_qdrant/distiluse-base-multilingual-cased-v2"
TOP_K = 20


def unanimous_time_invariance(votes: Sequence[int]) -> int:
    r"""$\widehat{\mathrm{Inv}}(q) = \mathbb{I}\left[\sum_{r=1}^{R} z_r(q) = R\right]$ — единогласие аннотаторов."""
    return int(len(votes) > 0 and all(v == 1 for v in votes))


def assign_split(items: Sequence[dict], dev_size: int = 30, seed: int = 20260917) -> list[dict]:
    """Случайное разбиение dev / test с фиксированным seed, стратифицированное по ``answerable``.

    Размер dev в каждой страте пропорционален её доле (округление; остаток — в $G^+$); внутри страты —
    ``random.Random(seed).sample`` по отсортированным ``id``. Записи возвращаются в исходном порядке.
    """
    rng = random.Random(seed)
    n = len(items)
    if n == 0:
        return []
    neg = sorted(r["id"] for r in items if not r["answerable"])
    pos = sorted(r["id"] for r in items if r["answerable"])
    dev_neg = min(len(neg), round(dev_size * len(neg) / n))
    dev_pos = min(len(pos), dev_size - dev_neg)
    dev = set(rng.sample(pos, dev_pos)) | set(rng.sample(neg, dev_neg))
    return [{**r, "split": "dev" if r["id"] in dev else "test"} for r in items]


# --- метаданные документов --------------------------------------------------------------------

def load_doc_meta(root: Path = REPO_ROOT) -> dict[int, dict]:
    """``webpage_id`` → ``{urn_uuid, uri, published_at, source}`` из открытых файлов (приоритет — выборка позиций)."""
    meta: dict[int, dict] = {}

    def put(wid: int, urn, uri, pub, src) -> None:
        cur = meta.setdefault(wid, {"urn_uuid": None, "uri": None, "published_at": None, "source": None})
        for k, v in (("urn_uuid", urn), ("uri", uri), ("published_at", pub), ("source", src)):
            if not cur[k] and v:
                cur[k] = v

    for r in read_jsonl(root / SAMPLED):
        put(int(r["webpage_id"]), r.get("urn_uuid"), r.get("uri"), r.get("published_at"), r.get("netloc"))
    if (root / WARC_MAP).exists():
        with open(root / WARC_MAP, encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                if r.get("webpage_id", "").isdigit():
                    put(int(r["webpage_id"]), r.get("urn_uuid"), r.get("uri"), r.get("published_at"), r.get("netloc"))
    if (root / TOP20_IDS).exists():
        with open(root / TOP20_IDS, encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                put(int(r["webpage_id"]), None, r.get("uri"), r.get("published_at"), r.get("netloc"))
    return meta


def load_queries(root: Path = REPO_ROOT) -> dict[str, dict]:
    """Позиция → ``{retriever, k, queries}`` из закрытого кэша топ-20; пусто, если кэша нет."""
    out = {}
    for path in TOP20_CACHES:
        for r in read_jsonl(root / path):
            out[r["position_id"]] = {"retriever": r.get("retriever") or RETRIEVER, "k": int(r.get("k") or TOP_K),
                                     "queries": [q["text"] for q in r.get("queries") or [] if q.get("text")]}
    return out


def load_drafts(root: Path = REPO_ROOT) -> dict[str, dict]:
    return {d["position_id"]: d for path in DRAFTS for d in read_jsonl(root / path)}


def load_positions(root: Path = REPO_ROOT) -> dict[str, dict]:
    return {r["position_id"]: r for r in read_jsonl(root / SAMPLED)}


# --- запись схемы ---------------------------------------------------------------------------

def _utc(ts: str | None) -> str:
    """Время платформы (UTC без зоны, с миллисекундами) → ISO 8601 с ``Z``."""
    return (ts or "1970-01-01T00:00:00").split(".")[0] + "Z"


def supporting_docs(final: dict, source_id: int | None, meta: dict[int, dict]) -> list[dict]:
    """$S^*$ с метаданными; evidence span — у документа-источника (если он в $S^*$), иначе у первого документа."""
    ids = list(final.get("supporting_ids") or [])
    carrier = source_id if source_id in ids else (ids[0] if ids else None)
    docs = []
    for wid in ids:
        m = meta.get(wid)
        if m is None or not (m["uri"] and m["published_at"] and m["source"]):
            raise KeyError(f"{final['draft_id']}: нет метаданных документа {wid}")
        docs.append({"webpage_id": wid, "urn_uuid": m["urn_uuid"], "uri": m["uri"], "published_at": m["published_at"],
                     "source": m["source"],
                     "evidence_span_ru": final.get("evidence_span_ru") if wid == carrier else None,
                     "evidence_span_zh": final.get("evidence_span_zh") if wid == carrier else None})
    return docs


def to_golden_record(final_annotation: dict, version: str, draft: dict | None = None,
                     meta: dict[int, dict] | None = None, check: dict | None = None, record_id: str = "") -> dict:
    """Преобразует итоговую разметку одной единицы в запись схемы Golden Set."""
    f, d = final_annotation, draft or {}
    answerable = f["answerable"] == 1
    question = f.get("question_ru") or d.get("question_ru")
    record = {
        "id": record_id,
        "version": version,
        "split": "test",
        "question": {"ru": question, "zh": None, "en": None},
        "question_type": f["question_type"],
        "category": f["category"],
        "answerable": answerable,
        "answer": ({"canonical": f["answer_canonical"], "aliases": list(f["answer_aliases"]),
                    "type": f["answer_type"], "lang": "ru"} if answerable else None),
        "supporting_docs": supporting_docs(f, d.get("webpage_id"), meta or {}) if answerable else [],
        "requires_multi_doc": bool(f["requires_multi_doc"]) if answerable else False,
        "time_invariance": {"label": f["time_invariance_label"], "anchor_date": f["anchor_date"],
                            "votes": list(f["votes"]), "exclusion_rules_checked": list(RULES)},
        "difficulty": f["difficulty"],
        "provenance": {
            "draft_model": d.get("draft_model"),
            "draft_prompt_id": d.get("draft_prompt_id"),
            "draft": {"question_ru": d.get("question_ru"), "answer_canonical": d.get("answer_canonical") or None,
                      "answer_aliases": list(d.get("answer_aliases") or []),
                      "supporting_ids": [int(x) for x in d.get("supporting_ids") or []]},
            "seed_pool_ref": d.get("seed_pool_ref"),
            "annotators": list(f["annotators"]),
            "adjudicated": bool(f.get("adjudicated")),
            "expert": f.get("expert"),
            "created_at": _utc(f.get("submitted")),
        },
    }
    if not answerable:
        c = check or {}
        record["provenance"]["unanswerable_check"] = {
            "method": "retrieval_topk",
            "retriever": c.get("retriever", RETRIEVER),
            "k": c.get("k", TOP_K),
            "queries": c.get("queries") or [question],
            "answerable_votes": list(f["answerable_votes"]),
            "checked_at": _utc(f.get("submitted"))[:10],
        }
    return record


def validate_against_schema(records: Sequence[dict], schema_path: str) -> None:
    """Проверяет каждую запись по JSON Schema (``jsonschema``); первая ошибка — исключение."""
    import jsonschema

    schema = json.loads(Path(schema_path).read_text(encoding="utf-8"))
    validator = jsonschema.Draft202012Validator(schema, format_checker=jsonschema.FormatChecker())
    for r in records:
        errors = sorted(validator.iter_errors(r), key=lambda e: list(e.path))
        if errors:
            e = errors[0]
            raise ValueError(f"{r.get('id')}: {'/'.join(map(str, e.path))}: {e.message}")


def check_constraints(records: Sequence[dict], n_min: int = 150, unanswerable_share: float = 0.1) -> dict:
    r"""Проверка ограничений: $n \ge n_{\min}$, $|S^*_i| \ge 1$ на $G^+$, доля $G^{\bot}$,
    ≥3 доменов, 2 регионов, охват ≥12 месяцев; возвращает сводку и список нарушений."""
    n = len(records)
    plus = [r for r in records if r["answerable"]]
    docs = [d for r in plus for d in r["supporting_docs"]]
    domains = sorted({d["source"] for d in docs})
    months = sorted({d["published_at"][:7] for d in docs})
    span = 0
    if months:
        (y0, m0), (y1, m1) = (map(int, months[0].split("-")), map(int, months[-1].split("-")))
        span = (y1 - y0) * 12 + (m1 - m0) + 1
    regions = sorted({r.get("_region") for r in records if r.get("_region")})
    share = (n - len(plus)) / n if n else 0.0
    violations = []
    if n < n_min:
        violations.append(f"n = {n} < {n_min}")
    if any(not r["supporting_docs"] for r in plus):
        violations.append("|S*| = 0 у записи G+")
    if len(domains) < 3:
        violations.append(f"доменов {len(domains)} < 3")
    if regions and len(regions) < 2:
        violations.append(f"регионов {len(regions)} < 2")
    if span < 12:
        violations.append(f"охват {span} мес. < 12")
    return {"n": n, "n_plus": len(plus), "n_refuse": n - len(plus), "refuse_share": round(share, 4),
            "refuse_share_target": unanswerable_share, "domains": len(domains), "regions": regions,
            "months_first": months[0] if months else None, "months_last": months[-1] if months else None,
            "months_span": span, "violations": violations}


def sha256_of_file(path: str | Path) -> str:
    """sha256 файла выборки для записи в ``data/golden_set/CHANGELOG.md``."""
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_records(finals: Sequence[dict], version: str, dev_size: int, seed: int,
                  root: Path = REPO_ROOT) -> tuple[list[dict], list[dict]]:
    """Итоговая разметка → (записи выборки со split, исключённые позиции с причиной)."""
    drafts, meta, checks, positions = load_drafts(root), load_doc_meta(root), load_queries(root), load_positions(root)
    included = sorted((f for f in finals if f["included"]), key=lambda f: f["draft_id"])
    records = []
    for i, f in enumerate(included, start=1):
        rec = to_golden_record(f, version, drafts.get(f["draft_id"]), meta, checks.get(f["draft_id"]), f"gs-{i:04d}")
        rec["_position"] = f["draft_id"]
        rec["_region"] = (positions.get(f["draft_id"]) or {}).get("region")
        records.append(rec)
    records = assign_split(records, dev_size, seed)
    excluded = [{"position_id": f["draft_id"], "reason": f["reason"], "detail": f.get("detail"),
                 "annotators": f["annotators"], "votes": f["votes"], "adjudicated": bool(f.get("adjudicated")),
                 "expert": f.get("expert"), **({"control_outcome": f["control_outcome"]} if "control_outcome" in f else {})}
                for f in sorted(finals, key=lambda f: f["draft_id"]) if not f["included"]]
    return records, excluded


def public(record: dict) -> dict:
    """Запись без служебных полей сборки (``_position``, ``_region``)."""
    return {k: v for k, v in record.items() if not k.startswith("_")}


def build_golden_set(
    annotations_path: str,
    schema_path: str,
    out_dir: str,
    version: str = "v1.0",
    dev_size: int = 30,
    seed: int = 20260917,
) -> Path:
    """Полный цикл: чтение итоговой разметки → записи → split → валидация → запись JSONL → sha256."""
    finals = read_jsonl(annotations_path)
    records, excluded = build_records(finals, version, dev_size, seed)
    clean = [public(r) for r in records]
    validate_against_schema(clean, schema_path)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    path = out / "golden_set.jsonl"
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in clean), encoding="utf-8")
    (out / "excluded.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in excluded),
                                        encoding="utf-8")
    (out / "SHA256SUMS").write_text(f"{sha256_of_file(path)}  golden_set.jsonl\n", encoding="utf-8")
    index = [{"id": r["id"], "position_id": r["_position"], "region": r["_region"]} for r in records]
    (out / "positions.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in index),
                                         encoding="utf-8")
    return path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default="code/configs/eval.yaml")
    parser.add_argument("--annotations", default="data/golden_set/drafts/annotations_final.jsonl")
    parser.add_argument("--schema", default="data/golden_set/schema.json")
    parser.add_argument("--version", default="v1.0")
    parser.add_argument("--dev-size", type=int, default=30)
    parser.add_argument("--seed", type=int, default=20260917)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    out_dir = REPO_ROOT / "data" / "golden_set" / args.version
    path = build_golden_set(str(REPO_ROOT / args.annotations), str(REPO_ROOT / args.schema), str(out_dir),
                            args.version, args.dev_size, args.seed)
    records = read_jsonl(path)
    index = {r["id"]: r for r in read_jsonl(out_dir / "positions.jsonl")}
    summary = check_constraints([{**r, "_region": index[r["id"]]["region"]} for r in records])
    print(f"{path.relative_to(REPO_ROOT)}: n = {summary['n']} (G+ {summary['n_plus']}, G⊥ {summary['n_refuse']}), "
          f"dev {sum(r['split'] == 'dev' for r in records)} / test {sum(r['split'] == 'test' for r in records)}; "
          f"доменов {summary['domains']}, регионов {len(summary['regions'])}, "
          f"охват {summary['months_first']} — {summary['months_last']} ({summary['months_span']} мес.)")
    print(f"нарушения ограничений: {', '.join(summary['violations']) or 'нет'}")
    print(f"sha256 {sha256_of_file(path)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
