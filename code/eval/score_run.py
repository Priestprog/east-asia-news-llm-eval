r"""Оценка прогона открытых систем на подвыборке детерминированными метриками (``make score-subset``).

Вход — ``results/runs/<run_id>/generations.jsonl`` (``code.eval.run_generation``), эталон — Golden Set v1.0
при наличии (сопоставление по ``position_id``, записи вне v1.0 отбрасываются), иначе промежуточный эталон
по единогласным ответам аннотаторов (``reference_interim.jsonl`` каталога прогона, ``code.eval.subset``).
Частичный прогон оценивается так же: метрики системы считаются по имеющимся генерациям, сравнения —
по общим вопросам пары.

Выход в каталоге прогона:

* ``per_item.csv`` — по строке на (система, вопрос): ответ без рассуждений и без цитат, признак отказа,
  EM, F1, $\mathrm{CP}_{\mathrm{id}}$, $\mathrm{CR}_{\mathrm{id}}$, задержка, токены, фактическая модель;
* ``summary.csv`` — по строке на систему: $n$, EM и F1 на $G^+$ (среднее и 95%-й перцентильный
  бутстреп-интервал, $B = 10^4$, seed 20260917), $\mathrm{CP}_{\mathrm{id}}$, $\mathrm{CR}_{\mathrm{id}}$,
  $\mathrm{AR}$ на $G^{\bot}$, $1 - \mathrm{FAR}$ на $G^+$, медиана задержки, пустые и обрезанные ответы;
* ``h3.csv`` — $H_3$: пары $(f_\rho^{(\ell)}, f_0^{(\ell)})$ по F1 (Уилкоксон, ``zsplit``) и по EM, $1 - \mathrm{FAR}$
  (точный Мак-Немар): $\bar\delta$ с парным бутстреп-интервалом, $p$, $p_{\mathrm{Holm}}$ по 6 моделям, $\Delta_{\mathrm{C}}$;
* ``summary.md`` — те же таблицы и оговорки.
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
from datetime import datetime, timezone
from pathlib import Path
from typing import Sequence

from code import REPO_ROOT, load_config
from code.eval.metrics_abstention import abstention_indicator
from code.eval.metrics_citation import citation_precision_id, citation_recall_id, strip_bracket_citations
from code.eval.metrics_reference import exact_match, token_f1
from code.eval.stats import bootstrap_mean_ci, compare_retrieval_gain
from code.eval.subset import build_interim_reference, golden_reference, read_jsonl

SUMMARY_METRICS = ("em", "f1", "cp_id", "cr_id", "ar", "one_minus_far")


def load_generations(path: Path) -> list[dict]:
    """Последняя запись на пару (``position_id``, ``system_id``)."""
    latest: dict[tuple[str, str], dict] = {}
    for rec in read_jsonl(path):
        latest[(rec["position_id"], rec["system_id"])] = rec
    return list(latest.values())


def load_reference(run_dir: Path, cfg: dict, source: str = "auto") -> tuple[dict[str, dict], str]:
    """Эталон по ``position_id`` и его происхождение (``golden_set`` | ``interim``)."""
    subset = read_jsonl(run_dir / "subset.jsonl")
    golden = REPO_ROOT / cfg["reference"]["golden_set"]
    use_golden = source == "golden" or (source == "auto" and golden.exists() and golden.stat().st_size > 0)
    if use_golden:
        rows = golden_reference(golden, subset)
        label = f"golden_set ({golden.relative_to(REPO_ROOT)}; {len(rows)} из {len(subset)} позиций подвыборки)"
    else:
        path = run_dir / "reference_interim.jsonl"
        rows = read_jsonl(path) if path.exists() else build_interim_reference(
            subset, REPO_ROOT / cfg["subset"]["assignments"])
        label = "interim (единогласные ответы трёх аннотаторов: объединение ответов и алиасов, S* — объединение supporting_ids)"
    return {r["position_id"]: r for r in rows}, label


def _server_seconds(rec: dict) -> float | None:
    t = (rec.get("raw") or {}).get("timings") or {}
    if "prompt_ms" in t and "predicted_ms" in t:
        return round((t["prompt_ms"] + t["predicted_ms"]) / 1000, 3)
    return None


def score_item(rec: dict, ref: dict) -> dict:
    """Метрики одной генерации относительно эталона позиции."""
    text = rec.get("answer_text")
    if text is None:
        text = rec.get("answer") or ""
    plain = strip_bracket_citations(text)
    abstained = abstention_indicator([plain])[0] == 1
    answerable = bool(ref["answerable"])
    aliases = ref["answers"] if answerable else []
    cited = set(rec.get("cited_ids") or [])
    supporting = set(ref["supporting_ids"]) if answerable else set()
    usage = rec.get("usage") or {}
    return {
        "system_id": rec["system_id"], "model_id": rec["model_id"], "mode": rec["mode"],
        "position_id": rec["position_id"], "answerable": int(answerable),
        "answer_plain": None if abstained else plain,
        "abstained": int(abstained),
        "empty_answer": int(not text.strip()),
        "finish_reason": rec.get("finish_reason"),
        "em": exact_match(None if abstained else plain, aliases) if answerable else None,
        "f1": token_f1(None if abstained else plain, aliases) if answerable else None,
        "cp_id": citation_precision_id(cited, supporting) if answerable else None,
        "cr_id": citation_recall_id(cited, supporting) if answerable else None,
        "ar": int(abstained) if not answerable else None,
        "one_minus_far": 1 - int(abstained) if answerable else None,
        "n_cited": len(cited),
        "n_cited_not_shown": len((rec.get("raw") or {}).get("cited_not_shown") or []),
        "latency_s": rec.get("latency_s"),
        "server_s": _server_seconds(rec),
        "completion_tokens": usage.get("completion_tokens"),
        "model_reported": rec.get("model_reported"),
        "answer_text": text,
    }


def _fmt(x: float | None, digits: int = 3) -> str:
    return "—" if x is None else f"{x:.{digits}f}"


def summarize(rows: list[dict], B: int, seed: int, significance_level: float) -> list[dict]:
    out = []
    for sid in sorted({r["system_id"] for r in rows}, key=lambda s: (s.split("__", 1)[1], s)):
        sub = [r for r in rows if r["system_id"] == sid]
        row = {"system_id": sid, "model_id": sub[0]["model_id"], "mode": sub[0]["mode"], "n": len(sub),
               "n_pos": sum(r["answerable"] for r in sub), "n_neg": sum(1 - r["answerable"] for r in sub)}
        for m in SUMMARY_METRICS:
            ci = bootstrap_mean_ci([r[m] for r in sub], B=B, significance_level=significance_level, seed=seed)
            row |= {f"{m}": ci.mean, f"{m}_ci_low": ci.ci_low, f"{m}_ci_high": ci.ci_high, f"{m}_n": ci.n}
        lat = [r["latency_s"] for r in sub if r["latency_s"] is not None]
        srv = [r["server_s"] for r in sub if r["server_s"] is not None]
        row |= {
            "latency_median_s": round(statistics.median(lat), 2) if lat else None,
            "server_median_s": round(statistics.median(srv), 2) if srv else None,
            "n_empty_answer": sum(r["empty_answer"] for r in sub),
            "n_finish_length": sum(1 for r in sub if r["finish_reason"] == "length"),
            "n_abstained": sum(r["abstained"] for r in sub),
            "models_reported": ";".join(sorted({r["model_reported"] or "" for r in sub})),
        }
        out.append(row)
    return out


def h3_comparisons(rows: list[dict], B: int, seed: int, significance_level: float) -> list[dict]:
    per: dict[str, dict[str, dict[str, float | None]]] = {}
    for m in ("f1", "em", "one_minus_far"):
        per[m] = {}
        for r in rows:
            per[m].setdefault(r["system_id"], {})[r["position_id"]] = r[m]
    systems = {r["system_id"] for r in rows}
    pairs = sorted({(s, s.replace("f_rho__", "f_0__", 1)) for s in systems
                    if s.startswith("f_rho__") and s.replace("f_rho__", "f_0__", 1) in systems})
    out = []
    for metric in ("f1", "em", "one_minus_far"):
        for row in compare_retrieval_gain(per[metric], metric, pairs, B=B, significance_level=significance_level,
                                          holm=True, seed=seed):
            out.append({"model_id": row["system"].split("__", 1)[1]} | row)
    return out


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    keys = list(rows[0].keys())
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def write_markdown(path: Path, run_id: str, meta: dict, ref_label: str, summary: list[dict], h3: list[dict],
                   expected_per_system: int, B: int) -> None:
    def ci(row, m, d=3):
        if row[m] is None:
            return "—"
        return f"{row[m]:.{d}f} [{row[m + '_ci_low']:.{d}f}; {row[m + '_ci_high']:.{d}f}]"

    lines = [
        f"# Прогон {run_id}: 12 открытых систем на подвыборке",
        "",
        f"- Статус прогона: `{meta.get('status')}`; git `{meta.get('git_sha')}`; начало {meta.get('started_at')}, "
        f"окончание {meta.get('finished_at', '—')}; оценка {datetime.now(timezone.utc).isoformat(timespec='seconds')}.",
        f"- Подвыборка: `{(meta.get('subset') or {}).get('path')}` (sha256 `{((meta.get('subset') or {}).get('sha256') or '')[:12]}…`), "
        f"{(meta.get('subset') or {}).get('n_by_role')}; ожидается {expected_per_system} генераций на систему.",
        f"- Эталон: {ref_label}.",
        f"- Промпты: {', '.join((meta.get('prompts') or {}).get('versions', {}).keys())}; temperature 0, seed 20260917, "
        f"max_tokens {((meta.get('config') or {}).get('generation') or {}).get('max_tokens')}; блок рассуждений отброшен.",
        f"- Интервалы — перцентильный бутстреп 95 %, B = {B}, seed 20260917. Без f_prod и без LLM-судьи: только "
        "детерминированные метрики; выводы предварительные.",
        "",
        "## Системы",
        "",
        "| система | n (G+/G⊥) | EM | F1 | CP_id | CR_id | AR | 1−FAR | отказов | пустых / обрезанных | медиана, с (клиент / сервер) |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in summary:
        lines.append(
            f"| `{r['system_id']}` | {r['n']} ({r['n_pos']}/{r['n_neg']}) | {ci(r, 'em')} | {ci(r, 'f1')} | "
            f"{_fmt(r['cp_id'])} (n={r['cp_id_n']}) | {_fmt(r['cr_id'])} | {_fmt(r['ar'])} | {_fmt(r['one_minus_far'])} | "
            f"{r['n_abstained']} | {r['n_empty_answer']} / {r['n_finish_length']} | "
            f"{_fmt(r['latency_median_s'], 1)} / {_fmt(r['server_median_s'], 1)} |")
    lines += [
        "",
        "CP_id не определена при Ŝ = ∅ (у f_0 всегда), поэтому n у CP_id — число ответов с цитатами на G+. "
        "AR — доля отказов на G⊥, 1−FAR — доля ответов (не отказов) на G+.",
        "",
        "## H3: f_ρ против f_0 той же модели",
        "",
        "| модель | метрика | n | f_ρ | f_0 | δ̄ [95 % ДИ] | критерий | p | p_Holm (6 моделей) | Δ_C |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in h3:
        delta = "—" if r["delta"] is None else f"{r['delta']:+.3f} [{r['ci_low']:+.3f}; {r['ci_high']:+.3f}]"
        lines.append(
            f"| {r['model_id']} | {r['metric']} | {r['n']} | {_fmt(r['mean_x'])} | {_fmt(r['mean_y'])} | {delta} | "
            f"{r['test'] or '—'} | {_fmt(r['p_value'], 4)} | {_fmt(r['p_holm'], 4)}{' *' if r.get('significant') else ''} | "
            f"{_fmt(r['cliffs_delta'])} |")
    lines += [
        "",
        "F1 — критерий Уилкоксона знаковых рангов (zero_method=zsplit, двусторонний), EM и 1−FAR — точный критерий "
        "Мак-Немара; поправка Холма внутри каждой метрики по 6 моделям; * — p_Holm < 0.05.",
        "",
        "## Фактические модели (поле model ответа)",
        "",
    ]
    for r in summary:
        lines.append(f"- `{r['system_id']}`: {r['models_reported']}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def score(run_id: str, config_path: str = "code/configs/run_subset.yaml", reference: str = "auto",
          B: int | None = None) -> Path:
    cfg = load_config(REPO_ROOT / config_path)
    run_dir = REPO_ROOT / "results" / "runs" / run_id
    meta = json.loads((run_dir / "meta.json").read_text(encoding="utf-8"))
    sc = cfg.get("scoring") or {}
    B = int(B or sc.get("B", 10000))
    seed = int(cfg["seed"])
    level = float(sc.get("significance_level", 0.05))
    refs, ref_label = load_reference(run_dir, cfg, reference)
    gens = load_generations(run_dir / "generations.jsonl")
    rows = [score_item(g, refs[g["position_id"]]) for g in gens if g["position_id"] in refs]
    rows.sort(key=lambda r: (r["system_id"], r["position_id"]))
    summary = summarize(rows, B, seed, level)
    h3 = h3_comparisons(rows, B, seed, level)
    write_csv(run_dir / "per_item.csv", rows)
    write_csv(run_dir / "summary.csv", summary)
    write_csv(run_dir / "h3.csv", h3)
    write_markdown(run_dir / "summary.md", run_id, meta, ref_label, summary, h3, len(refs), B)
    print(f"{run_id}: {len(rows)} оценённых генераций, {len(summary)} систем, эталон: {ref_label.split(' (')[0]}")
    print(f"  → {(run_dir / 'summary.md').relative_to(REPO_ROOT)}, summary.csv, per_item.csv, h3.csv")
    return run_dir


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--config", default="code/configs/run_subset.yaml")
    parser.add_argument("--reference", choices=("auto", "golden", "interim"), default="auto",
                        help="auto — Golden Set v1.0 при наличии, иначе промежуточный эталон")
    parser.add_argument("--B", type=int, help="число бутстреп-повторов (по умолчанию scoring.B)")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    score(args.run_id, args.config, args.reference, args.B)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
