r"""Недетерминированность сервера: повтор части прогона с теми же параметрами и сравнение ответов.

Генерация идёт при temperature 0 и фиксированном seed, но llama.cpp с несколькими слотами и непрерывной
пакетной обработкой не гарантирует один и тот же ответ: от состава пакета зависят округления. Повтор
(``python -m code.eval.run_generation full --run-id <повтор> --models … --modes closed_book --limit N``) сравнивается
с основным прогоном на общих парах (позиция, система):

* доля пар с одинаковым ответом после очистки (``clean_answer``);
* доля пар с одинаковым решением детектора отказа и со сбоем в одном из прогонов;
* по $G^+$ — доля пар с одинаковым $\mathrm{EM}$, средний модуль разности F1 и средняя разность F1
  (повтор минус основной) с 95 %-м парным бутстреп-интервалом ($B = 10^4$, seed 20260917).

Выход (без текстов): ``results/prelim/rerun_determinism.csv`` по системам и манифест
``results/prelim/rerun_determinism_manifest.json``. Запуск:
``python -m code.prelim.rerun_determinism --base full-v1.0 --rerun rerun-v1.0``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Callable, Mapping, Sequence

import numpy as np

from code import REPO_ROOT
from code.audit.common import write_csv
from code.prelim import RESULTS_DIR
from code.prelim.oracle_contexts import write_manifest

SUMMARY_CSV = RESULTS_DIR / "rerun_determinism.csv"
MANIFEST_PATH = RESULTS_DIR / "rerun_determinism_manifest.json"
COMMAND = "python -m code.prelim.rerun_determinism"
GOLDEN = REPO_ROOT / "data" / "golden_set" / "v1.0" / "golden_set.jsonl"
B = 10_000
SEED = 20260917


def latest(path: Path) -> dict[tuple[str, str], dict]:
    """Последняя запись на пару (позиция, система)."""
    out: dict[tuple[str, str], dict] = {}
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                rec = json.loads(line)
                out[(rec["position_id"], rec["system_id"])] = rec
    return out


def _text(rec: Mapping) -> str:
    text = rec.get("answer_text")
    return (rec.get("answer") or "") if text is None else text


def pair_features(base: Mapping, rerun: Mapping, aliases: Sequence[str], clean: Callable[[str], str],
                  refusal: Callable[[str], bool], em: Callable, f1: Callable) -> dict:
    """Сравнение двух ответов одной пары; ``aliases`` пуст на $G^{\\bot}$."""
    failed = (bool(base.get("failure")), bool(rerun.get("failure")))
    a, b = clean(_text(base)), clean(_text(rerun))
    ref_a = (not failed[0]) and refusal(a)
    ref_b = (not failed[1]) and refusal(b)
    row = {"same_text": int(not any(failed) and a == b), "same_refusal": int(ref_a == ref_b and failed[0] == failed[1]),
           "any_failure": int(any(failed)), "answerable": int(bool(aliases))}
    if aliases:
        score_a = None if (failed[0] or ref_a) else a
        score_b = None if (failed[1] or ref_b) else b
        em_a, em_b = em(score_a, aliases), em(score_b, aliases)
        f1_a, f1_b = f1(score_a, aliases), f1(score_b, aliases)
        row |= {"same_em": int(em_a == em_b), "f1_base": f1_a, "f1_rerun": f1_b}
    return row


def bootstrap_mean_ci(values: Sequence[float], B: int = B, seed: int = SEED) -> tuple[float | None, float | None]:
    if not values:
        return None, None
    rng = np.random.default_rng(seed)
    arr = np.asarray(values, dtype=float)
    means = arr[rng.integers(0, len(arr), size=(B, len(arr)))].mean(axis=1)
    return float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def summarize(rows: Sequence[Mapping]) -> list[dict]:
    """Сводка по системам."""
    out = []
    for sid in sorted({r["system_id"] for r in rows}):
        sub = [r for r in rows if r["system_id"] == sid]
        pos = [r for r in sub if r["answerable"]]
        diff = [r["f1_rerun"] - r["f1_base"] for r in pos]
        low, high = bootstrap_mean_ci(diff)
        out.append({
            "system_id": sid, "n": len(sub), "n_pos": len(pos),
            "same_text": round(sum(r["same_text"] for r in sub) / len(sub), 4),
            "same_refusal": round(sum(r["same_refusal"] for r in sub) / len(sub), 4),
            "any_failure": sum(r["any_failure"] for r in sub),
            "same_em": round(sum(r["same_em"] for r in pos) / len(pos), 4) if pos else None,
            "f1_abs_diff": round(sum(abs(d) for d in diff) / len(diff), 4) if diff else None,
            "f1_diff": round(sum(diff) / len(diff), 4) if diff else None,
            "f1_diff_low": None if low is None else round(low, 4),
            "f1_diff_high": None if high is None else round(high, 4),
        })
    return out


def compare(base_dir: Path, rerun_dir: Path, golden_path: Path = GOLDEN) -> list[dict]:
    from code.eval.answer_clean import clean_answer, is_refusal
    from code.eval.metrics_reference import exact_match, token_f1
    from code.eval.score_run import golden_positions, scoring_aliases

    refs = golden_positions(golden_path)
    base, rerun = latest(base_dir / "generations.jsonl"), latest(rerun_dir / "generations.jsonl")
    rows = []
    for key in sorted(set(base) & set(rerun)):
        pid, sid = key
        if pid not in refs:
            continue
        aliases = scoring_aliases(refs[pid])
        rows.append({"position_id": pid, "system_id": sid}
                    | pair_features(base[key], rerun[key], aliases, clean_answer, is_refusal, exact_match, token_f1))
    return rows


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--base", default="full-v1.0")
    parser.add_argument("--rerun", default="rerun-v1.0")
    args = parser.parse_args(argv)
    runs = REPO_ROOT / "results" / "runs"
    rows = compare(runs / args.base, runs / args.rerun)
    if not rows:
        raise SystemExit("нет общих пар у прогонов")
    summary = summarize(rows)
    write_csv(summary, SUMMARY_CSV)
    write_manifest(MANIFEST_PATH, "rerun", COMMAND, {"base": args.base, "rerun": args.rerun, "B": B, "seed": SEED},
                   inputs=[(runs / args.base / "generations.jsonl", False), (runs / args.rerun / "generations.jsonl", False),
                           (GOLDEN, True)],
                   outputs=[(SUMMARY_CSV, True)], counts={"pairs": len(rows)}, packages=("numpy",))
    for r in summary:
        print(f"{r['system_id']}: n={r['n']}, тот же текст {r['same_text']}, то же решение об отказе "
              f"{r['same_refusal']}, тот же EM {r['same_em']}, |ΔF1| {r['f1_abs_diff']}, ΔF1 {r['f1_diff']} "
              f"[{r['f1_diff_low']}; {r['f1_diff_high']}]")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
