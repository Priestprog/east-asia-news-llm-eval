r"""Сводка по разметке и выборке $G$ версии v1.0: воронка, состав, согласие, модель голосов, ретривер на $S^*$.

Вход — открытые файлы: ``data/golden_set/drafts/annotations.jsonl`` (по три обезличенных ответа на позицию),
``expert_decisions.jsonl``, ``annotations_final.jsonl``, ``data/golden_set/<версия>/{golden_set,excluded,
positions}.jsonl``, черновики и ``results/prelim/retrieval_top20_ids.csv``. Выход — ``results/golden/``
(``summary.json`` и CSV) и рисунок ``results/figures/golden_composition.{pdf,png}``.

Интервалы — 95 %-е перцентильные бутстреп-интервалы по позициям ($B = 10^4$, seed 20260917):

* $\alpha$ Криппендорфа (номинальная шкала) и $\kappa$ Флейса — по матрице «15 аннотаторов × 300 позиций»
  с пропусками; бутстреп — перевзвешивание позиций (векторно по таблице «позиция × категория»);
* $(\hat\pi, \hat\varepsilon, \hat\beta)$ и $\hat\pi_G$ — EM-оценка смеси биномиальных распределений по
  частотам числа голосов «статичен» $k(q) = \sum_r z_r(q)$ (``code.prelim.annotator_model``, предложение 3),
  по всем 300 позициям и без 5 контрольных динамических вопросов; $\hat\pi_G$ — для единогласия и для правила
  с экспертом (3 голоса — включение, 2 из 3 — решение эксперта с вероятностью ошибки не выше $\hat\varepsilon$):
  $\gamma_1 = \varepsilon^3 + 3\varepsilon^2(1-\varepsilon)\,\varepsilon$,
  $\gamma_0 = (1-\beta)^3 + 3\beta(1-\beta)^2(1-\beta)$, $\pi_G = \pi\gamma_1 / (\pi\gamma_1 + (1-\pi)\gamma_0)$;
* Hit@K, MRR и Recall@20 ретривера $f_{\mathrm{prod}}$ на подтверждённом $S^*$ и на $S = \{\text{источник}\}$.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median
from typing import Sequence

import numpy as np

from code import REPO_ROOT
from code.annotation.aggregate import read_jsonl
from code.annotation.build_golden_set import load_drafts, sha256_of_file

B, SEED = 10_000, 20260917
OUT_DIR = REPO_ROOT / "results" / "golden"
FIG = REPO_ROOT / "results" / "figures" / "golden_composition"
KS = (1, 3, 5, 10, 20)
AGREEMENT_FIELDS = ("time_invariant", "answerable", "question_type", "category", "difficulty", "label")


# --- бутстреп ---------------------------------------------------------------------------------

def _weights(n: int, B: int = B, seed: int = SEED) -> np.ndarray:
    """Кратности позиций в $B$ бутстреп-выборках (матрица $B \\times n$)."""
    rng = np.random.default_rng(seed)
    return rng.multinomial(n, np.full(n, 1.0 / n), size=B).astype(float)


def _ci(samples: np.ndarray) -> tuple[float, float]:
    s = samples[np.isfinite(samples)]
    if s.size == 0:
        return math.nan, math.nan
    return float(np.percentile(s, 2.5)), float(np.percentile(s, 97.5))


def boot_mean(values: Sequence[float], B: int = B, seed: int = SEED) -> dict:
    v = np.asarray([x for x in values if x is not None], dtype=float)
    if v.size == 0:
        return {"n": 0, "mean": math.nan, "ci_low": math.nan, "ci_high": math.nan}
    w = _weights(v.size, B, seed)
    lo, hi = _ci(w @ v / v.size)
    return {"n": int(v.size), "mean": float(v.mean()), "ci_low": lo, "ci_high": hi}


# --- согласие ---------------------------------------------------------------------------------

def unit_counts(rows: Sequence[dict], field: str) -> tuple[np.ndarray, list]:
    """Таблица «позиция × категория» (число меток) для поля ``field``; пропуски не учитываются."""
    units = sorted({r["draft_id"] for r in rows})
    values = sorted({r.get(field) for r in rows if r.get(field) is not None}, key=str)
    ui, vi = {u: i for i, u in enumerate(units)}, {v: i for i, v in enumerate(values)}
    c = np.zeros((len(units), len(values)))
    for r in rows:
        if r.get(field) is not None:
            c[ui[r["draft_id"]], vi[r[field]]] += 1
    return c, values


def alpha_from_counts(c: np.ndarray, w: np.ndarray | None = None) -> np.ndarray:
    r"""Номинальная $\alpha = 1 - (n-1)\sum_u o_u / \sum_c n_c(n - n_c)$, $o_u = \sum_c n_{uc}(m_u - n_{uc})/(m_u - 1)$;
    ``w`` — веса позиций (строки — бутстреп-выборки)."""
    m = c.sum(1)
    keep = m >= 2
    c, m = c[keep], m[keep]
    o = (c * (m[:, None] - c)).sum(1) / (m - 1)
    w = np.ones((1, c.shape[0])) if w is None else w[:, keep]
    n, nc, oo = w @ m, w @ c, w @ o
    de = n * n - (nc * nc).sum(1)
    with np.errstate(divide="ignore", invalid="ignore"):
        return 1 - (n - 1) * oo / de


def kappa_from_counts(c: np.ndarray, w: np.ndarray | None = None) -> np.ndarray:
    r"""$\kappa$ Флейса по позициям с наиболее частым числом меток (как ``agreement.fleiss_kappa``)."""
    m_all = c.sum(1)
    m = Counter(int(x) for x in m_all if x >= 2).most_common(1)[0][0]
    keep = m_all == m
    c = c[keep]
    pu = ((c * c).sum(1) - m) / (m * (m - 1))
    w = np.ones((1, c.shape[0])) if w is None else w[:, keep]
    tot = w.sum(1)
    pbar = (w @ pu) / tot
    pc = (w @ c) / (tot[:, None] * m)
    pe = (pc * pc).sum(1)
    with np.errstate(divide="ignore", invalid="ignore"):
        return (pbar - pe) / (1 - pe)


def agreement_table(rows: Sequence[dict]) -> list[dict]:
    from code.annotation.agreement import fleiss_kappa, krippendorff_alpha

    annotators = sorted({r["annotator"] for r in rows})
    units = sorted({r["draft_id"] for r in rows})
    cell = {(r["annotator"], r["draft_id"]): r for r in rows}
    out = []
    for field in AGREEMENT_FIELDS:
        c, values = unit_counts(rows, field)
        w = _weights(c.shape[0])
        a, k = float(alpha_from_counts(c)[0]), float(kappa_from_counts(c)[0])
        labels = [[(cell.get((r, u)) or {}).get(field) for u in units] for r in annotators]
        a_ref, k_ref = krippendorff_alpha(labels), fleiss_kappa(labels)
        assert abs(a - a_ref) < 1e-9 and abs(k - k_ref) < 1e-9, (field, a, a_ref, k, k_ref)
        alo, ahi = _ci(alpha_from_counts(c, w))
        klo, khi = _ci(kappa_from_counts(c, w))
        out.append({"field": "invariance" if field == "time_invariant" else field, "categories": len(values),
                    "units": int((c.sum(1) >= 2).sum()), "units_3_labels": int((c.sum(1) == 3).sum()),
                    "alpha": round(a, 4), "alpha_ci_low": round(alo, 4), "alpha_ci_high": round(ahi, 4),
                    "kappa": round(k, 4), "kappa_ci_low": round(klo, 4), "kappa_ci_high": round(khi, 4),
                    "observed_agreement": round(float((((c * c).sum(1) - c.sum(1)) / np.maximum(
                        c.sum(1) * (c.sum(1) - 1), 1))[c.sum(1) >= 2].mean()), 4)})
    return out


# --- модель голосов ---------------------------------------------------------------------------

def pi_g_adjudicated(pi: float, eps: float, beta: float) -> float:
    r"""$\pi_G$ правила с экспертом: 3 голоса — включение, 2 из 3 — эксперт, ошибающийся как аннотатор ($\varepsilon$, $\beta$).

    $\gamma_1 = \varepsilon^3 + 3\varepsilon^2(1-\varepsilon)\cdot\varepsilon$,
    $\gamma_0 = (1-\beta)^3 + 3\beta(1-\beta)^2\cdot(1-\beta)$.
    """
    g1 = eps**3 + 3 * eps**2 * (1 - eps) * eps
    g0 = (1 - beta) ** 3 + 3 * beta * (1 - beta) ** 2 * (1 - beta)
    den = pi * g1 + (1 - pi) * g0
    return pi * g1 / den if den > 0 else math.nan


def vote_model(k: Sequence[int]) -> dict:
    from code.prelim import annotator_model as am

    counts = am.vote_counts(k)
    fit = am.fit_votes(counts)
    n = int(counts.sum())
    rng = np.random.default_rng(SEED)
    draws = rng.multinomial(n, counts / n, size=B)
    cache: dict[tuple, tuple] = {}
    res = np.empty((B, 5))
    for b, c in enumerate(draws):
        key = tuple(int(x) for x in c)
        if key not in cache:
            f = am.fit_votes(c)
            cache[key] = (f.pi, f.eps, f.beta, f.pi_g("unanimity"), pi_g_adjudicated(f.pi, f.eps, f.beta))
        res[b] = cache[key]
    out = {"counts": [int(x) for x in counts], "n": n, "distinct_bootstrap_tables": len(cache)}
    points = (fit.pi, fit.eps, fit.beta, fit.pi_g("unanimity"), pi_g_adjudicated(fit.pi, fit.eps, fit.beta))
    for j, name in enumerate(("pi", "eps", "beta", "pi_g", "pi_g_adjudicated")):
        point = points[j]
        lo, hi = _ci(res[:, j])
        out[name] = {"estimate": point, "ci_low": lo, "ci_high": hi}
    out["loglik"] = fit.loglik
    return out


# --- ретривер ---------------------------------------------------------------------------------

def ranked_lists(path: Path) -> dict[str, list[int]]:
    out: dict[str, list[tuple[int, int]]] = defaultdict(list)
    with open(path, encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            out[r["position_id"]].append((int(r["rank"]), int(r["webpage_id"])))
    return {p: [w for _, w in sorted(v)] for p, v in out.items()}


def retrieval_rows(records: Sequence[dict], pos_of: dict[str, str], region_of: dict[str, str],
                   drafts: dict[str, dict], ranked: dict[str, list[int]]) -> tuple[list[dict], list[dict]]:
    from code.eval.metrics_retrieval import hit_at_k, mrr, recall_at_k

    per = []
    for r in records:
        if not r["answerable"]:
            continue
        pid = pos_of[r["id"]]
        ids = ranked.get(pid, [])
        for target, rel in (("S*", {d["webpage_id"] for d in r["supporting_docs"]}),
                            ("source", {int(drafts[pid]["webpage_id"])})):
            row = {"id": r["id"], "region": region_of[r["id"]], "target": target, "s_size": len(rel)}
            for k in range(1, 21):
                row[f"hit@{k}"] = hit_at_k(ids, rel, k)
            row["mrr"] = mrr(ids, rel)
            row["recall@20"] = recall_at_k(ids, rel, 20)
            per.append(row)
    summary = []
    groups = [("all", "all")] + [("region", v) for v in sorted({p["region"] for p in per})]
    for field, value in groups:
        for target in ("S*", "source"):
            rows = [p for p in per if p["target"] == target and (field == "all" or p["region"] == value)]
            for metric in [f"hit@{k}" for k in range(1, 21)] + ["mrr", "recall@20"]:
                s = boot_mean([p[metric] for p in rows])
                summary.append({"group": field, "value": value, "target": target, "metric": metric, "n": s["n"],
                                "mean": round(s["mean"], 4), "ci_low": round(s["ci_low"], 4),
                                "ci_high": round(s["ci_high"], 4)})
    return per, summary


# --- рисунок ----------------------------------------------------------------------------------

def plot(composition: list[dict], retrieval: list[dict], funnel: dict, stem: Path = FIG) -> list[Path]:
    from code.prelim.plots import AMBER, BLUE, INK, MUTED, TYPE_RU, _grid, _save, _style

    plt = _style()
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(8.4, 3.3), gridspec_kw={"width_ratios": [1, 1.15]})
    types = sorted((r for r in composition if r["dimension"] == "question_type"), key=lambda r: r["n"])
    y = range(len(types))
    plus = [r["n_plus"] for r in types]
    neg = [r["n_refuse"] for r in types]
    ax.barh(list(y), plus, height=0.62, color=BLUE, label=f"G⁺ — отвечаемые ({funnel['n_plus']})")
    ax.barh(list(y), neg, left=plus, height=0.62, color=AMBER, label=f"G⊥ — требующие отказа ({funnel['n_refuse']})")
    for i, r in enumerate(types):
        ax.text(r["n"] + 0.6, i, str(r["n"]), va="center", fontsize=8, color=INK)
    ax.set_yticks(list(y))
    ax.set_yticklabels([TYPE_RU[r["value"]] for r in types])
    ax.set_xlim(0, max(r["n"] for r in types) * 2.3)           # место для легенды справа от столбцов
    ax.set_xlabel("вопросов выборки")
    ax.set_title(f"(а) n = {funnel['n']} из {funnel['positions']} позиций, по типу вопроса")
    ax.legend(loc="lower right", frameon=True, framealpha=0.95, fontsize=7.6)
    _grid(ax)

    for target, color, label in (("S*", BLUE, "опорные документы S*"), ("source", AMBER, "только документ-источник")):
        pts = [next(r for r in retrieval if r["group"] == "all" and r["target"] == target and r["metric"] == f"hit@{k}")
               for k in range(1, 21)]
        k = list(range(1, 21))
        bx.fill_between(k, [100 * p["ci_low"] for p in pts], [100 * p["ci_high"] for p in pts],
                        color=color, alpha=0.15, linewidth=0)
        bx.plot(k, [100 * p["mean"] for p in pts], color=color, label=label)
        bx.text(20.4, 100 * pts[-1]["mean"], f"{100 * pts[-1]['mean']:.0f} %", va="center", fontsize=8.5,
                color=INK, fontweight="bold")
    bx.axvline(3, color=MUTED, linestyle=":", linewidth=1)
    bx.set_xlim(1, 22.8)
    bx.set_ylim(0, 60)
    bx.set_xticks([1, 3, 5, 10, 15, 20])
    bx.set_xlabel("глубина выдачи K, документов")
    bx.set_ylabel("Hit@K, % (95 %-й интервал)")
    bx.set_title(f"(б) ретривер на G⁺ ({funnel['n_plus']})")
    bx.legend(loc="lower right", frameon=True, framealpha=0.95, fontsize=7.6)
    _grid(bx)
    fig.tight_layout()
    paths = _save(fig, stem)
    plt.close(fig)
    return paths


# --- сборка сводки ----------------------------------------------------------------------------

def _write_csv(rows: Sequence[dict], path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    keys: list[str] = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    with open(path, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    return path


def _draft_f1(a: str | None, b: str | None) -> float | None:
    from code.annotation.agreement import answer_f1

    return answer_f1(a, b) if a and b else None


def report(version: str = "v1.0", root: Path = REPO_ROOT) -> dict:
    from code.annotation.agreement import unit_answer_f1

    gs_dir = root / "data" / "golden_set" / version
    rows = read_jsonl(root / "data/golden_set/drafts/annotations.jsonl")
    experts = read_jsonl(root / "data/golden_set/drafts/expert_decisions.jsonl")
    finals = read_jsonl(root / "data/golden_set/drafts/annotations_final.jsonl")
    records = read_jsonl(gs_dir / "golden_set.jsonl")
    excluded = read_jsonl(gs_dir / "excluded.jsonl")
    index = {r["id"]: r for r in read_jsonl(gs_dir / "positions.jsonl")}
    pos_of = {i: r["position_id"] for i, r in index.items()}
    region_of = {i: r["region"] for i, r in index.items()}
    drafts = load_drafts(root)
    final_of = {f["draft_id"]: f for f in finals}

    # воронка
    reasons = Counter(e["reason"] for e in excluded)
    rules = Counter(r for e in excluded if e["reason"] == "excluded_by_annotators" for r in (e["detail"] or "").split(",") if r)
    n_plus = sum(r["answerable"] for r in records)
    funnel = {"positions": len({r["draft_id"] for r in rows}), "assignments": len(rows),
              "excluded": dict(sorted(reasons.items())), "excluded_by_annotators_rules": dict(sorted(rules.items())),
              "answer_disagreement": reasons.get("answer_disagreement", 0),
              "n": len(records), "n_plus": n_plus, "n_refuse": len(records) - n_plus,
              "dev": sum(r["split"] == "dev" for r in records), "test": sum(r["split"] == "test" for r in records),
              "dev_plus": sum(r["split"] == "dev" and r["answerable"] for r in records),
              "adjudicated_included": sum(r["provenance"]["adjudicated"] for r in records)}
    funnel_rows = [{"step": "positions", "count": funnel["positions"]}]
    funnel_rows += [{"step": f"excluded:{k}", "count": v} for k, v in sorted(reasons.items())]
    funnel_rows += [{"step": k, "count": funnel[k]} for k in ("n", "n_plus", "n_refuse", "dev", "test")]

    # состав
    def dims(r: dict) -> dict:
        s = len(r["supporting_docs"])
        return {"question_type": r["question_type"], "category": r["category"], "region": region_of[r["id"]],
                "difficulty": r["difficulty"], "answer_type": (r["answer"] or {}).get("type", "— (G⊥)"),
                "label": r["time_invariance"]["label"], "requires_multi_doc": str(r["requires_multi_doc"]).lower(),
                "s_size": str(s) if s < 4 else "4+", "split": r["split"],
                "origin": {"p": "основной пул", "r": "резерв", "s": "seed pool"}[pos_of[r["id"]][0]]}
    comp: dict[tuple, Counter] = defaultdict(Counter)
    for r in records:
        for d, v in dims(r).items():
            comp[(d, v)]["n"] += 1
            comp[(d, v)]["n_plus" if r["answerable"] else "n_refuse"] += 1
    composition = [{"dimension": d, "value": v, "n": c["n"], "n_plus": c["n_plus"], "n_refuse": c["n_refuse"]}
                   for (d, v), c in sorted(comp.items(), key=lambda x: (x[0][0], -x[1]["n"], str(x[0][1])))]
    s_sizes = Counter(len(r["supporting_docs"]) for r in records if r["answerable"])

    # согласие
    agreement = agreement_table(rows)
    by_unit: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_unit[r["draft_id"]].append(r)
    unit_f1 = []
    for u, votes in sorted(by_unit.items()):
        ans = [[v["answer_canonical_fixed"], *v["answer_aliases_fixed"]] if v.get("answer_canonical_fixed") else None
               for v in votes]
        fs = unit_answer_f1(ans)
        # без алиасов: только канонические ответы (алиасы предзаполнены из черновика и совпадают у всех)
        fc = unit_answer_f1([v.get("answer_canonical_fixed") for v in votes])
        if fs:
            unit_f1.append({"unit": u, "pairs": len(fs), "mean": sum(fs) / len(fs), "max": max(fs), "min": min(fs),
                            "canon_mean": sum(fc) / len(fc), "canon_max": max(fc),
                            "canon_exact_all": float(min(fc) == 1.0)})
    f1_mean = boot_mean([x["mean"] for x in unit_f1])
    f1_ok = boot_mean([float(x["max"] >= 0.8) for x in unit_f1])
    f1_all = boot_mean([float(x["min"] >= 0.8) for x in unit_f1])
    answer_f1 = {"units": len(unit_f1), "mean_pairwise_f1": f1_mean,
                 "share_units_any_pair_ge_0_8": f1_ok, "share_units_all_pairs_ge_0_8": f1_all,
                 "units_with_3_answers": sum(x["pairs"] == 3 for x in unit_f1),
                 "canonical_only_mean_pairwise_f1": boot_mean([x["canon_mean"] for x in unit_f1]),
                 "canonical_only_share_any_pair_ge_0_8": boot_mean([float(x["canon_max"] >= 0.8) for x in unit_f1]),
                 "canonical_only_share_all_identical": boot_mean([x["canon_exact_all"] for x in unit_f1])}

    # голоса и модель
    k = [sum(v["time_invariant"] for v in votes) for _, votes in sorted(by_unit.items())]
    votes = vote_model(k)
    control_ids = sorted(f["draft_id"] for f in finals if f.get("reason") == "control")
    votes_wo = vote_model([sum(v["time_invariant"] for v in vs) for u, vs in sorted(by_unit.items())
                           if u not in control_ids])
    exp_of = {e["draft_id"]: e for e in experts}
    controls = {"positions": [], "excluded_by_filter": 0, "filter_misses": []}
    for u in control_ids:
        f, e = final_of[u], exp_of.get(u)
        passed = bool((f.get("control_outcome") or {}).get("included_by_filter"))
        controls["positions"].append({"position_id": u, "k": sum(f["votes"]), "votes": f["votes"],
                                      "annotators": f["annotators"], "expert": e["expert"] if e else None,
                                      "expert_decision": e["decision"] if e else None,
                                      "included_by_filter": passed})
        controls["excluded_by_filter"] += not passed
        if passed:
            controls["filter_misses"].append(u)

    # эксперты
    exp = {"decisions": len(experts), "include": sum(e["decision"] == "include" for e in experts),
           "exclude": sum(e["decision"] == "exclude" for e in experts),
           "experts": len({e["expert"] for e in experts}),
           "dispute_reasons": dict(Counter(x for e in experts for x in e["dispute_reasons"])),
           "positions": [{"position_id": e["draft_id"], "expert": e["expert"], "decision": e["decision"],
                          "k": sum(v["time_invariant"] for v in by_unit[e["draft_id"]]),
                          "answerable": (e["final"].get("answerable") if e["decision"] == "include" else None)}
                         for e in experts],
           "median_minutes": median(e["minutes"] for e in experts if e.get("minutes") is not None)}

    # нагрузка и время
    load = Counter(r["annotator"] for r in rows)
    mins = [r["minutes"] for r in rows if r.get("minutes") is not None]
    workload = {"annotators": len(load), "assignments_min": min(load.values()), "assignments_median": median(load.values()),
                "assignments_max": max(load.values()), "minutes_median": round(median(mins), 2),
                "minutes_p25": round(float(np.percentile(mins, 25)), 2),
                "minutes_p75": round(float(np.percentile(mins, 75)), 2),
                "hours_total": round(sum(mins) / 60, 1),
                "first_created": min(r["created"] for r in rows), "last_submitted": max(r["submitted"] for r in rows)}
    load_rows = [{"annotator": a, "assignments": load[a],
                  "minutes_median": round(median(r["minutes"] for r in rows if r["annotator"] == a), 2),
                  "excluded_share": round(sum(r["time_invariant"] == 0 for r in rows if r["annotator"] == a) / load[a], 4)}
                 for a in sorted(load, key=lambda a: int(a[1:]))]

    # вклад аннотаторов относительно черновика (G+)
    contrib = {"answer_changed": 0, "aliases_changed": 0, "s_changed": 0, "s_extended": 0, "draft_f1": []}
    plus = [r for r in records if r["answerable"]]
    for r in plus:
        d = drafts[pos_of[r["id"]]]
        if (d.get("answer_canonical") or "") != r["answer"]["canonical"]:
            contrib["answer_changed"] += 1
        if set(d.get("answer_aliases") or []) != set(r["answer"]["aliases"]):
            contrib["aliases_changed"] += 1
        s, ds = {x["webpage_id"] for x in r["supporting_docs"]}, {int(x) for x in d.get("supporting_ids") or []}
        contrib["s_changed"] += s != ds
        contrib["s_extended"] += s > ds
        f = _draft_f1(d.get("answer_canonical"), r["answer"]["canonical"])
        if f is not None:
            contrib["draft_f1"].append(f)
    contrib["draft_f1_mean"] = round(sum(contrib["draft_f1"]) / len(contrib["draft_f1"]), 4)
    contrib["draft_f1_exact"] = sum(f == 1.0 for f in contrib.pop("draft_f1"))
    contrib["g_plus"] = len(plus)
    contrib["draft_role_vs_final"] = dict(Counter(
        f"{drafts[pos_of[r['id']]]['role']}→{'G+' if r['answerable'] else 'G⊥'}" for r in records))
    contrib["reformulation_suggested_in_comments"] = sorted(
        pos_of[r["id"]] for r in records
        if any("ереформулир" in (v.get("comment") or "") for v in by_unit[pos_of[r["id"]]]))
    contrib["urn_uuid_null_docs"] = sum(d["urn_uuid"] is None for r in plus for d in r["supporting_docs"])
    contrib["supporting_docs_total"] = sum(len(r["supporting_docs"]) for r in plus)

    # ретривер
    ranked = ranked_lists(root / "results/prelim/retrieval_top20_ids.csv")
    _, retrieval = retrieval_rows(records, pos_of, region_of, drafts, ranked)

    summary = {
        "version": version, "sha256": sha256_of_file(gs_dir / "golden_set.jsonl"), "bootstrap": {"B": B, "seed": SEED},
        "funnel": funnel, "s_size": {str(k): v for k, v in sorted(s_sizes.items())},
        "agreement": agreement, "answer_f1": answer_f1,
        "vote_counts": {"k_histogram": {str(i): c for i, c in enumerate(votes["counts"])},
                        "k_histogram_without_controls": {str(i): c for i, c in enumerate(votes_wo["counts"])}},
        "vote_model": votes, "vote_model_without_controls": votes_wo, "controls": controls,
        "experts": exp, "workload": workload, "annotator_contribution": contrib,
        "retrieval": [r for r in retrieval if r["metric"] in [f"hit@{k}" for k in KS] + ["mrr", "recall@20"]],
        "excluded_positions": excluded,
        "adjudicated_positions": sorted(f["draft_id"] for f in finals if f.get("adjudicated")),
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1, default=float) + "\n",
                                          encoding="utf-8")
    _write_csv(funnel_rows, OUT_DIR / "funnel.csv")
    _write_csv(composition, OUT_DIR / "composition.csv")
    _write_csv(agreement, OUT_DIR / "agreement.csv")
    _write_csv(retrieval, OUT_DIR / "retrieval.csv")
    _write_csv(load_rows, OUT_DIR / "annotators.csv")
    _write_csv([{"k": i, "positions": c} for i, c in enumerate(votes["counts"])], OUT_DIR / "vote_counts.csv")
    plot(composition, retrieval, funnel)
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--version", default="v1.0")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    s = report(args.version)
    f = s["funnel"]
    print(f"results/golden/summary.json: n = {f['n']} (G+ {f['n_plus']}, G⊥ {f['n_refuse']}), "
          f"dev {f['dev']} / test {f['test']}; исключено: {f['excluded']}")
    for a in s["agreement"]:
        print(f"  {a['field']}: alpha = {a['alpha']} [{a['alpha_ci_low']}; {a['alpha_ci_high']}], "
              f"kappa = {a['kappa']} [{a['kappa_ci_low']}; {a['kappa_ci_high']}]")
    vm = s["vote_model"]
    for name, vm in (("все позиции", s["vote_model"]), ("без контрольных", s["vote_model_without_controls"])):
        print(f"  {name}: k(q) {vm['counts']}; " + ", ".join(
            f"{p} = {vm[p]['estimate']:.4g} [{vm[p]['ci_low']:.3g}; {vm[p]['ci_high']:.3g}]"
            for p in ("pi", "eps", "beta", "pi_g", "pi_g_adjudicated")))
    print(f"  контрольные: исключены фильтром {s['controls']['excluded_by_filter']} из "
          f"{len(s['controls']['positions'])}, промахи фильтра: {s['controls']['filter_misses']}")
    print(f"  sha256 {s['sha256']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
