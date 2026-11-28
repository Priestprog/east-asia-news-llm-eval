r"""Рисунки предварительных экспериментов по готовым таблицам ``results/prelim/*.csv``; сырые данные не читаются.

* ``prelim_filter`` — (а) доля нестатических вопросов в $G^+$ в зависимости от вероятности ошибки аннотатора
  для трёх правил включения, коррелированных ошибок и пула из 15 аннотаторов; (б) $\alpha_G$ по метке
  статичности в зависимости от вероятности ошибки при разной доле нестатических черновиков;
* ``prelim_estimation`` — оценки $\hat\varepsilon$ и $\hat\pi_G$ по частотам голосов в зависимости от числа записей;
* ``prelim_pool`` — типы вопросов до и после балансировки; регионы в корпусе и в пуле;
* ``prelim_retrieval`` — Hit@K исходного документа черновика; Hit@20 по типам вопроса.

Палитра проверена валидатором (цветовая слепота, различимость): синий ``#2e4bb3``, янтарный ``#d68910``,
красный ``#c0392b``, бирюзовый ``#16a085`` — те же оттенки, что на рисунках аудита. Линии подписаны прямо,
поэтому смысл не передаётся одним цветом. Даты в метаданных PDF задаёт ``SOURCE_DATE_EPOCH``.
"""

from __future__ import annotations

from pathlib import Path

from code.audit.common import read_csv
from code.prelim import FIGURES_DIR, RESULTS_DIR

BLUE, AMBER, RED, TEAL = "#2e4bb3", "#d68910", "#c0392b", "#16a085"
INK, MUTED = "#222222", "#666666"
RULE_STYLE = {
    "one": (TEAL, "один аннотатор"),
    "majority": (AMBER, "большинство 2 из 3"),
    "unanimity": (BLUE, "единогласие 3 из 3"),
}
PI_COLORS = {"0.05": "#9aaee3", "0.2": "#5a77cf", "0.5": "#1f3591"}  # последовательная шкала одного оттенка
SCENARIOS = {
    "base": (BLUE, "π = 0,2"),
    "rare": (AMBER, "π = 0,05"),
    "correlated": (RED, "π = 0,2, η = 0,2"),
    "pool": (TEAL, "π = 0,2, пул из 15"),
}
TYPE_RU = {"who": "кто", "what": "что", "when": "когда", "where": "где", "how_many": "сколько",
           "which": "какой", "yes_no": "да/нет", "list": "перечень"}


def _comma(x: float, _pos=None) -> str:
    s = f"{x:g}"
    return s.replace(".", ",")


def _style():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "font.size": 9.5, "axes.titlesize": 10, "axes.labelsize": 9.5, "legend.fontsize": 8.5,
        "xtick.labelsize": 8.5, "ytick.labelsize": 8.5, "axes.edgecolor": "#444444",
        "axes.titleweight": "bold", "axes.titlelocation": "left", "lines.linewidth": 1.8,
    })
    return plt


def _grid(ax) -> None:
    ax.grid(True, alpha=0.3, linewidth=0.6)
    ax.set_axisbelow(True)


REGION_LABELS = {"Франция (RFI)": "RFI"}
"""Подписи регионов на рисунках, как в тексте статьи (пятый регион — китайская служба RFI)."""


def _save(fig, stem: Path) -> list[Path]:
    stem.parent.mkdir(parents=True, exist_ok=True)
    paths = [stem.with_suffix(".pdf"), stem.with_suffix(".png")]
    fig.savefig(paths[0], bbox_inches="tight")
    fig.savefig(paths[1], dpi=200, bbox_inches="tight")
    return paths


def _f(r: dict, k: str) -> float:
    return float(r[k])


def plot_filter(cfg: dict, stem: Path = FIGURES_DIR / "prelim_filter") -> list[Path]:
    from matplotlib.ticker import FuncFormatter

    plt = _style()
    rows = read_csv(RESULTS_DIR / "filter_rules.csv")
    min_hits = int(cfg["filter"]["min_hits"])
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(8.4, 3.5))

    # (а) pi_G от eps
    def series(cond: str, rule: str) -> list[dict]:
        return sorted((r for r in rows if r["condition"] == cond and r["rule"] == rule), key=lambda r: _f(r, "eps"))

    for rule, (color, label) in RULE_STYLE.items():
        pts = series("independent", rule)
        x = [_f(r, "eps") for r in pts]
        ax.plot(x, [_f(r, "pi_g") for r in pts], color=color, label=label)
        mc = [r for r in pts if int(r["hits1"]) >= min_hits]
        ax.plot([_f(r, "eps") for r in mc], [_f(r, "pi_g_mc") for r in mc], "o", ms=4.5, color=color,
                markeredgecolor="white", markeredgewidth=0.6)
    corr = series("correlated", "unanimity")
    ax.plot([_f(r, "eps") for r in corr], [_f(r, "pi_g") for r in corr], "--", color=RED,
            label="единогласие, коррелированные\nошибки (η = 0,2)")
    mc = [r for r in corr if int(r["hits1"]) >= min_hits]
    ax.plot([_f(r, "eps") for r in mc], [_f(r, "pi_g_mc") for r in mc], "o", ms=4.5, color=RED,
            markeredgecolor="white", markeredgewidth=0.6)
    pool = [r for r in series("pool", "unanimity") if int(r["hits1"]) >= min_hits]
    ax.plot([_f(r, "eps") for r in pool], [_f(r, "pi_g_mc") for r in pool], "^", ms=6, mfc="none",
            color=BLUE, mew=1.2, label="единогласие, пул из 15\n(случайные тройки)")
    ax.plot([], [], "o", color=MUTED, ms=4.5, label="моделирование, 10⁶ записей")
    ax.axvline(0.1, color=MUTED, linestyle=":", linewidth=1)
    ax.set_yscale("log")
    ax.set_ylim(1e-6, 1)
    ax.set_xlim(0.015, 0.31)
    ax.xaxis.set_major_formatter(FuncFormatter(_comma))
    ax.set_xlabel("вероятность ошибки аннотатора ε = β")
    ax.set_ylabel(r"доля нестатических вопросов в G⁺, $\pi_G$")
    ax.set_title(f"(а) правило включения, π = {_comma(cfg['filter']['pi'])}")
    ax.legend(loc="lower right", frameon=True, framealpha=0.95, fontsize=7.6)
    _grid(ax)

    # (б) alpha_G от eps
    arows = read_csv(RESULTS_DIR / "agreement_alpha.csv")
    thr = float(cfg["agreement"]["threshold"])
    for pi, color in PI_COLORS.items():
        pts = sorted((r for r in arows if r["condition"] == "independent" and r["pi"] == pi
                      and r["n_records"] == "300"), key=lambda r: _f(r, "eps"))
        x = [_f(r, "eps") for r in pts]
        bx.fill_between(x, [_f(r, "alpha_q05") for r in pts], [_f(r, "alpha_q95") for r in pts],
                        color=color, alpha=0.18, linewidth=0)
        bx.plot(x, [_f(r, "alpha_expected") for r in pts], color=color, label=f"π = {_comma(float(pi))}")
    bx.axhline(thr, color=RED, linestyle="--", linewidth=1.2, label=rf"порог $\alpha_G$ = {_comma(thr)}")
    bx.set_xlim(0.015, 0.31)
    bx.set_ylim(-0.1, 1.0)
    bx.xaxis.set_major_formatter(FuncFormatter(_comma))
    bx.yaxis.set_major_formatter(FuncFormatter(_comma))
    bx.set_xlabel("вероятность ошибки аннотатора ε = β")
    bx.set_ylabel("α Криппендорфа по метке статичности")
    bx.set_title("(б) согласие при разной доле π")
    bx.legend(loc="upper right", frameon=True, framealpha=0.95, fontsize=7.6)
    _grid(bx)
    fig.tight_layout()
    paths = _save(fig, stem)
    plt.close(fig)
    return paths


def plot_estimation(cfg: dict, stem: Path = FIGURES_DIR / "prelim_estimation") -> list[Path]:
    from matplotlib.ticker import FuncFormatter

    plt = _style()
    rows = read_csv(RESULTS_DIR / "estimation.csv")
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(8.4, 3.3))
    names = list(SCENARIOS)
    shift = {name: 1 + 0.07 * (i - (len(names) - 1) / 2) for i, name in enumerate(names)}
    floor = 1e-7
    for name, (color, label) in SCENARIOS.items():
        pts = sorted((r for r in rows if r["scenario"] == name), key=lambda r: int(r["n_records"]))
        x = [int(r["n_records"]) * shift[name] for r in pts]
        med = [_f(r, "eps_hat_median") for r in pts]
        ax.errorbar(x, med, yerr=[[m - _f(r, "eps_hat_q05") for m, r in zip(med, pts)],
                                  [_f(r, "eps_hat_q95") - m for m, r in zip(med, pts)]],
                     fmt="o-", ms=4, color=color, capsize=2, linewidth=1.4, label=label)
        med = [max(_f(r, "pi_g_hat_median"), floor) for r in pts]
        lo = [max(_f(r, "pi_g_hat_q05"), floor) for r in pts]
        hi = [max(_f(r, "pi_g_hat_q95"), floor) for r in pts]
        bx.errorbar(x, med, yerr=[[m - l for m, l in zip(med, lo)], [h - m for m, h in zip(med, hi)]],
                    fmt="o-", ms=4, color=color, capsize=2, linewidth=1.4, label=label)
        bx.axhline(_f(pts[0], "pi_g_true"), color=color, linestyle=":", linewidth=1.1)
    ax.axhline(0.1, color=MUTED, linestyle=":", linewidth=1.1)
    ax.text(380, 0.02, "пунктир: истинное ε = 0,1", fontsize=8, color=INK, ha="center", va="center")
    for a in (ax, bx):
        a.set_xscale("log")
        a.set_xticks([30, 100, 300, 1000])
        a.set_xticklabels(["30", "100", "300", "1000"])
        a.set_xlabel("число записей с тремя разметками, n")
        _grid(a)
    ax.set_ylim(0, 0.4)
    ax.yaxis.set_major_formatter(FuncFormatter(_comma))
    ax.set_ylabel("оценка ε̂ (медиана, 5–95 %)")
    ax.set_title("(а) вероятность ошибки аннотатора")
    ax.legend(loc="upper right", frameon=True, framealpha=0.95, fontsize=7.6)
    bx.set_yscale("log")
    bx.set_ylim(floor, 1)
    bx.set_ylabel(r"оценка $\hat\pi_G$ (медиана, 5–95 %)")
    bx.set_title("(б) доля нестатических в G⁺, пунктир — истина")
    fig.tight_layout()
    paths = _save(fig, stem)
    plt.close(fig)
    return paths


def plot_pool(cfg: dict, stem: Path = FIGURES_DIR / "prelim_pool") -> list[Path]:
    from matplotlib.ticker import FuncFormatter

    plt = _style()
    types = [r for r in read_csv(RESULTS_DIR / "pool_types.csv") if r["question_type"] != "total"]
    comp = read_csv(RESULTS_DIR / "pool_composition.csv")
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(8.4, 3.3), gridspec_kw={"width_ratios": [1.15, 1]})
    x = range(len(types))
    w = 0.38
    v1 = [int(r["draft_v1"]) for r in types]
    v2 = [int(r["selected_main"]) for r in types]
    ax.bar([i - w / 2 - 0.01 for i in x], v1, width=w, color=AMBER, label="первая версия черновиков (отброшена)")
    ax.bar([i + w / 2 + 0.01 for i in x], v2, width=w, color=BLUE, label="после уравновешивания типов")
    ax.axhline(sum(v2) / len(v2), color=MUTED, linestyle=":", linewidth=1)
    ax.set_xticks(list(x))
    ax.set_xticklabels([TYPE_RU[r["question_type"]] for r in types], rotation=30, ha="right")
    ax.set_ylabel("черновиков основного раунда (из 270)")
    ax.set_ylim(0, 178)
    ax.set_title("(а) типы вопроса")
    ax.legend(loc="upper right", frameon=True, framealpha=0.95, fontsize=7.6)
    for i, v in enumerate(v1):
        if v > 60:
            ax.text(i - w / 2, v + 2, str(v), ha="center", va="bottom", fontsize=8, color=INK)
    _grid(ax)

    regs = sorted((r for r in comp if r["dimension"] == "region"), key=lambda r: -_f(r, "corpus_share"))
    y = range(len(regs))
    bx.barh([i - 0.2 for i in y], [100 * _f(r, "corpus_share") for r in regs], height=0.38, color=TEAL,
            label="снимок корпуса (1,56 млн)")
    bx.barh([i + 0.2 for i in y], [100 * _f(r, "pool_share") for r in regs], height=0.38, color=BLUE,
            label="пул черновиков (300)")
    bx.set_yticks(list(y))
    bx.set_yticklabels([REGION_LABELS.get(r["value"], r["value"]) for r in regs])
    bx.invert_yaxis()
    bx.xaxis.set_major_formatter(FuncFormatter(lambda v, _p: f"{v:g}"))
    bx.set_xlabel("доля документов, %")
    bx.set_title("(б) регионы")
    bx.legend(loc="lower right", frameon=True, framealpha=0.95, fontsize=7.6)
    _grid(bx)
    fig.tight_layout()
    paths = _save(fig, stem)
    plt.close(fig)
    return paths


def plot_retrieval(cfg: dict, stem: Path = FIGURES_DIR / "prelim_retrieval") -> list[Path]:
    plt = _style()
    curve = read_csv(RESULTS_DIR / "retrieval_curve.csv")
    summ = read_csv(RESULTS_DIR / "retrieval_summary.csv")
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(8.4, 3.3), gridspec_kw={"width_ratios": [1.15, 1]})
    for role, color, label in (("answerable", BLUE, "отвечаемые (265)"),
                               ("unanswerable_candidate", AMBER, "кандидаты в G⊥ (30)")):
        pts = sorted((r for r in curve if r["role"] == role), key=lambda r: int(r["k"]))
        k = [int(r["k"]) for r in pts]
        ax.fill_between(k, [100 * _f(r, "ci_low") for r in pts], [100 * _f(r, "ci_high") for r in pts],
                        color=color, alpha=0.15, linewidth=0)
        ax.plot(k, [100 * _f(r, "rate") for r in pts], color=color, label=label)
        ax.text(20.4, 100 * _f(pts[-1], "rate"), f"{100 * _f(pts[-1], 'rate'):.0f} %", va="center",
                fontsize=8.5, color=INK, fontweight="bold")
    ax.axvline(3, color=MUTED, linestyle=":", linewidth=1)
    ax.text(3.3, 52, "в ответ системы попадают\nне более 3 документов", fontsize=7.6, color=INK, va="top")
    ax.set_xlim(1, 22.5)
    ax.set_ylim(0, 55)
    ax.set_xticks([1, 3, 5, 10, 15, 20])
    ax.set_xlabel("глубина выдачи K, документов")
    ax.set_ylabel("Hit@K исходного документа, %")
    ax.set_title("(а) исходный документ в топ-K")
    ax.legend(loc="lower right", frameon=True, framealpha=0.95, fontsize=7.6)
    _grid(ax)

    rows = sorted((r for r in summ if r["group"] == "question_type" and r["metric"] == "hit@20"),
                  key=lambda r: _f(r, "rate"))
    overall = next(r for r in summ if r["group"] == "role" and r["value"] == "answerable" and r["metric"] == "hit@20")
    y = range(len(rows))
    rate = [100 * _f(r, "rate") for r in rows]
    bx.barh(list(y), rate, height=0.6, color=BLUE,
            xerr=[[v - 100 * _f(r, "ci_low") for v, r in zip(rate, rows)],
                  [100 * _f(r, "ci_high") - v for v, r in zip(rate, rows)]],
            error_kw={"ecolor": "#555555", "elinewidth": 0.9, "capsize": 2})
    bx.axvline(100 * _f(overall, "rate"), color=RED, linestyle="--", linewidth=1.1)
    bx.text(100 * _f(overall, "rate") + 1.5, 0, f"все отвечаемые:\n{100 * _f(overall, 'rate'):.0f} %",
            fontsize=8, color=INK, va="center")
    bx.set_yticks(list(y))
    bx.set_yticklabels([f"{TYPE_RU[r['value']]} ({r['n']})" for r in rows])
    bx.set_xlim(0, 65)
    bx.set_xlabel("Hit@20, % (95 %-й интервал)")
    bx.set_title("(б) отвечаемые по типу вопроса")
    _grid(bx)
    fig.tight_layout()
    paths = _save(fig, stem)
    plt.close(fig)
    return paths


def run(cfg: dict) -> list[Path]:
    paths: list[Path] = []
    for fn in (plot_filter, plot_estimation, plot_pool, plot_retrieval):
        paths += fn(cfg)
    for p in paths:
        print(p)
    return paths
