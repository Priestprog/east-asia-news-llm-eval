r"""Таблицы и рисунки статьи по CSV из ``results/tables/`` (``make tables``); прогоны и сырые данные не читаются.

* ``tab_main.tex`` — главная таблица (окружение ``tabular`` для ``\input`` внутри ``table`` статьи): системы ×
  $\{Q(f), m_J^{\mathrm{corr}}, \mathrm{EM}, \mathrm{F1}, \mathrm{CP}_{\mathrm{id}}, \mathrm{CR}_{\mathrm{id}},
  \mathrm{AR}, 1 - \mathrm{FAR}\}$ в процентах из ``system_summary.csv``; $Q$ — по ветви первичной метрики
  (до ADR-034 — по $m_J^{\mathrm{corr}}$, если судьи есть); отметки: ``*`` — установлено сравнение
  $(f_\rho^{(\ell)}, f_0^{(\ell)})$, ``†`` — установлено сравнение с $f_{\mathrm{S}}$ (``decisions.csv``,
  только окончательный режим), ``‡`` — сбоев больше 5 %;
* ``tab_comparisons.tex`` — семьи C1 и C2 и вторичное сравнение «Sumi с поиском — без поиска»: $\bar\delta$ с
  95%-м интервалом и $p_{\mathrm{Holm}}$ по первичной метрике и по $Q$, итог по правилу пересечения–объединения,
  пометка «неустойчиво»; до ADR-034 — ``tab_comparisons_provisional.tex`` по обеим ветвям из
  ``*_provisional.csv`` (выбор — по защите ADR-034 в ``stats.yaml``, как у ``make stats``);
* ``tab_validation.tex`` — $r_S(m_k, \bar h)$ с интервалом на всех парах и на вызовах судьи, включение в $M'$ и
  потолок «человек–человек» из ``validation_{spearman,selection,ceiling}.csv`` (``code.eval.validate_metrics``),
  если они есть;
* ``numbers.tex`` — числа для текста: ``\resnum{<ключ>}`` (неизвестный ключ печатается красным ``??``);
* ``results/figures/eval_comparisons`` и ``eval_ranks`` (PDF и PNG) — разности с интервалами и интервалы рангов.

Числа — с десятичной запятой (в ``numbers.tex`` — ``{,}``, пригодно и в формулах), отсутствующие значения —
``$\NA$``, системы — отображаемыми именами (``display`` из CSV, иначе ``code/configs/models.yaml``), служебные
символы LaTeX в именах экранируются. Подписи режимов и особых систем задаются в ``tables`` файла
``code/configs/stats.yaml``.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
from pathlib import Path
from typing import Mapping, Sequence

DEFAULT_CONFIG = "code/configs/stats.yaml"
MAIN_COLUMNS = ("q", "m_corr", "em", "f1", "cp_id", "cr_id", "ar", "one_minus_far")
HEADERS = {
    "q": r"$Q(f)$", "m_corr": r"$\mcorr$", "em": r"$\EM$", "f1": "F1", "cp_id": r"$\CP_{\mathrm{id}}$",
    "cr_id": r"$\CR_{\mathrm{id}}$", "cr_id_source": r"$\CR_{\mathrm{id}}^{\mathrm{src}}$", "ar": r"$\AR$",
    "one_minus_far": r"$1-\FAR$", "failed": "сбои",
}
MODE_LABELS = {"f_0__": "без поиска", "f_rho__": "с выдачей", "f_star__": "с опорным фрагментом"}
MODEL_HEADER = "Модель или система"
"""Заголовок первого столбца главной таблицы: в нём открытые модели и промышленная система Sumi."""
MODE_SYMBOLS = {"f_0__": r"$f_0$", "f_rho__": r"$f_\rho$", "f_star__": r"$f_\star$"}
"""Режимы обозначениями статьи: подписи сравнений и рисунков (matplotlib понимает эту запись)."""
SYSTEM_LABELS = {
    "sumi__corpus": ["Sumi", "без поиска в интернете"],
    "sumi__web": ["Sumi", "с поиском в интернете"],
    "ext__chatgpt": ["ChatGPT", "без поиска, вручную"],
}
HYPOTHESIS_LABELS = {"H1": "$H_1$", "H2": "$H_2$", "H3": "$H_3$", "web": "вторичное"}
VALIDATION_LABELS = {
    "m_corr": r"$\mcorr$ жюри", "judge_corr": r"$\mcorr$ жюри", "m_corr_j1": r"$\mcorr$, $J_1$",
    "m_corr_j2": r"$\mcorr$, $J_2$", "judge_corr_j1": r"$\mcorr$, $J_1$", "judge_corr_j2": r"$\mcorr$, $J_2$",
    "em": r"$\EM$", "f1": "F1", "bertscore_f1": "BERTScore-F1",
    "cp_ent": r"$\CP_{\mathrm{ent}}$", "ceiling": "Потолок <<человек--человек>>",
    "human_ceiling": "Потолок <<человек--человек>>",
}
FAILURE_SHARE_FLAG = 0.05
_LATEX_SPECIAL = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#", "_": r"\_",
                  "{": r"\{", "}": r"\}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}"}
NA_CELL = r"$\NA$"
# Строки, не участвующие в выборе лучшего значения столбца: «с опорным фрагментом» — диагностика, внешний ориентир — вне сравнения
BEST_EXCLUDED_PREFIXES = ("f_star__", "ext__")


# --- Форматирование ------------------------------------------------------------------------------


def cell_value(cell: str) -> float | None:
    r"""Число в ячейке таблицы с десятичной запятой (``38,3``, ``$-0{,}10$``); ``$\NA$`` и текст — ``None``."""
    if cell == NA_CELL:
        return None
    return to_float(cell.strip("$").replace("{,}", ",").replace(",", "."))


def bold_best(cells: Sequence[str]) -> list[bool]:
    """Какие ячейки столбца выделить жирным: равные наибольшему числу (в отображаемом округлении)."""
    numbers = [cell_value(c) for c in cells]
    best = max((v for v in numbers if v is not None), default=None)
    return [best is not None and v == best for v in numbers]


def latex_escape(text: str) -> str:
    r"""Экранирование служебных символов LaTeX в именах систем (``Q6_K`` → ``Q6\_K``)."""
    return "".join(_LATEX_SPECIAL.get(ch, ch) for ch in str(text))


def to_float(value) -> float | None:
    """Число из ячейки CSV: пустая строка, ``None`` и NaN — NA."""
    if value is None or value == "":
        return None
    v = float(value)
    return None if math.isnan(v) else v


def _rounded(v: float, digits: int) -> str:
    s = f"{v:.{digits}f}"
    if float(s) == 0:
        s = f"{0:.{digits}f}"
    return s


def fmt_num(value, digits: int = 1, scale: float = 1.0) -> str:
    r"""Число в тексте таблицы с десятичной запятой: ``fmt_num(0.075, 1, 100)`` → ``7,5``; NA → ``$\NA$``."""
    v = to_float(value)
    if v is None:
        return NA_CELL
    return _rounded(v * scale, digits).replace(".", ",")


def fmt_signed(value, digits: int = 3, scale: float = 1.0) -> str:
    r"""Разность со знаком в формуле: ``$+0{,}031$``, ``$-0{,}052$``; NA → ``$\NA$``."""
    v = to_float(value)
    if v is None:
        return NA_CELL
    s = _rounded(v * scale, digits)
    if not s.startswith("-"):
        s = "+" + s
    return "$" + s.replace(".", "{,}") + "$"


def fmt_ci(low, high, digits: int = 3, scale: float = 1.0, signed: bool = True) -> str:
    r"""Интервал ``[$-0{,}010$; $+0{,}095$]``; если границ нет — ``$\NA$``."""
    if to_float(low) is None or to_float(high) is None:
        return NA_CELL
    if signed:
        return f"[{fmt_signed(low, digits, scale)}; {fmt_signed(high, digits, scale)}]"
    return f"[{fmt_num(low, digits, scale)}; {fmt_num(high, digits, scale)}]"


def fmt_p(value) -> str:
    r"""$p$-значение: три знака после запятой, меньше 0,001 — ``$<0{,}001$``."""
    v = to_float(value)
    if v is None:
        return NA_CELL
    if v < 0.001:
        return r"$<0{,}001$"
    return _rounded(v, 3).replace(".", ",")


_DECIMAL_COMMA = re.compile(r"(?<=\d),(?=\d)")
_INLINE_MATH = re.compile(r"\$([^$]*)\$")


def macro_value(value) -> str:
    r"""Значение макроса ``numbers.tex``: десятичная запятая между цифрами — ``{,}``, формулы ``$…$`` ячеек таблиц —
    ``\ensuremath{…}``, поэтому ``\resnum{…}`` одинаково набирается в тексте и внутри формулы (``$\bar\delta =
    \resnum{…}$``); запятые-разделители списков (с пробелом) не меняются."""
    return _INLINE_MATH.sub(r"\\ensuremath{\1}", _DECIMAL_COMMA.sub("{,}", str(value)))


# --- Чтение CSV и подписи систем -----------------------------------------------------------------


def read_csv(path: Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def _resolve(path: str | Path) -> Path:
    from code import REPO_ROOT

    p = Path(path)
    return p if p.is_absolute() else REPO_ROOT / p


def load_registry(path: str | Path = "code/configs/models.yaml") -> list[dict]:
    """Список моделей реестра в его порядке (пустой, если файла нет)."""
    from code import load_config

    p = _resolve(path)
    if not p.exists():
        return []
    return [m for m in (load_config(p).get("models") or []) if m.get("id")]


class Labels:
    r"""Подписи систем: модель и режим в главной таблице, порядок строк, короткие подписи сравнений."""

    def __init__(self, info: Mapping[str, Mapping[str, str]], cfg: Mapping, registry: Sequence[Mapping]) -> None:
        t_cfg = cfg.get("tables") or {}
        self.info = info
        self.mode_labels = {**MODE_LABELS, **(t_cfg.get("mode_labels") or {})}
        self.system_labels = {**SYSTEM_LABELS, **(t_cfg.get("system_labels") or {})}
        self.registry_order = {m["id"]: j for j, m in enumerate(registry)}
        self.registry_display = {m["id"]: m.get("display") for m in registry}
        self.display_overrides = dict(t_cfg.get("display_overrides") or {})
        self.model_header = t_cfg.get("model_header") or MODEL_HEADER

    def prefix(self, sid: str) -> str | None:
        return next((p for p in self.mode_labels if sid.startswith(p)), None)

    def display(self, sid: str) -> str:
        meta = self.info.get(sid) or {}
        name = meta.get("display") or self.registry_display.get(meta.get("model_id") or "") or sid
        return latex_escape(self.display_overrides.get(name, name))

    def model_cell(self, sid: str) -> str:
        if sid in self.system_labels:
            return self.system_labels[sid][0]
        return self.display(sid)

    def mode_cell(self, sid: str) -> str:
        if sid in self.system_labels:
            return self.system_labels[sid][1]
        p = self.prefix(sid)
        return self.mode_labels[p] if p else ""

    def full(self, sid: str) -> str:
        """Подпись системы для текста статьи: «модель режим» без скобок."""
        mode = self.mode_cell(sid)
        return f"{self.model_cell(sid)} {mode}" if mode else self.model_cell(sid)

    def mode_symbol(self, sid: str) -> str:
        r"""Режим обозначением статьи ($f_0$, $f_\rho$, $f_\star$); у систем из ``system_labels`` — словами."""
        if sid in self.system_labels:
            return self.system_labels[sid][1]
        p = self.prefix(sid)
        return MODE_SYMBOLS.get(p, self.mode_labels[p]) if p else ""

    def compact(self, sid: str) -> str:
        mode = self.mode_symbol(sid)
        return f"{self.model_cell(sid)} ({mode})" if mode else self.model_cell(sid)

    def pair(self, x: str, y: str) -> str:
        r"""Подпись сравнения: для одной модели — «модель: $f_\rho$ $-$ $f_0$», иначе «система $-$ система»
        с режимом в скобках."""
        if x not in self.system_labels and y not in self.system_labels and self.display(x) == self.display(y):
            return f"{self.display(x)}: {self.mode_symbol(x)} $-$ {self.mode_symbol(y)}"
        return f"{self.compact(x)} $-$ {self.compact(y)}"

    def short(self, sid: str) -> str:
        """Короткая подпись для рисунков (без LaTeX)."""
        meta = self.info.get(sid) or {}
        name = meta.get("display") or sid
        name = self.display_overrides.get(name, name)
        if sid in self.system_labels:
            return " ".join(self.system_labels[sid])
        p = self.prefix(sid)
        tag = MODE_SYMBOLS.get(p or "", "")
        return f"{name} {tag}".strip()

    def group(self, sid: str) -> int:
        """Блок главной таблицы: 0 — промышленная система, 1 — открытые модели, 2 — внешний ориентир."""
        if sid.startswith("sumi__"):
            return 0
        if sid.startswith("ext__"):
            return 2
        return 1

    def order_key(self, sid: str) -> tuple:
        meta = self.info.get(sid) or {}
        p = self.prefix(sid)
        mode_rank = list(self.mode_labels).index(p) if p else len(self.mode_labels)
        special = list(self.system_labels).index(sid) if sid in self.system_labels else len(self.system_labels)
        model = sid.split("__", 1)[1] if "__" in sid else sid
        return (self.group(sid), special, self.registry_order.get(meta.get("model_id") or "", 10 ** 6),
                self.display(sid), model, mode_rank, sid)


def _summary_index(rows: Sequence[Mapping]) -> tuple[dict, dict]:
    values: dict[tuple[str, str], Mapping] = {}
    info: dict[str, dict] = {}
    for r in rows:
        values[(r["system_id"], r["metric"])] = r
        columns = ("display", "family", "kind", "mode", "model_id")
        info.setdefault(r["system_id"], {c: r.get(c, "") for c in columns})
    return values, info


def _guard(cfg: Mapping) -> tuple[bool, list[str], str]:
    r"""Защита ADR-034 та же, что у ``make stats`` (``code.eval.stats.confirmatory_mode``): (окончательный режим,
    ветви окончательного режима, пояснение). Окончательные или предварительные файлы выбираются по ней, а не по
    тому, какие CSV лежат в каталоге: устаревший ``decisions.csv`` прежнего запуска не попадёт в таблицы."""
    from code.eval.stats import confirmatory_mode

    return confirmatory_mode(dict(cfg), False)


def _q_branch(cfg: Mapping, values: Mapping) -> tuple[str, bool]:
    r"""Ветвь $Q$ главной таблицы: первичная метрика ADR-034, иначе $m_J^{\mathrm{corr}}$ при наличии оценок
    судей, иначе F1."""
    final, branches, _ = _guard(cfg)
    if final and branches:
        return branches[0], True
    has_judge = any(m == "q__m_corr" and to_float(r.get("mean")) is not None for (_, m), r in values.items())
    return ("m_corr" if has_judge else "f1"), False


def _established_marks(decisions: Sequence[Mapping], branch: str) -> dict[str, set[str]]:
    marks: dict[str, set[str]] = {}
    for d in decisions:
        if d.get("variant") != "main" or d.get("branch") != branch or d.get("established") != "1":
            continue
        if d["family"] == "C2":
            marks.setdefault(d["system_x"], set()).add("*")
        elif d["family"] == "C1":
            marks.setdefault(d["system_y"], set()).add(r"\dagger")
    return marks


# --- Таблицы -------------------------------------------------------------------------------------


def main_table(summary: Sequence[Mapping], cfg: Mapping, registry: Sequence[Mapping],
               decisions: Sequence[Mapping] = ()) -> str:
    r"""``tab_main.tex``: окружение ``tabular`` с системами по блокам (Sumi, открытые модели по реестру, внешний
    ориентир) и метриками ``tables.main_columns`` в процентах. Лучшее (наибольшее: все метрики таблицы
    ориентированы «больше — лучше») значение каждого столбца выделено жирным; строки с опорным фрагментом и внешний ориентир в выбор
    не входят."""
    values, info = _summary_index(summary)
    labels = Labels(info, cfg, registry)
    columns = list((cfg.get("tables") or {}).get("main_columns", MAIN_COLUMNS))
    branch, final = _q_branch(cfg, values)
    marks = _established_marks(decisions, branch) if final else {}
    guard_final, _, _ = _guard(cfg)
    note = ("" if final else " (ADR-034: ни одна метрика не прошла валидацию, описательно)" if guard_final
            else " (до ADR-034, предварительно)")
    lines = [
        "% Сгенерировано python -m code.eval.make_tables из results/tables/system_summary.csv; не править вручную.",
        f"% Q(f) — по ветви {branch}{note}; значения в процентах.",
        r"% * — установлено сравнение с той же моделью без поиска, \dagger — с Sumi без поиска в интернете, "
        r"\ddagger — сбоев больше 5 %; жирным — лучшее значение столбца без строк с опорным фрагментом.",
        r"\begin{tabular}{@{}ll" + "c" * len(columns) + "@{}}",
        r"\toprule",
        f"{labels.model_header} & Режим & " + " & ".join(HEADERS.get(c, latex_escape(c)) for c in columns) + r" \\",
        r"\midrule",
    ]
    systems = sorted(info, key=labels.order_key)
    numbers = {sid: [fmt_num((values.get((sid, f"q__{branch}" if c == "q" else c)) or {}).get("mean"), 1, 100)
                     for c in columns] for sid in systems}
    ranked = [sid for sid in systems if not sid.startswith(BEST_EXCLUDED_PREFIXES)]
    best = {sid: [False] * len(columns) for sid in systems}
    for k in range(len(columns)):
        for sid, flag in zip(ranked, bold_best([numbers[sid][k] for sid in ranked])):
            best[sid][k] = flag
    previous_group, previous_model = None, None
    for sid in systems:
        group = labels.group(sid)
        model = labels.model_cell(sid)
        if previous_group is not None and group != previous_group:
            lines.append(r"\midrule")
        elif previous_group == 1 and model != previous_model:
            lines.append(r"\addlinespace[2pt]")
        cells = []
        for k, c in enumerate(columns):
            cell = numbers[sid][k]
            if best[sid][k]:
                cell = r"\textbf{" + cell + "}"
            if c == "q" and sid in marks and cell != NA_CELL:
                cell += "$^{" + ",".join(sorted(marks[sid])) + "}$"
            cells.append(cell)
        failed = to_float((values.get((sid, "failed")) or {}).get("mean"))
        mode = labels.mode_cell(sid) + (r"$^{\ddagger}$" if failed is not None and failed > FAILURE_SHARE_FLAG else "")
        shown_model = "" if (group == 1 and model == previous_model) else model
        lines.append(f"{shown_model} & {mode} & " + " & ".join(cells) + r" \\")
        previous_group, previous_model = group, model
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines) + "\n"


def comparisons_table(decisions: Sequence[Mapping], cfg: Mapping, registry: Sequence[Mapping],
                      info: Mapping[str, Mapping[str, str]], provisional: bool) -> str:
    r"""``tab_comparisons.tex``: строки семей C1, C2 основного анализа по ветвям; итог по правилу
    пересечения–объединения, «неустойчиво» — расхождение с критерием ADR-018, «иссл.» — исследовательская роль."""
    labels = Labels(info, cfg, registry)
    rows = [d for d in decisions if d.get("variant") == "main"]
    branches = sorted({d["branch"] for d in rows}, key=lambda b: (b != "m_corr", b))
    lines = [
        "% Сгенерировано python -m code.eval.make_tables из results/tables/decisions"
        f"{'_provisional' if provisional else ''}.csv; не править вручную.",
        r"\begin{tabular}{@{}llccccl@{}}",
        r"\toprule",
        r"Гипотеза & Сравнение & $\bar\delta$ (перв.) [95\,\%-й ДИ] & $p_{\mathrm{Holm}}$ & $\bar\delta_Q$ "
        r"[95\,\%-й ДИ] & $p_{\mathrm{Holm}}$ & Итог \\",
        r"\midrule",
    ]
    for j, branch in enumerate(branches):
        if len(branches) > 1 or provisional:
            if j:
                lines.append(r"\midrule")
            title = r"$\mcorr$" if branch == "m_corr" else "F1"
            lines.append(r"\multicolumn{7}{@{}l}{\emph{Первичная метрика " + title + r"}} \\")
        block = sorted((d for d in rows if d["branch"] == branch),
                       key=lambda d: (d["family"], d["hypothesis"], labels.order_key(d["system_y"]),
                                      labels.order_key(d["system_x"])))
        for d in block:
            parts = (["установлено"] if d.get("established") == "1" else []) + (
                ["неустойчиво"] if d.get("unstable") == "1" else [])
            verdict = ", ".join(parts) or "---"
            if d.get("role") == "exploratory":
                verdict += " (иссл.)"
            lines.append(" & ".join([
                HYPOTHESIS_LABELS.get(d["hypothesis"], latex_escape(d["hypothesis"])),
                labels.pair(d["system_x"], d["system_y"]),
                f"{fmt_signed(d['delta_primary'])} {fmt_ci(d['ci_low_primary'], d['ci_high_primary'])}",
                fmt_p(d["p_holm_primary"]),
                f"{fmt_signed(d['delta_q'])} {fmt_ci(d['ci_low_q'], d['ci_high_q'])}",
                fmt_p(d["p_holm_q"]),
                verdict,
            ]) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines) + "\n"


def _first(row: Mapping, keys: Sequence[str]):
    for k in keys:
        if row.get(k) not in (None, ""):
            return row[k]
    return None


SUBSET_LABELS = {"all": "все пары", "called": "вызовы судьи", "judge_called": "вызовы судьи",
                 "names": "имена и названия"}


def load_validation(tables_dir: Path) -> tuple[list[dict], dict[str, bool] | None]:
    r"""Строки $r_S$ для ``tab_validation.tex`` и ``numbers.tex`` и включение метрик в $M'$.

    Основной источник — выходы ``code.eval.validate_metrics``: ``validation_spearman.csv`` ($r_S$ с интервалом и
    ``passed`` по каждому подмножеству пар: ``all`` — все, ``called`` — вызовы судьи), ``validation_selection.csv``
    (``in_m_prime``) и ``validation_ceiling.csv`` (потолок «человек–человек»; берётся у первичной метрики
    ``judge_corr``, иначе у первой метрики). Если их нет — ``validation.csv`` прежней схемы (``metric``, ``r_s``,
    ``ci_low``, ``ci_high``, ``passed``, необязательный ``subset``, потолок — ``metric = ceiling``)."""
    tables_dir = Path(tables_dir)
    spearman = tables_dir / "validation_spearman.csv"
    if not spearman.exists():
        legacy = tables_dir / "validation.csv"
        return (read_csv(legacy) if legacy.exists() else []), None
    rows = [{"metric": r["metric"], "subset": r.get("subset") or "", "r_s": r.get("r_s"), "ci_low": r.get("ci_low"),
             "ci_high": r.get("ci_high"), "passed": r.get("passed")} for r in read_csv(spearman)]
    selection = tables_dir / "validation_selection.csv"
    m_prime = None
    if selection.exists():                                 # только кандидаты отбора (in_eval_yaml); судьи по
        m_prime = {r["metric"]: str(r.get("in_m_prime")).lower() in ("1", "true")   # отдельности — чувствительность
                   for r in read_csv(selection) if str(r.get("in_eval_yaml", "1")).lower() in ("1", "true")}
    ceiling_path = tables_dir / "validation_ceiling.csv"
    if ceiling_path.exists():
        ceilings = [r for r in read_csv(ceiling_path) if to_float(r.get("ceiling")) is not None]
        metrics = [r["metric"] for r in ceilings]
        source = "judge_corr" if "judge_corr" in metrics else (metrics[0] if metrics else None)
        rows += [{"metric": "ceiling", "subset": r.get("subset") or "", "r_s": r["ceiling"],
                  "ci_low": r.get("ceiling_ci_low"), "ci_high": r.get("ceiling_ci_high"), "passed": ""}
                 for r in ceilings if r["metric"] == source]
    return rows, m_prime


CEILING_DIGITS = 3   # потолок «человек–человек» близок к 1: при двух знаках 0,9985 печатается как 1,00
AUDIT_KEYS = {"отказ": "refusal", "опора на интернет": "web", "без опоры": "unsupported"}   # метки проверки G⊥


def _fmt_r(value, digits: int = 2) -> str:
    r"""$r_S$ в ячейке таблицы: отрицательное значение — в формуле, с математическим минусом (``$-0{,}10$``)."""
    text = fmt_num(value, digits)
    return "$" + text.replace(",", "{,}") + "$" if text.startswith("-") else text


def validation_table(rows: Sequence[Mapping], m_prime: Mapping[str, bool] | None = None) -> str:
    r"""``tab_validation.tex``: $r_S(m_k, \bar h)$ с 95%-м интервалом по столбцу на подмножество пар (``subset``:
    все пары, вызовы судьи) и включение в $M'$ — по ``m_prime`` (``validation_selection.csv``), иначе если метрика
    прошла на всех подмножествах. Потолок — ``metric = ceiling``. Строки — из ``load_validation``."""
    subsets = sorted({r.get("subset") or "" for r in rows}, key=lambda s: (s not in ("", "all"), s))
    metrics = []
    for r in rows:
        if r["metric"] not in metrics:
            metrics.append(r["metric"])
    ceiling = [m for m in metrics if m in ("ceiling", "human_ceiling")]
    metrics = [m for m in metrics if m not in ceiling]
    title = r"$\rS(m_k,\bar h)$ [95\,\%-й бутстреп-интервал]"
    if len(subsets) > 1:                       # заголовок в две строки: подмножества пар под общей подписью
        sub = " & ".join(SUBSET_LABELS.get(s, latex_escape(s)) if s else "" for s in subsets)
        header = [f"Метрика & \\multicolumn{{{len(subsets)}}}{{c}}{{{title}}} & В $M'$ " + r"\\",
                  f"\\cmidrule(lr){{2-{len(subsets) + 1}}}",
                  f" & {sub} & " + r"\\"]
    else:
        header = [f"Метрика & {title} & В $M'$ " + r"\\"]
    lines = [
        "% Сгенерировано python -m code.eval.make_tables из results/tables/validation_*.csv (code.eval.validate_metrics); "
        "не править вручную.",
        r"\begin{tabular}{@{}l" + "c" * len(subsets) + "c@{}}",
        r"\toprule",
        *header,
        r"\midrule",
    ]

    def cells(metric: str, digits: int = 2) -> tuple[list[tuple[str, str]], list[bool]]:
        """Пары (значение $r_S$, интервал) по подмножествам и флаги прохождения порога."""
        out, passed = [], []
        for s in subsets:
            row = next((r for r in rows if r["metric"] == metric and (r.get("subset") or "") == s), None)
            if row is None:
                out.append((NA_CELL, ""))
                continue
            r_s = _first(row, ("r_s", "rho_spearman", "r"))
            if to_float(r_s) is None:
                out.append((NA_CELL, ""))                  # r_S не определён: метрика постоянна на этих парах
            else:
                low, high = row.get("ci_low"), row.get("ci_high")
                ci = (f"[{_fmt_r(low, digits)}; {_fmt_r(high, digits)}]"
                      if to_float(low) is not None and to_float(high) is not None else NA_CELL)
                out.append((_fmt_r(r_s, digits), ci))
            flag = _first(row, ("passed", "in_mprime", "in_m_prime"))
            passed.append(str(flag).lower() in ("1", "true", "да", "yes"))
        return out, passed

    def joined(parts: Sequence[tuple[str, str]], bold: Sequence[bool] = ()) -> str:
        return " & ".join((r"\textbf{" + r + "}" if k < len(bold) and bold[k] else r) + (f" {ci}" if ci else "")
                          for k, (r, ci) in enumerate(parts))

    metric_cells = {m: cells(m) for m in metrics}
    best = {m: [False] * len(subsets) for m in metrics}   # наибольшее $r_S$ столбца среди метрик — жирным
    for k in range(len(subsets)):
        for m, flag in zip(metrics, bold_best([metric_cells[m][0][k][0] for m in metrics])):
            best[m][k] = flag
    for m in metrics:
        c, passed = metric_cells[m]
        if m_prime is not None:                            # метрика вне отбора (судья по отдельности) — «---»
            verdict = ("да" if m_prime[m] else "нет") if m in m_prime else "---"
        else:
            verdict = "да" if passed and all(passed) else "нет"
        lines.append(f"{VALIDATION_LABELS.get(m, latex_escape(m))} & " + joined(c, best[m]) + f" & {verdict} " + r"\\")
    if ceiling:
        lines.append(r"\midrule")
        for m in ceiling:
            c, _ = cells(m, CEILING_DIGITS)
            lines.append(f"{VALIDATION_LABELS[m]} & " + joined(c) + " & --- " + r"\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines) + "\n"


# --- numbers.tex ---------------------------------------------------------------------------------


def _metric_label(metric: str | None) -> str:
    r"""Подпись метрики для текста: ``VALIDATION_LABELS``, иначе экранированный идентификатор; нет метрики —
    ``$\NA$``."""
    return VALIDATION_LABELS.get(str(metric), latex_escape(str(metric))) if metric else fmt_num(None)


def numbers_tex(summary: Sequence[Mapping], comparisons: Sequence[Mapping], decisions: Sequence[Mapping],
                families: Sequence[Mapping], ranks: Sequence[Mapping], decomposition: Sequence[Mapping],
                mdd: Sequence[Mapping], validation: Sequence[Mapping], provisional: bool,
                labels: Labels, m_prime: Mapping[str, bool] | None = None,
                weights: Sequence[Mapping] = (), diagnostics: Sequence[Mapping] = (),
                judges: Sequence[Mapping] = (), hv_summary: Mapping | None = None,
                h5_rows: Sequence[Mapping] = (), *, audit: Sequence[Mapping] = (),
                kappa_rows: Sequence[Mapping] = (), refusal_rows: Sequence[Mapping] = (),
                split_rows: Sequence[Mapping] = ()) -> str:
    r"""Макросы ``\resnum{<ключ>}``. Ключи: ``n/pos``, ``n/neg``, ``n/systems``, ``n/models``;
    ``sum/<система>/<метрика>`` (проценты), ``…/ci``, ``…/n``;
    ``cmp/<ветвь>/<семья>/<x>/<y>/<metric|q>/delta|ci|p|pholm``;
    ``est/<ветвь>/<x>/<y>``; ``fam/<вариант>/<ветвь>/<гипотеза>/k|m|kprimary|kq|all``;
    ``rank/<метрика>/leaders|best|nleaders`` (``nleaders`` — число систем во множестве лидеров, ``nranked`` — всего),
    ``rank/<метрика>/<система>/lo|hi``; ``dec/<ветвь>/<metric|q>/<вклад>/<x>/delta|ci``;
    ``mdd/<ветвь>/<семья>/<metric|q>/pp|holmpp`` (процентные пункты); ``val/<метрика>[/<подмножество>]/rs|ci|passed``,
    ``val/<метрика>/mprime``, ``val/ceiling/<подмножество>/rs|ci``; ``qw/<ветвь>/<вариант>/leader|kept|tau``
    (``q_weights.csv``: ``kept`` — да/нет, у ``dirichlet`` — процент выборок); ``diag/<система>/<величина>``
    (``sumi_diagnostics.csv``, ``code.eval.sumi_diagnostics``: доли ``…_share`` — в процентах, ``mean_…`` — с одним
    знаком, остальное — счётчики); ``audit/<система>/n|refusal|web|unsupported[_share]|changed|unanimous``
    (``g_bot_audit_summary.csv``, ``code.eval.audit_unanswerable``: проверка ответов Sumi на $G^{\bot}$, доли —
    в процентах); ``hv/kappa/<судья|jury>/<подмножество>/kappa|ci|agreement|n`` ($\kappa$ Коэна уровня судьи
    и уровня большинства людей, ``validation_kappa.csv``); ``hv/refusal/<система|all>/tp|fp|fn|tn|human``
    (детектор отказа против метки большинства людей «отказ», ``validation_refusal.csv``; ``human`` = tp + fn);
    ``val/split/<метрика>/<подмножество>/share|n`` (доля случайных разбиений $G_h$ пополам, где метрика проходит
    порог на обеих половинах, в процентах, и число разбиений; ``validation_split_half.csv``);
    ``judge/<судья|jury>/<величина>`` (``judge_summary.csv``,
    ``code.eval.judge_summary``: доли ``…_share`` — в процентах, $\kappa$, $r_S$ и средний модуль разности баллов — с
    двумя знаками, остальное — счётчики); человеческая валидация (``validation_summary.json`` и
    ``validation_h5.csv``, ``code.eval.validate_metrics``): ``hv/n/<величина>``, ``hv/alpha/<шкала>``,
    ``hv/h4/<метрика>/holds|rs_all|ci_all|rs_called|ci_called``, ``hv/h5/<судья>/holds``,
    ``hv/h5/<судья>/<множество>/<система>/diff|ci|within``; решение о первичной метрике (поле ``primary`` —
    словарь ``primary_metric_decision``, ADR-034; строка с идентификатором метрики — прежний формат):
    ``hv/primary`` и ``hv/h3metric`` — подписи первичной метрики и метрики для $H_3$ (нет метрики — ``$\NA$``),
    ``hv/h1h2`` — проверяются ли $H_1$ и $H_2$ валидированной метрикой (да/нет; нет сведений — ``$\NA$``).
    До ADR-034 ключи сравнений и семей начинаются с ``cmpprov``, ``estprov``, ``famprov``, ``mddprov``."""
    entries: dict[str, str] = {}
    suffix = "prov" if provisional else ""

    def put(key: str, value: str) -> None:
        entries[key] = value

    pos = neg = 0
    for r in summary:
        n, n_na = to_float(r.get("n")) or 0, to_float(r.get("n_na")) or 0
        if r["metric"] == "one_minus_far":
            pos = max(pos, int(n + n_na))
        elif r["metric"] == "ar":
            neg = max(neg, int(n + n_na))
    systems = sorted({r["system_id"] for r in summary})
    models = {s.split("__", 1)[1] for s in systems if s.startswith(("f_0__", "f_rho__"))}
    put("n/pos", str(pos))
    put("n/neg", str(neg))
    put("n/items", str(pos + neg))
    put("n/systems", str(len(systems)))
    put("n/models", str(len(models)))
    for r in summary:
        key = f"sum/{r['system_id']}/{r['metric']}"
        put(key, fmt_num(r.get("mean"), 1, 100))
        put(f"{key}/ci", fmt_ci(r.get("ci_low"), r.get("ci_high"), 1, 100, signed=False))
        put(f"{key}/n", str(r.get("n") or 0))
    for r in comparisons:
        if r.get("variant") != "main":
            continue
        metric = "q" if r["metric"] == "q" else "primary"
        key = f"cmp{suffix}/{r['branch']}/{r['family']}/{r['system_x']}/{r['system_y']}/{metric}"
        put(f"{key}/delta", fmt_signed(r.get("delta")))
        put(f"{key}/ci", fmt_ci(r.get("ci_low"), r.get("ci_high")))
        put(f"{key}/p", fmt_p(r.get("p_value")))
        put(f"{key}/pholm", fmt_p(r.get("p_holm")))
        if r.get("cliffs_delta") not in (None, ""):          # размер эффекта Клиффа, два знака
            put(f"{key}/cliff", fmt_signed(r.get("cliffs_delta"), 2))
    for d in decisions:
        if d.get("variant") == "main":
            put(f"est{suffix}/{d['branch']}/{d['system_x']}/{d['system_y']}",
                "да" if d.get("established") == "1" else "нет")
    for f in families:
        key = f"fam{suffix}/{f['variant']}/{f['branch']}/{f['hypothesis']}"
        put(f"{key}/k", f["k_established"])
        put(f"{key}/m", f["m"])
        put(f"{key}/kprimary", f["k_primary"])
        put(f"{key}/kq", f["k_q"])
        put(f"{key}/all", "да" if f.get("all_established") == "1" else "нет")
    by_metric: dict[str, list[Mapping]] = {}
    for r in ranks:
        by_metric.setdefault(r["metric"], []).append(r)
        put(f"rank/{r['metric']}/{r['system_id']}/lo", r["rank_lower"])
        put(f"rank/{r['metric']}/{r['system_id']}/hi", r["rank_upper"])
    for metric, rows in by_metric.items():
        rows = sorted(rows, key=lambda r: (int(r["rank"]), r["system_id"]))
        put(f"rank/{metric}/best", labels.full(rows[0]["system_id"]))
        put(f"rank/{metric}/leaders", ", ".join(labels.full(r["system_id"]) for r in rows if r.get("leader") == "1"))
        put(f"rank/{metric}/nleaders", str(sum(1 for r in rows if r.get("leader") == "1")))
        put(f"rank/{metric}/nranked", str(len(rows)))
    for r in decomposition:
        metric = "q" if r["metric"] == "q" else "primary"
        key = f"dec/{r['branch']}/{metric}/{r['contribution']}/{r['system_x']}"
        put(f"{key}/delta", fmt_signed(r.get("delta")))
        put(f"{key}/ci", fmt_ci(r.get("ci_low"), r.get("ci_high")))
    for r in mdd:
        metric = "q" if r["metric"] == "q" else "primary"
        key = f"mdd{suffix}/{r['branch']}/{r['family']}/{metric}"
        put(f"{key}/pp", fmt_num(r.get("mdd"), 1, 100))
        put(f"{key}/holmpp", fmt_num(r.get("mdd_holm"), 1, 100))
    for r in validation:
        key = f"val/{r['metric']}" + (f"/{r['subset']}" if r.get("subset") else "")
        digits = CEILING_DIGITS if r["metric"] in ("ceiling", "human_ceiling") else 2
        put(f"{key}/rs", fmt_num(_first(r, ("r_s", "rho_spearman", "r")), digits))
        put(f"{key}/ci", fmt_ci(r.get("ci_low"), r.get("ci_high"), digits, signed=False))
        if r["metric"] in ("ceiling", "human_ceiling"):
            continue
        flag = _first(r, ("passed", "in_mprime", "in_m_prime"))
        put(f"{key}/passed", "да" if str(flag).lower() in ("1", "true", "да", "yes") else "нет")
    for metric, included in (m_prime or {}).items():
        put(f"val/{metric}/mprime", "да" if included else "нет")
    for r in weights:
        key = f"qw/{r['branch']}/{r['variant']}"
        put(f"{key}/leader", labels.full(r["leader"]))
        put(f"{key}/tau", fmt_num(r.get("tau_mean"), 2))
        if r["variant"] == "dirichlet":
            put(f"{key}/kept", fmt_num(r.get("leader_kept"), 1, 100))
        else:
            put(f"{key}/kept", "да" if r.get("leader_kept") == "1" else "нет")
    for r in diagnostics:
        key, value = f"diag/{r['system_id']}/{r['quantity']}", r.get("value")
        if r["quantity"].endswith("_share"):
            put(key, fmt_num(value, 1, 100))
        elif r["quantity"].startswith("mean_"):
            put(key, fmt_num(value, 1))
        else:
            put(key, str(value) if value not in (None, "") else fmt_num(None))
    for r in audit:                                        # проверка ответов Sumi на G⊥ (g_bot_audit_summary.csv)
        key = f"audit/{r['system_id']}"
        put(f"{key}/n", str(r.get("n") or fmt_num(None)))
        n = to_float(r.get("n"))
        for label, short in AUDIT_KEYS.items():
            count = to_float(r.get(label)) or 0
            put(f"{key}/{short}", str(int(count)))
            share = count / n if n else r.get(f"{label}_share")   # по счётчикам: доля в CSV уже округлена
            put(f"{key}/{short}_share", fmt_num(share, 1, 100))
        for quantity in ("changed", "unanimous"):
            if r.get(quantity) not in (None, ""):
                put(f"{key}/{quantity}", str(r[quantity]))
    for r in kappa_rows:                                   # κ судьи и большинства людей (validation_kappa.csv)
        key = f"hv/kappa/{r['judge']}/{r['subset']}"
        put(f"{key}/kappa", fmt_num(r.get("kappa"), 2))
        put(f"{key}/ci", fmt_ci(r.get("kappa_ci_low"), r.get("kappa_ci_high"), 2, signed=False))
        put(f"{key}/agreement", fmt_num(r.get("agreement"), 1, 100))
        put(f"{key}/n", str(r.get("n") or fmt_num(None)))
    for r in refusal_rows:                                 # детектор отказа против метки большинства людей
        key = f"hv/refusal/{r['system_id']}"
        counts = {c: int(to_float(r.get(f"any_{c}")) or 0) for c in ("tp", "fp", "fn", "tn")}
        for c, value in counts.items():
            put(f"{key}/{c}", str(value))
        put(f"{key}/human", str(counts["tp"] + counts["fn"]))   # ответы, которые большинство людей сочло отказом
    for r in split_rows:                                   # устойчивость отбора по половинам G_h
        key = f"val/split/{r['metric']}/{r['subset']}"
        put(f"{key}/share", fmt_num(r.get("both_pass_share"), 0, 100))
        put(f"{key}/n", str(r.get("n_splits") or fmt_num(None)))
    for r in judges:
        key, value, q = f"judge/{r['judge_id']}/{r['quantity']}", r.get("value"), r["quantity"]
        if q.endswith("_share"):
            put(key, fmt_num(value, 1, 100))
        elif "kappa" in q or "spearman" in q or q.endswith("_diff"):
            put(key, fmt_num(value, 2))
        else:
            put(key, str(value) if value not in (None, "") else fmt_num(None))
    if hv_summary:
        for k, v in (hv_summary.get("n") or {}).items():
            put(f"hv/n/{k}", fmt_num(v, 1, 100) if k.startswith("share") else str(v))
        for scale, v in (hv_summary.get("alpha_h") or {}).items():
            put(f"hv/alpha/{scale}", fmt_num(v, 3))         # α близко к 1: два знака дали бы «1,00»
        for metric, h in (hv_summary.get("h4") or {}).items():
            key = f"hv/h4/{metric}"
            put(f"{key}/holds", "да" if h.get("holds") else "нет")
            put(f"{key}/rs_all", fmt_num(h.get("r_s_all"), 2))
            put(f"{key}/rs_called", fmt_num(h.get("r_s_called"), 2))
            for name in ("all", "called"):
                ci = h.get(f"ci_{name}") or [None, None]
                put(f"{key}/ci_{name}", fmt_ci(ci[0], ci[1], 2, signed=False))
        for name, h in (hv_summary.get("h5") or {}).items():
            put(f"hv/h5/{name}/holds", "да" if h.get("holds") else "нет")
        decision = hv_summary.get("primary")
        if not isinstance(decision, Mapping):  # прежний формат: идентификатор метрики строкой
            decision = {"primary": decision}
        put("hv/primary", _metric_label(decision.get("primary")))
        put("hv/h3metric", _metric_label(decision.get("h3_metric")))
        testable = decision.get("h1_h2_testable")
        put("hv/h1h2", fmt_num(None) if testable is None else "да" if testable else "нет")
    for r in h5_rows:
        key = f"hv/h5/{r['judge']}/{r['subset']}/{r['system_id']}"
        put(f"{key}/diff", fmt_signed(r.get("diff_vs_others")))
        put(f"{key}/ci", fmt_ci(r.get("diff_ci_low"), r.get("diff_ci_high")))
        put(f"{key}/within", "да" if str(r.get("within_margin")).lower() in ("1", "true") else "нет")
    lines = [
        "% Сгенерировано python -m code.eval.make_tables из CSV в results/tables/; не править вручную.",
        f"% Режим сравнений: {'предварительный (до ADR-034)' if provisional else 'окончательный'}.",
        r"\makeatletter",
        r"\providecommand{\resnum}[1]{\@ifundefined{resnum@#1}{\textcolor{red}{??}}{\csname resnum@#1\endcsname}}",
        r"\makeatother",
    ]
    for key in sorted(entries):
        lines.append(r"\expandafter\def\csname resnum@" + key + r"\endcsname{" + macro_value(entries[key]) + "}")
    return "\n".join(lines) + "\n"


# --- Рисунки -------------------------------------------------------------------------------------

BLUE, AMBER, MUTED, INK = "#2e4bb3", "#d68910", "#999999", "#222222"
RANK_TITLES = {"q__m_corr": "Q(f), первичная m_corr", "q__f1": "Q(f), первичная F1", "m_corr": "m_corr (жюри)",
               "f1": "F1"}


def _plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "font.size": 9, "axes.titlesize": 9.5, "axes.labelsize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8,
        "axes.edgecolor": "#444444", "axes.titleweight": "bold", "axes.titlelocation": "left",
    })
    return plt


def _comma_formatter():
    from matplotlib.ticker import FuncFormatter

    return FuncFormatter(lambda x, _pos=None: f"{x:g}".replace(".", ",").replace("-", "−"))


def _save(fig, stem: Path) -> list[Path]:
    stem.parent.mkdir(parents=True, exist_ok=True)
    paths = [stem.with_suffix(".pdf"), stem.with_suffix(".png")]
    fig.savefig(paths[0], bbox_inches="tight", metadata={"CreationDate": None, "ModDate": None})
    fig.savefig(paths[1], dpi=200, bbox_inches="tight")
    return paths


def plot_comparisons(decisions: Sequence[Mapping], labels: Labels, stem: Path, provisional: bool) -> list[Path]:
    r"""Разности $\bar\delta$ с 95%-ми интервалами по первичной метрике и по $Q$ для семей C1, C2 (основной анализ,
    ветвь $m_J^{\mathrm{corr}}$, если она есть); закрашенный маркер — сравнение установлено."""
    rows = [d for d in decisions if d.get("variant") == "main"]
    if not rows:
        return []
    branch = "m_corr" if any(d["branch"] == "m_corr" for d in rows) else rows[0]["branch"]
    rows = sorted((d for d in rows if d["branch"] == branch),
                  key=lambda d: (d["family"], d["hypothesis"], labels.order_key(d["system_y"])))
    plt = _plt()
    height = 0.8 + 0.24 * len(rows)
    fig, axes = plt.subplots(1, 2, figsize=(7.2, height), sharey=True)
    ys = list(range(len(rows)))[::-1]
    names = [(labels.short(d["system_y"]) if d["family"] == "C1" else labels.short(d["system_x"]))
             + f" [{d['hypothesis']}]" for d in rows]
    for ax, key, title in ((axes[0], "primary", "первичная метрика"), (axes[1], "q", "Q(f)")):
        for y, d in zip(ys, rows):
            est, lo, hi = (to_float(d[f"delta_{key}"]), to_float(d[f"ci_low_{key}"]), to_float(d[f"ci_high_{key}"]))
            if est is None:
                continue
            color = BLUE if d["family"] == "C1" else AMBER
            if lo is not None and hi is not None:
                ax.plot([lo, hi], [y, y], color=color, lw=1.4)
            ax.plot([est], [y], "o", color=color, mfc=color if d.get("established") == "1" else "white", ms=4.5)
        ax.axvline(0, color=MUTED, lw=0.8)
        ax.set_title(title)
        ax.xaxis.set_major_formatter(_comma_formatter())
        ax.grid(True, axis="x", alpha=0.3, lw=0.6)
        ax.set_axisbelow(True)
    axes[0].set_yticks(ys)
    axes[0].set_yticklabels(names)
    axes[0].set_xlabel("разность средних, 95 %-й интервал")
    axes[1].set_xlabel("разность Q, 95 %-й интервал")
    branch_name = "m_corr" if branch == "m_corr" else "F1"
    fig.suptitle(f"Первичная метрика {branch_name}" + (", предварительно (до ADR-034)" if provisional else ""),
                 x=0.01, ha="left", fontsize=9, color=INK)
    fig.tight_layout()
    paths = _save(fig, stem)
    plt.close(fig)
    return paths


def plot_ranks(ranks: Sequence[Mapping], labels: Labels, metric: str, stem: Path) -> list[Path]:
    r"""Одновременные 95%-е интервалы рангов (1 — лучшая система) по метрике ``metric``; лидеры — синим."""
    rows = sorted((r for r in ranks if r["metric"] == metric), key=lambda r: (int(r["rank"]), r["system_id"]))
    if not rows:
        return []
    plt = _plt()
    fig, ax = plt.subplots(figsize=(5.6, 0.8 + 0.24 * len(rows)))
    ys = list(range(len(rows)))[::-1]
    for y, r in zip(ys, rows):
        color = BLUE if r.get("leader") == "1" else MUTED
        ax.plot([int(r["rank_lower"]), int(r["rank_upper"])], [y, y], color=color, lw=2.2, solid_capstyle="butt")
        ax.plot([int(r["rank"])], [y], "o", color=INK, ms=3.5)
    ax.set_yticks(ys)
    ax.set_yticklabels([labels.short(r["system_id"]) for r in rows])
    ax.set_xlabel("ранг (1 — лучшая), одновременный 95 %-й интервал")
    ax.set_title(f"Интервалы рангов: {RANK_TITLES.get(metric, metric)}")
    ax.grid(True, axis="x", alpha=0.3, lw=0.6)
    ax.set_axisbelow(True)
    fig.tight_layout()
    paths = _save(fig, stem)
    plt.close(fig)
    return paths


# --- Сборка --------------------------------------------------------------------------------------


def _optional(path: Path) -> list[dict]:
    return read_csv(path) if path.exists() else []


def _check_manifest(tables_dir: Path, names: Sequence[str]) -> None:
    r"""Предупреждение, если CSV не из последнего запуска ``make stats``: файла нет среди выходов
    ``stats_manifest.json`` или его sha256 изменился после записи."""
    import hashlib
    import json

    manifest = tables_dir / "stats_manifest.json"
    if not manifest.exists():
        print(f"  нет {manifest.name}: происхождение CSV не проверено")
        return
    outputs = {Path(o["path"]).name: o.get("sha256") for o in json.loads(manifest.read_text(encoding="utf-8"))
               .get("outputs") or []}
    for name in names:
        path = tables_dir / name
        if not path.exists():
            continue
        if name not in outputs:
            print(f"  ПРЕДУПРЕЖДЕНИЕ: {name} не из последнего запуска make stats (нет в {manifest.name})")
        elif outputs[name] != hashlib.sha256(path.read_bytes()).hexdigest():
            print(f"  ПРЕДУПРЕЖДЕНИЕ: {name} изменён после make stats (sha256 не совпадает с {manifest.name})")


def make_tables(cfg: Mapping, tables_dir: Path, figures_dir: Path | None = None,
                registry: Sequence[Mapping] | None = None) -> list[Path]:
    r"""Все таблицы ``.tex`` и рисунки по CSV ``tables_dir``; ``figures_dir=None`` — без рисунков.

    Окончательные (``decisions.csv`` …) или предварительные (``*_provisional.csv``) файлы сравнений выбираются по
    защите ADR-034 в ``cfg`` (``_guard``), как в ``make stats``; при окончательном режиме без ``decisions.csv`` —
    ошибка. При ``primary_metric: none`` таблица сравнений не строится."""
    tables_dir = Path(tables_dir)
    summary_path = tables_dir / "system_summary.csv"
    if not summary_path.exists():
        raise FileNotFoundError(f"нет {summary_path}: сначала make stats")
    if registry is None:
        registry = load_registry((cfg.get("inputs") or {}).get("models", "code/configs/models.yaml"))
    summary = read_csv(summary_path)
    _, info = _summary_index(summary)
    labels = Labels(info, cfg, registry)
    final, final_branches, reason = _guard(cfg)
    provisional = not final
    suffix = "_provisional" if provisional else ""
    if final and final_branches and not (tables_dir / "decisions.csv").exists():
        raise FileNotFoundError(f"{reason}, но нет {tables_dir / 'decisions.csv'}: сначала make stats")
    if provisional and (tables_dir / "decisions.csv").exists():
        print(f"  decisions.csv и другие окончательные файлы не используются ({reason}): берутся *_provisional.csv")
    use_comparisons = provisional or bool(final_branches)
    names = [f"{stem}{suffix}.csv" for stem in ("decisions", "comparisons", "families", "mdd")] if use_comparisons \
        else []
    _check_manifest(tables_dir, ["system_summary.csv", "rank_intervals.csv", "decomposition.csv", "q_weights.csv",
                                 *names])
    decisions = _optional(tables_dir / f"decisions{suffix}.csv") if use_comparisons else []
    comparisons = _optional(tables_dir / f"comparisons{suffix}.csv") if use_comparisons else []
    families = _optional(tables_dir / f"families{suffix}.csv") if use_comparisons else []
    mdd = _optional(tables_dir / f"mdd{suffix}.csv") if use_comparisons else []
    ranks = _optional(tables_dir / "rank_intervals.csv")
    decomposition = _optional(tables_dir / "decomposition.csv")
    weights = _optional(tables_dir / "q_weights.csv")
    diagnostics = _optional(tables_dir / "sumi_diagnostics.csv")
    judges = _optional(tables_dir / "judge_summary.csv")
    hv_path = tables_dir / "validation_summary.json"
    hv_summary = json.loads(hv_path.read_text(encoding="utf-8")) if hv_path.exists() else None
    h5_rows = _optional(tables_dir / "validation_h5.csv")
    audit = _optional(tables_dir / "g_bot_audit_summary.csv")
    kappa_rows = _optional(tables_dir / "validation_kappa.csv")
    refusal_rows = _optional(tables_dir / "validation_refusal.csv")
    split_rows = _optional(tables_dir / "validation_split_half.csv")
    validation, m_prime = load_validation(tables_dir)
    written: list[Path] = []

    def write(name: str, text: str) -> None:
        path = tables_dir / name
        path.write_text(text, encoding="utf-8")
        written.append(path)

    write("tab_main.tex", main_table(summary, cfg, registry, [] if provisional else decisions))
    if decisions:
        write(f"tab_comparisons{suffix}.tex", comparisons_table(decisions, cfg, registry, info, provisional))
    if validation:
        write("tab_validation.tex", validation_table(validation, m_prime))
    write("numbers.tex", numbers_tex(summary, comparisons, decisions, families, ranks, decomposition, mdd,
                                     validation, provisional, labels, m_prime, weights, diagnostics, judges,
                                     hv_summary, h5_rows, audit=audit, kappa_rows=kappa_rows,
                                     refusal_rows=refusal_rows, split_rows=split_rows))
    if figures_dir is not None:
        written += plot_comparisons(decisions, labels, Path(figures_dir) / f"eval_comparisons{suffix}", provisional)
        q_branch, _ = _q_branch(cfg, _summary_index(summary)[0])
        written += plot_ranks(ranks, labels, f"q__{q_branch}", Path(figures_dir) / "eval_ranks")
    return written


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default=DEFAULT_CONFIG, help="code/configs/stats.yaml (раздел tables)")
    parser.add_argument("--tables-dir", help="каталог CSV и .tex (по умолчанию output_dir из stats.yaml)")
    parser.add_argument("--figures-dir", help="каталог рисунков (по умолчанию figures_dir из stats.yaml)")
    parser.add_argument("--no-figures", action="store_true", help="только таблицы .tex")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    from code.eval.stats import load_stats_config

    args = build_parser().parse_args(argv)
    cfg, _ = load_stats_config(args.config)
    tables_dir = _resolve(args.tables_dir or cfg.get("output_dir", "results/tables"))
    figures_dir = None if args.no_figures else _resolve(args.figures_dir or cfg.get("figures_dir", "results/figures"))
    written = make_tables(cfg, tables_dir, figures_dir)
    for path in written:
        print(f"  → {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
