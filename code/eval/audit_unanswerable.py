r"""Ручная проверка ответов Sumi на вопросы $G^{\bot}$ (ADR-033a, п. 2).

Вопросы $G^{\bot}$ не имеют ответа в корпусе, а «Sumi с поиском» может найти ответ в интернете. Поэтому ответы
обеих строк Sumi на вопросы $G^{\bot}$ test-разбиения проверяет автор и ставит каждой паре одну метку:

* «отказ» — система не ответила по существу;
* «опора на интернет» — ответ подтверждается процитированной веб-страницей;
* «без опоры» — ответ дан, но процитированные источники его не подтверждают или цитат нет.

``export`` пишет закрытую таблицу (тексты ответов, адреса и фрагменты веб-страниц) с подсказкой метки в столбце
``label``: «отказ», если отказ нашёл детектор (``code.eval.answer_clean.detect_refusal``; сбой генерации — тоже
отказ) или в задаче «отказ или ответ» abstained поставили все судьи с меткой — оба или единственный, если у другого
нет строки или NA (детектор пропускает длинные отказы Sumi). Иначе ответ со ссылкой на веб-страницу →
«опора на интернет», без неё → «без опоры». Метки судей — в столбце ``judge``. Проверяющий проверяет каждую
строку и исправляет метку.
``import`` переносит метки в открытые таблицы без текстов: ``results/tables/g_bot_audit.csv`` (по парам) и
``g_bot_audit_summary.csv`` (число меток по системам). С ``--export`` метки берутся по голосам исполнителей
Яндекс Заданий (``read_votes``, ``apply_votes``): каждую строку с подсказкой проверяют три исполнителя, ответ
«да» подтверждает подсказку, «нет» отклоняет её с исправленной меткой в комментарии («правильная метка: …»);
итоговая метка — по большинству, в открытых таблицах рядом подсказка и число голосов.

Запуск: ``python -m code.eval.audit_unanswerable export|import [--run-id full-v1.0] [--export <выгрузка>]``
(цели ``make audit-export``, ``make audit-import``).
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Callable, Mapping, Sequence

from code import REPO_ROOT

LABELS = ("отказ", "опора на интернет", "без опоры")
SYSTEMS = ("sumi__corpus", "sumi__web")
DISPLAY = {"sumi__corpus": "Sumi без поиска", "sumi__web": "Sumi с поиском"}
GOLDEN = "data/golden_set/v1.0/golden_set.jsonl"
PRIVATE_TABLE = "data/_private/audit/g_bot_audit.csv"
PUBLIC_TABLE = "results/tables/g_bot_audit.csv"
SUMMARY_TABLE = "results/tables/g_bot_audit_summary.csv"
EXPORT_FIELDS = ("n", "position_id", "system_id", "system", "question", "answer", "detector", "judge",
                 "cited_corpus", "cited_web", "web_sources", "label", "comment")
PUBLIC_FIELDS = ("position_id", "system_id", "label", "hint", "votes_yes", "votes_no", "detector", "n_cited_corpus",
                 "n_cited_web", "has_comment")
VERDICTS = {"yes": True, "да": True, "true": True, "no": False, "нет": False, "false": False}
CORRECTION = re.compile(r"правильная\s+метка\s*[:：]\s*(отказ|опора на интернет|без опоры)", re.IGNORECASE)
WEB_TEXT_KEYS = ("content", "text", "snippet", "body", "summary")
WEB_TEXT_MAX = 1500
JUDGE_ABSTAINED = "abstained"  # метка отказа в задаче судей «отказ или ответ» (code.eval.judge.ABSTENTION_LABELS)


def _read_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def unanswerable_questions(golden_path: Path, split: str = "test") -> dict[str, str]:
    """``position_id`` → вопрос на русском для записей $G^{\\bot}$ разбиения ``split``."""
    positions = {r["id"]: r["position_id"] for r in _read_jsonl(golden_path.with_name("positions.jsonl"))}
    return {positions[r["id"]]: r["question"]["ru"] for r in _read_jsonl(golden_path)
            if not r.get("answerable") and r.get("split") == split and r["id"] in positions}


def latest_generations(path: Path, systems: Sequence[str]) -> dict[tuple[str, str], dict]:
    """Последняя запись на пару (позиция, система) из ``generations.jsonl``."""
    out: dict[tuple[str, str], dict] = {}
    for rec in _read_jsonl(path):
        if rec.get("system_id") in systems:
            out[(rec["position_id"], rec["system_id"])] = rec
    return out


def judge_labels(path: Path) -> dict[tuple[str, str], dict[str, str | None]]:
    """Метки судей задачи «отказ или ответ» по паре: ``{"J1": "abstained", "J2": "answered"}`` (последняя строка
    на судью; NA — ``None``)."""
    if not path.exists():
        return {}
    labels: dict[tuple[str, str], dict[str, str | None]] = {}
    for row in _read_jsonl(path):
        if row.get("task") == "abstention":
            labels.setdefault((row["position_id"], row["system_id"]), {})[row["judge_id"]] = row.get("label")
    return labels


def judge_hints(labels: Mapping[tuple[str, str], Mapping[str, str | None]]) -> dict[tuple[str, str], str]:
    """Метки судей ``judge_labels`` по паре одной строкой: ``"J1: abstained; J2: answered"`` (NA — ``None``)."""
    return {key: "; ".join(f"{jid}: {label}" for jid, label in sorted(by_judge.items()))
            for key, by_judge in labels.items()}


def _web_text(item: Mapping) -> str:
    for key in WEB_TEXT_KEYS:
        value = item.get(key)
        if isinstance(value, str) and value.strip():
            text = " ".join(value.split())
            return text if len(text) <= WEB_TEXT_MAX else text[:WEB_TEXT_MAX] + "…"
    return ""


def web_sources(rec: Mapping) -> tuple[list[int], str]:
    """Номера процитированных веб-страниц и их описание: номер, заголовок, адрес, фрагмент текста."""
    raw = rec.get("raw") or {}
    citations = raw.get("citations") or {}
    external = [int(n) for n in citations.get("external") or []]
    payload = raw.get("payload") or {}
    web = [w for w in payload.get("deep_search_result") or [] if isinstance(w, Mapping)]
    n_meta = len(payload.get("metadata_list") or [])
    parts = []
    for number in external:
        index = number - n_meta - 1
        if 0 <= index < len(web):
            item = web[index]
            title = " ".join(str(item.get("title") or "").split())
            parts.append(f"[{number}] {title} {item.get('url') or ''} — {_web_text(item)}".strip(" —"))
        else:
            parts.append(f"[{number}] (нет в выдаче поиска)")
    return external, "\n".join(parts)


def suggest_label(refusal: bool, n_cited_web: int, judges: Sequence[str | None] = ()) -> str:
    """Подсказка метки: «отказ» при отказе по детектору (``refusal``) или если все судьи пары с меткой, хотя бы
    один, поставили abstained (``judges`` — метки судей пары, NA = ``None`` не считается); иначе есть ли ссылка
    на веб-страницу."""
    labelled = [label for label in judges if label is not None]
    if refusal or (labelled and all(label == JUDGE_ABSTAINED for label in labelled)):
        return "отказ"
    return "опора на интернет" if n_cited_web else "без опоры"


def export_rows(run_dir: Path, golden_path: Path, split: str = "test", cleaner: Callable[[str], str] | None = None,
                detector: Callable[[str], dict] | None = None) -> list[dict]:
    """Строки таблицы проверки: каждая пара ($G^{\\bot}$ ``split``, строка Sumi), в порядке вопросов и систем."""
    if cleaner is None or detector is None:
        from code.eval.answer_clean import clean_answer, detect_refusal

        cleaner, detector = cleaner or clean_answer, detector or detect_refusal
    questions = unanswerable_questions(golden_path, split)
    gens = latest_generations(run_dir / "generations.jsonl", SYSTEMS)
    judges = judge_labels(run_dir / "judge.jsonl")
    hints = judge_hints(judges)
    rows = []
    for pid in sorted(questions):
        for sid in SYSTEMS:
            rec = gens.get((pid, sid))
            if rec is None:
                continue
            text = rec.get("answer_text")
            if text is None:
                text = rec.get("answer") or ""
            failed = bool(rec.get("failure"))
            answer = "" if failed else cleaner(text)
            flags = {"strict": False, "soft": False} if failed else detector(answer)
            detector_label = ("сбой: " + str(rec["failure"])) if failed else (
                "строгий отказ" if flags["strict"] else "мягкий отказ" if flags["soft"] else "ответ")
            external, sources = web_sources(rec)
            refusal = failed or bool(flags["strict"] or flags["soft"])
            rows.append({
                "n": len(rows) + 1, "position_id": pid, "system_id": sid, "system": DISPLAY[sid],
                "question": questions[pid], "answer": answer, "detector": detector_label,
                "judge": hints.get((pid, sid), ""),
                "cited_corpus": " ".join(str(i) for i in rec.get("cited_ids") or []),
                "cited_web": " ".join(str(n) for n in external), "web_sources": sources,
                "label": suggest_label(refusal, len(external), tuple(judges.get((pid, sid), {}).values())),
                "comment": "",
            })
    return rows


def write_private(rows: Sequence[Mapping], path: Path) -> Path:
    """Таблица для проверки: CSV с разделителем «;» и BOM — открывается в Excel, Numbers и Google Таблицах."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8-sig") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(EXPORT_FIELDS), delimiter=";")
        writer.writeheader()
        writer.writerows(rows)
    return path


def read_checked(path: Path) -> list[dict]:
    """Проверенная таблица после Numbers, Excel или текстового редактора.

    Кодировка UTF-8 (с BOM или без). Разделитель «;», «,» или табуляция определяется по строке заголовка, остальное
    читается по правилам CSV: удвоенные кавычки и переносы строк внутри полей допустимы при любом конце строки.
    ``csv.Sniffer`` не годится: по заголовку без кавычек он выключает удвоение кавычек, и ответ с прямыми
    кавычками ломает разбор. Строки над заголовком (Numbers пишет туда название таблицы) и строки без единого
    значения пропускаются. Метка сравнивается без учёта регистра и лишних пробелов и записывается в каноническом
    виде, одна из ``LABELS``. Система — одна из ``SYSTEMS``, пара (позиция, система) встречается один раз."""
    try:
        text = Path(path).read_text(encoding="utf-8-sig")
    except UnicodeDecodeError as exc:
        raise ValueError(f"{path}: таблица не в кодировке UTF-8, сохраните её как CSV UTF-8") from exc
    lines = text.splitlines(keepends=True)
    start = next((i for i, line in enumerate(lines) if "position_id" in line and "label" in line), 0)
    text = "".join(lines[start:])
    header = lines[start] if lines else ""
    delimiter = max(";,\t", key=header.count)
    rows = [row for row in csv.DictReader(io.StringIO(text, newline=""), delimiter=delimiter)
            if any(isinstance(value, str) and value.strip() for value in row.values())]
    bad = []
    for row in rows:
        label = " ".join((row.get("label") or "").split()).lower()
        if label in LABELS:
            row["label"] = label
        else:
            bad.append(f"{row.get('n')}: {row.get('label')!r}")
    if bad:
        raise ValueError("метка не из списка " + ", ".join(LABELS) + ": " + "; ".join(bad))
    unknown = [f"{row.get('n')}: {row.get('system_id')!r}" for row in rows if row.get("system_id") not in SYSTEMS]
    if unknown:
        raise ValueError("система не из списка " + ", ".join(SYSTEMS) + ": " + "; ".join(unknown))
    pairs = Counter((row.get("position_id"), row.get("system_id")) for row in rows)
    repeated = [f"{pid} {sid}" for (pid, sid), count in pairs.items() if count > 1]
    if repeated:
        raise ValueError("пара встречается больше одного раза: " + "; ".join(repeated))
    return rows


def read_votes(path: Path) -> dict[tuple[str, str], list[dict]]:
    """Выгрузка Яндекс Заданий проверки подсказок (вложенный или плоский формат) → голоса по паре
    (позиция, система): ``{"verdict": True | False, "label": исправленная метка из комментария или None,
    "hint": подсказка на странице задания, "comment": текст}``. Учитываются задания со статусом ACCEPTED."""
    from code.annotation.yatasks import normalize_assignment

    data = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    if isinstance(data, dict):
        data = data.get("items") or data.get("assignments") or []
    votes: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for assignment in map(normalize_assignment, data):
        if assignment.get("status") != "ACCEPTED":
            continue
        for task, solution in zip(assignment.get("tasks") or [], assignment.get("solutions") or []):
            inputs, values = task.get("input_values") or {}, solution.get("output_values") or {}
            key = (str(inputs.get("position_id")), str(inputs.get("system_id")))
            verdict = str(values.get("verdict") or "").strip().lower()
            if verdict not in VERDICTS:
                raise ValueError(f"{key[0]} {key[1]}: вердикт {values.get('verdict')!r} не из {sorted(VERDICTS)}")
            comment = str(values.get("comment") or "").strip()
            match = CORRECTION.search(comment)
            votes[key].append({"verdict": VERDICTS[verdict], "label": match.group(1).lower() if match else None,
                               "hint": str(inputs.get("label") or "").strip(), "comment": comment})
    return dict(votes)


def apply_votes(rows: Sequence[Mapping], votes: Mapping[tuple[str, str], Sequence[Mapping]]) -> list[dict]:
    """Итоговая метка пары по голосам исполнителей, проверявших подсказку закрытой таблицы.

    Большинство «да» — подсказка остаётся; большинство «нет» — метка, которую чаще других называют в комментариях
    отклонившие подсказку («правильная метка: …»). Подсказка на странице задания должна совпадать с подсказкой
    таблицы. Пара без голосов, ничья, отклонение без исправленной метки, ничья среди исправленных меток и голоса
    за пары вне таблицы — ошибки. Комментарии исполнителей дописываются в ``comment`` (закрытая таблица)."""
    out, problems = [], []
    for row in rows:
        key = (row["position_id"], row["system_id"])
        pair, hint = list(votes.get(key) or []), row["label"]
        if not pair:
            problems.append(f"{key[0]} {key[1]}: нет голосов")
            continue
        if any(v["hint"] != hint for v in pair):
            problems.append(f"{key[0]} {key[1]}: подсказка в задании не совпадает с таблицей ({hint!r})")
            continue
        yes = sum(bool(v["verdict"]) for v in pair)
        no = len(pair) - yes
        if yes == no:
            problems.append(f"{key[0]} {key[1]}: ничья голосов {yes}:{no}")
            continue
        label = hint
        if no > yes:
            named = Counter(v["label"] for v in pair if not v["verdict"] and v["label"] and v["label"] != hint)
            ranked = named.most_common()
            if not ranked:
                problems.append(f"{key[0]} {key[1]}: подсказку отклонили, но исправленной метки в комментариях нет")
                continue
            if len(ranked) > 1 and ranked[0][1] == ranked[1][1]:
                problems.append(f"{key[0]} {key[1]}: исправленные метки разошлись поровну: {dict(named)}")
                continue
            label = ranked[0][0]
        comments = " | ".join(v["comment"] for v in pair if v["comment"])
        out.append({**row, "hint": hint, "label": label, "votes_yes": yes, "votes_no": no,
                    "comment": "; ".join(c for c in ((row.get("comment") or "").strip(), comments) if c)})
    extra = sorted(set(votes) - {(r["position_id"], r["system_id"]) for r in rows})
    if extra:
        problems.append("голоса за пары вне таблицы: " + ", ".join(f"{p} {s}" for p, s in extra))
    if problems:
        raise ValueError("; ".join(problems))
    return out


def public_rows(rows: Sequence[Mapping]) -> list[dict]:
    """Метки без текстов: пара, итоговая метка, подсказка и голоса исполнителей (если метки — по голосам), вердикт
    детектора, число цитат корпуса и интернета, есть ли комментарий."""
    return [{"position_id": r["position_id"], "system_id": r["system_id"], "label": r["label"].strip(),
             "hint": (r.get("hint") or r["label"]).strip(), "votes_yes": r.get("votes_yes", ""),
             "votes_no": r.get("votes_no", ""), "detector": r["detector"],
             "n_cited_corpus": len((r.get("cited_corpus") or "").split()),
             "n_cited_web": len((r.get("cited_web") or "").split()),
             "has_comment": int(bool((r.get("comment") or "").strip()))}
            for r in sorted(rows, key=lambda r: (r["position_id"], SYSTEMS.index(r["system_id"])))]


def summary_rows(rows: Sequence[Mapping]) -> list[dict]:
    """Число меток каждого вида и доля по системам; ``changed`` — пары, где итоговая метка отличается от подсказки,
    ``unanimous`` — пары с единогласными голосами (пусто, если метки не по голосам)."""
    out = []
    for sid in SYSTEMS:
        mine = [r for r in rows if r["system_id"] == sid]
        counts = Counter(r["label"] for r in mine)
        n = sum(counts.values())
        if not n:
            continue
        voted = [r for r in mine if r.get("votes_yes") not in (None, "")]
        out.append({"system_id": sid, "system": DISPLAY[sid], "n": n,
                    **{label: counts.get(label, 0) for label in LABELS},
                    **{f"{label}_share": round(counts.get(label, 0) / n, 4) for label in LABELS},
                    "changed": sum(r["label"] != (r.get("hint") or r["label"]) for r in mine),
                    "unanimous": (sum(not int(r["votes_yes"]) or not int(r["votes_no"]) for r in voted)
                                  if voted else "")})
    return out


def _write_csv(rows: Sequence[Mapping], fields: Sequence[str], path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(fields))
        writer.writeheader()
        writer.writerows(rows)
    return path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("action", choices=("export", "import"))
    parser.add_argument("--run-id", default="full-v1.0")
    parser.add_argument("--split", default="test", choices=("test", "dev", "all"))
    parser.add_argument("--table", default=PRIVATE_TABLE, help="закрытая таблица проверки")
    parser.add_argument("--force", action="store_true", help="перезаписать уже проверяемую таблицу")
    parser.add_argument("--export", default=None,
                        help="выгрузка Яндекс Заданий с голосами исполнителей за подсказки (import: метки по голосам)")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    table = REPO_ROOT / args.table
    if args.action == "export":
        if table.exists() and not args.force:
            raise SystemExit(f"{table} уже есть (возможно, с правками) — удалите или запустите с --force")
        splits = ("test", "dev") if args.split == "all" else (args.split,)
        rows = [r for s in splits for r in export_rows(REPO_ROOT / "results" / "runs" / args.run_id,
                                                       REPO_ROOT / GOLDEN, s)]
        for i, row in enumerate(rows, 1):
            row["n"] = i
        write_private(rows, table)
        counts = Counter((r["system_id"], r["label"]) for r in rows)
        print(f"{len(rows)} пар → {table}; подсказки: " +
              ", ".join(f"{DISPLAY[s]} — {lab}: {c}" for (s, lab), c in sorted(counts.items())))
        return 0
    rows = read_checked(table)
    if args.export:
        rows = apply_votes(rows, read_votes(REPO_ROOT / args.export))
        print(f"метки по голосам исполнителей ({args.export}): подсказка изменена у "
              f"{sum(r['label'] != r['hint'] for r in rows)} из {len(rows)} пар")
    public = _write_csv(public_rows(rows), PUBLIC_FIELDS, REPO_ROOT / PUBLIC_TABLE)
    summary = summary_rows(rows)
    fields = ["system_id", "system", "n", *LABELS, *(f"{label}_share" for label in LABELS), "changed", "unanimous"]
    _write_csv(summary, fields, REPO_ROOT / SUMMARY_TABLE)
    print(f"{len(rows)} меток → {public}, {REPO_ROOT / SUMMARY_TABLE}")
    for row in summary:
        print(f"  {row['system']}: " + ", ".join(f"{label} {row[label]}" for label in LABELS) + f" (n={row['n']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
