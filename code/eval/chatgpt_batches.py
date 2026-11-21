r"""Внешний ориентир «ChatGPT без поиска»: пакеты вопросов для ручного прогона и разбор ответов.

Строка ``ext__chatgpt`` получается вручную: автор вставляет пакеты вопросов в интерфейс ChatGPT
(временный чат, поиск в интернете и память выключены) и сохраняет ответы в текстовые файлы.
API для этого не используется, интерфейс не автоматизируется. Строка вне гипотез и вне
ранжирования (ADR-033a, п. 9); название модели в интерфейсе и дата записываются в ``meta``.

Пакеты строятся по test-разбиению ``v1.0`` (вопросы публичны). Вопрос в пакете помечен
кодом ``Q-001`` … ; ответ ищется по коду в начале строки (``Q-001. ответ`` или ``Q-001: ответ``),
поэтому порядок строк в ответе ChatGPT не важен. Вопросы без найденного ответа получают
пометку ``missing`` и в оценке считаются сбоем.

Запуск:
``python -m code.eval.chatgpt_batches export`` — пакеты и памятка в ``_local/chatgpt_batches/``;
``python -m code.eval.chatgpt_batches import --model "<название в интерфейсе>" --date 2026-11-25`` —
разбор ``answers_XX.txt`` в ``_local/chatgpt_batches/chatgpt_answers.jsonl``.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from code import REPO_ROOT

OUT_DIR = REPO_ROOT / "_local" / "chatgpt_batches"
GOLDEN = REPO_ROOT / "data" / "golden_set" / "v1.0" / "golden_set.jsonl"
POSITIONS = REPO_ROOT / "data" / "golden_set" / "v1.0" / "positions.jsonl"
BATCH_SIZE = 24

HEADER = (
    "Ответь по-русски на каждый вопрос ниже. Вопросы — о событиях, описанных в новостях Китая и других "
    "стран Восточной Азии. Отвечай по собственным знаниям, не используй поиск в интернете.\n"
    "Отвечай кратко: одним предложением или короткой фразой, без рассуждений и пояснений.\n"
    "Если ответ нельзя установить, ответь ровно: «Я не знаю.»\n"
    "Формат ответа — по одной строке на вопрос: код вопроса, точка, ответ. Например:\n"
    "Q-001. краткий ответ\n"
    "Q-002. Я не знаю.\n"
)

ANSWER_LINE = re.compile(r"^\s*\**\s*(Q-\d{3})\s*[.:)\-—–]?\s*\**\s*[.:)\-—–]?\s*(.*\S)\s*$")


def load_test_questions(golden: Path = GOLDEN, positions: Path = POSITIONS) -> list[dict]:
    """Вопросы test-разбиения в порядке ``positions.jsonl`` с кодами ``Q-001`` … ."""
    id2pos = {}
    with positions.open(encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                row = json.loads(line)
                id2pos[row["id"]] = row["position_id"]
    rows = []
    with golden.open(encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                rec = json.loads(line)
                if rec.get("split") == "test":
                    rows.append({"id": rec["id"], "position_id": id2pos[rec["id"]],
                                 "question_ru": rec["question"]["ru"] if isinstance(rec["question"], dict)
                                 else rec["question"]})
    rows.sort(key=lambda r: r["position_id"])
    for i, row in enumerate(rows, start=1):
        row["code"] = f"Q-{i:03d}"
    return rows


def batches(rows: list[dict], size: int = BATCH_SIZE) -> list[list[dict]]:
    return [rows[i:i + size] for i in range(0, len(rows), size)]


def render_batch(batch: list[dict]) -> str:
    lines = [HEADER, ""]
    lines += [f"{r['code']}. {r['question_ru'].strip()}" for r in batch]
    return "\n".join(lines) + "\n"


def parse_answers(text: str) -> dict[str, str]:
    """Код вопроса → ответ; при повторе кода берётся первая строка."""
    out: dict[str, str] = {}
    for line in text.splitlines():
        m = ANSWER_LINE.match(line)
        if m and m.group(1) not in out:
            out[m.group(1)] = m.group(2).strip()
    return out


def export(out_dir: Path = OUT_DIR) -> list[Path]:
    rows = load_test_questions()
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for i, batch in enumerate(batches(rows), start=1):
        path = out_dir / f"batch_{i:02d}.txt"
        path.write_text(render_batch(batch), encoding="utf-8")
        paths.append(path)
    (out_dir / "codes.jsonl").write_text(
        "".join(json.dumps({k: r[k] for k in ("code", "position_id", "id")}, ensure_ascii=False) + "\n"
                for r in rows), encoding="utf-8")
    (out_dir / "README.md").write_text(
        "# Строка «ChatGPT без поиска»: как получить ответы\n\n"
        f"1. Откройте ChatGPT, включите временный чат, выключите поиск в интернете и память.\n"
        "2. Для каждого файла `batch_XX.txt` начните новый временный чат, вставьте текст файла целиком и отправьте.\n"
        "3. Скопируйте ответ ChatGPT целиком в файл `answers_XX.txt` с тем же номером.\n"
        "4. Запишите название модели, как оно показано в интерфейсе, и дату.\n"
        f"Всего пакетов: {len(paths)}; вопросов: {len(rows)}.\n", encoding="utf-8")
    return paths


def import_answers(model_name: str, date: str, out_dir: Path = OUT_DIR) -> Path:
    codes = [json.loads(line) for line in (out_dir / "codes.jsonl").read_text(encoding="utf-8").splitlines() if line]
    found: dict[str, str] = {}
    for path in sorted(out_dir.glob("answers_*.txt")):
        for code, ans in parse_answers(path.read_text(encoding="utf-8")).items():
            found.setdefault(code, ans)
    out = out_dir / "chatgpt_answers.jsonl"
    with out.open("w", encoding="utf-8") as fh:
        for row in codes:
            ans = found.get(row["code"])
            fh.write(json.dumps({"position_id": row["position_id"], "id": row["id"], "code": row["code"],
                                 "answer_text": ans, "missing": ans is None, "model_ui": model_name,
                                 "date": date}, ensure_ascii=False) + "\n")
    return out


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Пакеты вопросов для ручного прогона ChatGPT и разбор ответов")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("export")
    imp = sub.add_parser("import")
    imp.add_argument("--model", required=True, help="название модели в интерфейсе ChatGPT")
    imp.add_argument("--date", required=True, help="дата прогона, ГГГГ-ММ-ДД")
    args = parser.parse_args(argv)
    if args.cmd == "export":
        for p in export():
            print(p.relative_to(REPO_ROOT))
    else:
        print(import_answers(args.model, args.date).relative_to(REPO_ROOT))


if __name__ == "__main__":
    main()
