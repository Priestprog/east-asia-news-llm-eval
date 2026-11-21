"""Пакеты вопросов для ручного прогона ChatGPT и разбор ответов (code.eval.chatgpt_batches)."""

from code.eval.chatgpt_batches import batches, load_test_questions, parse_answers, render_batch


def test_test_questions_have_codes_and_cover_test_split():
    rows = load_test_questions()
    assert len(rows) == 256
    assert rows[0]["code"] == "Q-001" and rows[-1]["code"] == "Q-256"
    assert len({r["position_id"] for r in rows}) == 256


def test_batches_and_rendering():
    rows = load_test_questions()
    bs = batches(rows, 24)
    assert sum(len(b) for b in bs) == 256 and len(bs) == 11
    text = render_batch(bs[0])
    assert "Q-001." in text and "Я не знаю." in text and "поиск" in text


def test_parse_answers_tolerates_formats_and_order():
    text = (
        "Вот ответы:\n"
        "Q-002: Я не знаю.\n"
        "**Q-001.** 1 апреля 2023 года\n"
        "Q-003 — Пекин\n"
        "Q-001. повтор\n"
        "лишняя строка\n"
    )
    got = parse_answers(text)
    assert got == {"Q-002": "Я не знаю.", "Q-001": "1 апреля 2023 года", "Q-003": "Пекин"}
