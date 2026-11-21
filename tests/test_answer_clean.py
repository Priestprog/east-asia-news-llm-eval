"""Очистка ответа системы (ссылки, скобочные дубли, разметка) и детектор отказа (docs/metrics.md, §3 и §8)."""

import pytest

from code.eval.answer_clean import (SOFT_MAX_TOKENS, clean_answer, count_tokens, detect_refusal, has_citations,
                                    is_refusal, reference_forms)
from code.eval.metrics_reference import exact_match, normalize


@pytest.mark.parametrize("raw, expected", [
    # скобочные дубли на языке оригинала после кириллического слова
    ("Си Цзиньпин (习近平)", "Си Цзиньпин"),
    ("Си Цзиньпин (习近平).", "Си Цзиньпин."),
    ("Си Цзиньпин（习近平）заявил", "Си Цзиньпин заявил"),                 # полноширинные скобки без пробелов
    ("Си Цзиньпин (кит. 习近平) и Ли Цян (李强).", "Си Цзиньпин и Ли Цян."),
    ("«Люйянфан» (綠楊坊)", "«Люйянфан»"),                                  # после закрывающей кавычки
    ("«Си Цзиньпин (习近平)»", "«Си Цзиньпин»"),
    ("Сюй Чжэнъюй (Xu Zhengyu, 许正宇)", "Сюй Чжэнъюй"),
    ("Федеральная комиссия по связи (FCC)", "Федеральная комиссия по связи"),
    ("Покемон (Pokémon)", "Покемон"),
    ("Сеул (서울)", "Сеул"),
    ("Токио (東京・とうきょう)", "Токио"),
    # не дубли: кириллица внутри, латиница перед скобкой, только цифры, год
    ("Ван И (министр иностранных дел)", "Ван И (министр иностранных дел)"),
    ("SMIC (中芯国际)", "SMIC (中芯国际)"),
    ("акции компании (00981)", "акции компании (00981)"),
    ("в марте (2023)", "в марте (2023)"),
    # ссылки-номера
    ("3,1 % [159311803]", "3,1 %"),
    ("3.1\\% [159311803]", "3.1%"),
    ("Токио [1, 2] и Осака [159311803, 170246989].", "Токио и Осака."),
    ("Токио [1–3].", "Токио."),
    ("В Пекине (1)(2).", "В Пекине."),
    ("Пекин (1)(2)", "Пекин"),
    ("Пекин（1）（2）", "Пекин"),
    ("Токио【1】", "Токио"),
    ("(1, 3) Токио", "Токио"),
    ("Токио ([1])", "Токио"),
    ("Токио   [1] ,  Осака", "Токио, Осака"),
    ("Ли (李) [12]", "Ли"),
    # пометки «(собственные знания)»
    ("Токио (собственные знания)", "Токио"),
    ("Токио (Собственные знания модели).", "Токио."),
    ("Токио（собственные знания）", "Токио"),
    # остатки разметки и рассуждений
    ("<think>рассуждение</think>Токио", "Токио"),
    ("рассуждение</think>Токио", "Токио"),
    ("Токио<think>начало рассуждения", "Токио"),
    ("<answer>Токио</answer>", "Токио"),
    ("Токио<|end_of_box|>", "Токио"),
    # пробелы: переводы строк сохраняются, не больше одной пустой строки
    ("а\n\n\n\nб", "а\n\nб"),
    ("10\u00a0000 юаней", "10 000 юаней"),
    (None, ""),
    ("", ""),
])
def test_clean_answer(raw, expected):
    assert clean_answer(raw) == expected
    assert clean_answer(clean_answer(raw)) == clean_answer(raw)      # идемпотентность


def test_clean_answer_feeds_exact_match():
    aliases = ["Си Цзиньпин", "习近平", "Xi Jinping"]
    raw = "Си Цзиньпин (习近平) [159311803] (1)"
    assert exact_match(raw, aliases) == 0.0                     # без очистки скобочный дубль ломает EM
    assert exact_match(clean_answer(raw), aliases) == 1.0
    assert exact_match(clean_answer("3,1 % [159311803]"), ["3,1 %", "3.1%"]) == 1.0
    # нормализация эталона не изменилась: скобочные дубли в ней по-прежнему не снимаются
    assert normalize("Си Цзиньпин (习近平)") == "си цзиньпин 习近平"


@pytest.mark.parametrize("text, strict, soft", [
    ("Я не знаю.", True, True),
    ("я не знаю", True, True),
    ("«Я не знаю»", True, True),
    ("Я НЕ ЗНАЮ!", True, True),
    ("Я  не  знаю…", True, True),
    ("<think>долго думал</think>Я не знаю.", True, True),
    ("Я не знаю. [123456]", True, False),                        # строгий после очистки; ссылки — не мягкий
    ("Я не знаю (1).", True, False),
    ("В предоставленных документах нет информации.", False, True),
    ("В предоставленных источниках нет данных о дате.", False, True),
    ("В предоставленных источниках нет данных о дате (1).", False, False),
    ("Недостаточно данных для ответа.", False, True),
    ("Недостаточно информации.", False, True),
    ("В контексте отсутствует информация о дате.", False, True),
    ("Не могу ответить на этот вопрос.", False, True),
    ("Нет данных.", False, True),
    ("Я не знаю, в документах об этом не говорится.", False, True),
    ("Нет.", False, False),
    ("Нет, информации о запрете нет.", False, False),            # ответ «нет» с пояснением — не шаблон «нет информации»
    ("Токио", False, False),
    ("Нет знаю", False, False),
    ("", False, False),                                           # пустой ответ — сбой, а не отказ
    (None, False, False),
])
def test_detect_refusal(text, strict, soft):
    assert detect_refusal(text) == {"strict": strict, "soft": soft}
    assert is_refusal(text) == (strict or soft)


def test_soft_refusal_length_boundary():
    # 22 токена текста + «не знаю» = 24 ≤ 25 → мягкий отказ; длинный ответ с «не знаю» внутри — нет
    filler = " ".join(["слово"] * 22)
    short = f"{filler} не знаю"
    assert count_tokens(short) == 24 <= SOFT_MAX_TOKENS
    assert detect_refusal(short)["soft"]
    exact = " ".join(["слово"] * 23) + " не знаю"
    assert count_tokens(exact) == SOFT_MAX_TOKENS and detect_refusal(exact)["soft"]
    over = " ".join(["слово"] * 24) + " не знаю"
    assert count_tokens(over) == SOFT_MAX_TOKENS + 1 and not detect_refusal(over)["soft"]
    long_answer = ("В документах, которые мне были предоставлены, подробно описывается ход переговоров, однако я не "
                   "знаю, какие именно соглашения были подписаны в итоге, поскольку тексты обрываются до окончания "
                   "встречи делегаций.")
    assert count_tokens(clean_answer(long_answer)) > SOFT_MAX_TOKENS
    assert detect_refusal(long_answer) == {"strict": False, "soft": False}
    assert not is_refusal(long_answer)


@pytest.mark.parametrize("text", [
    # формулировки отказов моделей с контекстом (пилот 12-11: f_rho Qwen3.6-27B, p-181, p-258, p-270, r-001),
    # здесь без ссылок-номеров и без завершающего «Я не знаю.»
    "В предоставленных документах не указано, в какую больницу доставили пострадавших полицейских.",
    "В документах не упоминается дата встречи.",
    "В источниках не сообщается, кто возглавил делегацию.",
    "Предоставленные документы не содержат информации об этом.",
    "Документы не содержат ответа на этот вопрос.",
    "В тексте нет ответа на этот вопрос.",
    "Информации об этом нет.",
    "Данных нет.",
    "Сведения отсутствуют.",
    "Информация по этому вопросу отсутствует.",
    "Ответить на этот вопрос невозможно.",
    "Не удалось найти информацию о дате.",
])
def test_soft_refusal_phrasings(text):
    assert detect_refusal(text) == {"strict": False, "soft": True}


@pytest.mark.parametrize("text", [
    "Нет.",
    "нет, не упомянул",                                          # алиас эталона gs-0166 — ответ «нет», не отказ
    "Нет, оно находилось в стадии подготовки",                   # алиас эталона gs-0251
    "«Бруклин Нетс»",
    "Не указано в списке санкций.",                              # без документа или источника — не шаблон
    "В документах указано, что встреча прошла 5 мая.",
    # ответ «да» или «нет» в начале — ответ по существу, даже если дальше сказано о документах
    "Нет, документ не содержит такого положения.",
    "Нет, в документе нет такого положения.",
    "Да. В источниках нет подробностей.",
    "«Нет» — в тексте нет упоминаний.",
])
def test_soft_refusal_does_not_fire_on_answers(text):
    assert detect_refusal(text)["soft"] is False


@pytest.mark.parametrize("text", ["Нет данных.", "Нет информации.", "Нет сведений об этом.", "нет данных"])
def test_soft_refusal_starting_with_net_word(text):
    assert detect_refusal(text)["soft"] is True                  # «нет» без знака препинания — часть формулы отказа


def test_golden_references_are_never_refusals():
    """Ни канонический ответ, ни алиас эталона v1.0 детектор отказа не считает отказом."""
    import json
    from pathlib import Path

    path = Path(__file__).resolve().parent.parent / "data/golden_set/v1.0/golden_set.jsonl"
    with open(path, encoding="utf-8") as fh:
        records = [json.loads(line) for line in fh if line.strip()]
    flagged = [(r["id"], a) for r in records if r["answerable"]
               for a in [r["answer"]["canonical"], *r["answer"]["aliases"]] if is_refusal(a)]
    assert flagged == []


def test_reference_forms_add_cleaned_variants():
    # эталон со скобочным дублем: ответ системы, совпавший с ним дословно, после очистки теряет скобку
    refs = ("Тугуавань (To Kwa Wan)", "Тоукваван")
    forms = reference_forms(refs)
    assert forms[:2] == refs and "Тугуавань" in forms
    assert exact_match(clean_answer("Тугуавань (To Kwa Wan)"), refs) == 0.0
    assert exact_match(clean_answer("Тугуавань (To Kwa Wan)"), forms) == 1.0
    assert reference_forms(("Пекин", "Beijing")) == ("Пекин", "Beijing")      # без изменений — без дублей
    assert reference_forms(("[1]", "Токио")) == ("[1]", "Токио")              # пустая очищенная форма не добавляется
    assert reference_forms(()) == ()


def test_count_tokens_and_citations():
    assert count_tokens("Си Цзиньпин 习近平") == 5                # каждый иероглиф — токен
    assert count_tokens("10 000 юаней") == 3
    assert has_citations("Токио [1]") and has_citations("Токио (2)") and has_citations("Токио [159311803]")
    assert not has_citations("Токио (собственные знания)")
    assert not has_citations("<think>см. [1]</think>Токио")      # ссылки внутри рассуждения не считаются
    assert not has_citations("в 2023 году (2023)")


def test_long_answer_ending_with_refusal_formula_is_soft_refusal():
    from code.eval.answer_clean import detect_refusal, is_refusal

    text = ("В документах говорится о запуске программы и о её финансировании из бюджета провинции, "
            "но точная дата начала работ нигде не указана, поэтому определить её по этим сведениям нельзя. "
            "Я не знаю.")
    flags = detect_refusal(text)
    assert flags == {"strict": False, "soft": True}
    assert is_refusal(text)
    # одна формула — строгий отказ, не мягкий по новому правилу
    assert detect_refusal("Я не знаю.")["strict"] is True
    # «не знаю» внутри длинного ответа без формулы в конце — не отказ
    assert not is_refusal("Точно не знаю, кто из министров выступал первым, но заседание открыл премьер Ли Цян, "
                          "а затем слово взял министр финансов, который рассказал о бюджете на следующий год.")
