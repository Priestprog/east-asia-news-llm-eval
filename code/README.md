# Код

Программный каркас ВКР «Система оценки качества ответов больших языковых моделей по новостным
текстам стран Восточной Азии». Здесь живут пакеты построения эталонной выборки
$`G = G^+ \sqcup G^{\bot}`$, обёртки оцениваемых систем $`\mathcal{H}_{\mathrm{eval}}`$,
семейство метрик $`M`$ с судьями, валидацией, статистикой и отчётными таблицами, а также базовый
и предварительные эксперименты. Обозначения совпадают с постановкой задачи в `README.md`
репозитория и `docs/problem_statement.md`; системы и судьи описаны в `docs/systems.md`, метрики —
в `docs/metrics.md`.

> [!IMPORTANT]
> Jupyter-ноутбуки используются **только для визуализации** (`code/notebooks/`). Вся логика —
> в Python-модулях `.py`, вызываемых через `Makefile`.

**Статус.** Конвейер полного прогона (ADR-033a, ADR-033b) реализован и покрыт тестами
(`make test`): генерация открытых моделей и Sumi, очистка ответа и детектор отказа, жюри судей,
оценка прогона, страницы и импорт человеческой валидации, валидация метрик, статистика и таблицы
LaTeX; BERTScore-F1 считается флагом `score_run --bertscore` (в `make score-full`). Заглушками
(`NotImplementedError`) остаются косинусная близость (`metrics_reference`), $`\mathrm{CP}_{\mathrm{ent}}`$ (`metrics_citation`), прогон одной системы
по `eval.yaml` (`make run`) и листы разметки `export_sheets`. Модули проходят
`python -m py_compile` без установленных зависимостей; для импорта (`make check`) и тестов нужны
пакеты из `requirements.txt`.

## Установка

```bash
git clone https://github.com/Priestprog/east-asia-news-llm-eval.git
cd east-asia-news-llm-eval/code
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Требуется Python 3.10 или новее. Каталог `.venv` игнорируется git.

## Переменные окружения

Секреты и адреса сервисов задаются в файле `.env` в корне репозитория (игнорируется git;
читается `python-dotenv`). В YAML-конфигурациях на них ссылаются как `${ИМЯ}`.

| Переменная | Назначение |
|---|---|
| `IVRAN_LLM_BASE_URL` | OpenAI-совместимый адрес провайдера ИВ РАН (llama-swap): открытые модели $`\mathcal{L}`$, судьи J1 и J2, перевод документов для разметки, ожидание свободного окна сервера (`server_guard`) |
| `IVRAN_LLM_API_KEY` | ключ провайдера |
| `ANTHROPIC_API_KEY` | ключ API модели черновиков $`\ell_{\mathrm{draft}}`$ (`code/configs/drafts.yaml`, ADR-022) |
| `QDRANT_HOST`, `QDRANT_PORT`, `QDRANT_COLLECTION` | векторный индекс корпуса (23,9 млн фрагментов) и имя коллекции — для отбора документов, снимка $`\mathcal{I}`$ и проверки обрезки фрагментов (`make truncation-check`) |
| `WEBMEDIA_POSTGRES_HOST`, `WEBMEDIA_POSTGRES_PORT`, `CORPUS_PAGES_TABLE` | база документов корпуса (PostgreSQL) и её таблица документов вида `схема.таблица` |
| `WEBMEDIA_CC_NEWS_USER`, `WEBMEDIA_CC_NEWS_USER_PASSWORD`, `WEBMEDIA_CC_NEWS_DB_NAME` | учётные данные и имя базы документов корпуса |
| `SUMI_API_URL`, `SUMI_ENDPOINT`, `SUMI_MODELS_ENDPOINT` | адрес бэкенда Sumi и пути методов его API; клиент Sumi и его конфигурация — закрытые файлы вне репозитория (`docs/systems.md`, §2) |
| `ARGILLA_API_URL`, `ARGILLA_API_KEY` | платформа разметки Argilla (`https://annotate.ai.ivran.ru`) и ключ владельца (`code/configs/annotation.yaml`) |

Модели судей задаются в `code/configs/judge.yaml`, а не в окружении. Адрес Sumi, пути методов её API, таблица
документов и коллекция корпуса задаются только в `.env` и в репозиторий не входят.

Пример `.env` (значения условные):

```dotenv
IVRAN_LLM_BASE_URL=http://llm.example.local/v1
IVRAN_LLM_API_KEY=...
ANTHROPIC_API_KEY=...
QDRANT_HOST=localhost
QDRANT_PORT=6333
QDRANT_COLLECTION=...
WEBMEDIA_POSTGRES_HOST=localhost
WEBMEDIA_POSTGRES_PORT=5432
WEBMEDIA_CC_NEWS_USER=...
WEBMEDIA_CC_NEWS_USER_PASSWORD=...
WEBMEDIA_CC_NEWS_DB_NAME=...
CORPUS_PAGES_TABLE=...
SUMI_API_URL=...
SUMI_ENDPOINT=...
SUMI_MODELS_ENDPOINT=...
ARGILLA_API_URL=https://annotate.ai.ivran.ru
ARGILLA_API_KEY=...
```

Файл `.env` не коммитится (`*.env`, `secret.env` в `.gitignore`).

## Структура

```
code/
├── __init__.py                  # load_config(): YAML + подстановка ${VAR}
├── configs/
│   ├── eval.yaml                # пути, первичная метрика, B, significance_level, Холм, r_s_min, krippendorff_alpha_min, seed, split, список M
│   ├── models.yaml              # реестр: 15 моделей (14 в L; GigaChat-20B пробу не прошла) и судьи J1, J2 (семейство, квантование, рассуждение, путь весов, overrides)
│   ├── run_full.yaml            # полный прогон (ADR-033a): позиции, режимы f_0 / f_ρ / f_★, порядок блоков, прерывание блока, server_guard, блок Sumi
│   ├── run_subset.yaml          # предварительный прогон 12.11: 6 моделей × {f_0, f_ρ} на 50 вопросах
│   ├── judge.yaml               # жюри J1, J2 (judge-v2): модели, temperature 0, JSON по схеме, повторы, надёжность 10 %
│   ├── human_validation.yaml    # G_h × H_h на Яндекс Заданиях: системы, автоматические метки, контрольные страницы, фильтр исполнителей, параметры валидации
│   ├── stats.yaml               # статистика (ADR-033b): B, критерий со сменой знаков, семьи Холма, состав Q, чувствительность, защита ADR-034
│   ├── prompts/
│   │   ├── open_subset_v1.yaml  # промпты f_0, f_ρ и f_★: closed_book-subset-v1, with_retrieval-subset-v1
│   │   ├── sumi_ui_v1.txt       # системный промпт интерфейса Sumi (закрытый файл, не в репозитории)
│   │   └── judge_v2.yaml        # промпт жюри: задачи correctness и abstention, правила допуска по типу ответа
│   └── systems/
│       ├── sumi.yaml            # Sumi: sumi__corpus = f_prod, sumi__web (закрытый файл, не в репозитории)
│       ├── open_closed_book.yaml    # шаблон f_0^{(ℓ)} предварительного прогона: openai_compat, retriever none
│       └── open_with_retrieval.yaml # шаблон f_ρ^{(ℓ)} предварительного прогона: openai_compat, retriever cached_prod
├── audit/                       # базовый эксперимент: аудит существующих наборов (ADR-020)
│   ├── __main__.py              # python -m code.audit [--stage download|compute|plots|all]
│   ├── download.py              # FreshQA (75 версий), RGB, CDQA, ChronoQA, DRAGOn → data/external/ (не в git)
│   ├── freshqa_versions.json    # даты и идентификаторы таблиц версий FreshQA
│   ├── markers.py               # маркеры момента запроса, даты и правил E1, E2, E4 (ru, en, zh)
│   ├── common.py                # нормализация, доли с бутстреп-интервалом, запись CSV, sources.csv
│   ├── compute_freshqa.py       # устаревание эталонов FreshQA → results/audit/freshqa_*.csv
│   ├── compute_datasets.py      # дефекты RGB, CDQA, ChronoQA, DRAGOn → datasets_measures.csv
│   ├── compute_seed_pool.py     # эвристики E1, E2, E4 на 388 вопросах → seed_pool_*.csv
│   ├── compute_summary.py       # сводная таблица наборов → datasets_summary.{csv,md}
│   └── plots.py                 # рисунки по таблицам → results/figures/{freshqa_staleness_sketch,main_message}
├── annotation/                  # построение G
│   ├── corpus.py                # доступ к корпусу D: PostgreSQL webmedia и коллекция Qdrant промышленной системы
│   ├── sample_documents.py      # стратифицированный отбор webmedia ∩ Qdrant, снимок D_{t0}
│   ├── remap_seed_pool.py       # перекладка seed pool: warc_id → webpage_id / urn_uuid / uri (ADR-023)
│   ├── generate_drafts.py       # черновики (q, a, S, evidence, тип, дата) генератором g_draft на модели ℓ_draft ∉ L; seed pool
│   ├── balance_types.py         # выбор черновика из меню кандидатов, чтобы типы вопроса были представлены поровну (ADR-026)
│   ├── translate_documents.py   # перевод документов позиций на русский для разметки (ADR-025)
│   ├── retrieve_topk.py         # топ-K ретривера промышленной системы для позиций (протокол разметки, §3)
│   ├── export_sheets.py         # листы для R=3 аннотаторов и для человеческой валидации h
│   ├── argilla_tasks.py         # разметка в Argilla: учётные записи, датасет, выгрузка заданий и ответов
│   ├── yatasks.py               # выгрузки Яндекс Заданий → строки annotations.jsonl и решения экспертов
│   ├── agreement.py             # krippendorff_alpha, fleiss_kappa, pairwise_answer_f1
│   ├── aggregate.py             # сведение разметки трёх аннотаторов → итоговая запись
│   ├── build_golden_set.py      # JSONL по schema.json, split dev/test, sha256
│   └── golden_report.py         # сводка по разметке и выборке G: воронка, состав, согласие, модель голосов, ретривер на S* → results/golden/
├── prelim/                      # предварительные эксперименты (ADR-030) и диагностика ретривера (ADR-033a, п. 8)
│   ├── __main__.py              # python -m code.prelim [--stage …] (make prelim)
│   ├── annotator_model.py       # модель меток статичности трёх аннотаторов: фильтр включения, согласие, EM-оценка по голосам
│   ├── compute_filter.py        # фильтр аннотаторов и согласие на синтетических метках (предложения 2 и 3)
│   ├── compute_pool.py          # пул из 300 черновиков: типы, регионы и годы, автоматические проверки, воронка
│   ├── compute_retrieval.py     # ретривер промышленной системы на черновиках: найдёт ли поиск исходный документ
│   ├── plots.py                 # рисунки prelim_* только по таблицам results/prelim/
│   ├── manifest.py              # манифест воспроизводимости results/prelim/manifest.json
│   ├── oracle_contexts.py       # контексты оракула f_★: опорный фрагмент и 4 отвлекающих из топ-20 → data/_cache/retrieval/oracle_top5.jsonl
│   ├── rerank_top20.py          # переранжирование топ-20 кросс-энкодером: Hit@K и MRR до и после
│   ├── check_truncation.py      # векторы Qdrant против локальных при длине фрагмента 128 и 512 токенов
│   ├── retrieval_diagnostics.py # причины низкого Hit@5: вид письма и год документов выдачи
│   └── rerun_determinism.py     # недетерминированность сервера: повтор части прогона против основного
├── systems/                     # H_eval
│   ├── base.py                  # System.answer(question) -> SystemOutput(answer, cited_ids, raw, model_reported)
│   ├── prod_api.py              # клиент API Sumi (закрытый файл, не в репозитории)
│   ├── abstention.py            # детектор отказа «Я не знаю.», общий для всех систем
│   ├── openai_compat.py         # f_0^{(ℓ)}, f_ρ^{(ℓ)}, f_★^{(ℓ)} через OpenAI-совместимый API: извлечение ответа, классы сбоев, проверка пути весов
│   └── retriever_cache.py       # сохранённая выдача (топ-20 разметки, контексты оракула) для f_ρ^{(ℓ)} и f_★^{(ℓ)}
├── eval/                        # M, судьи, валидация, статистика, таблицы
│   ├── metrics_reference.py     # exact_match, token_f1, bertscore_f1, cosine_similarity
│   ├── metrics_citation.py      # citation_precision_id, citation_recall_id, citation_precision_entailment
│   ├── metrics_abstention.py    # abstention_rate, false_abstention_rate
│   ├── metrics_retrieval.py     # hit_at_k, recall_at_k, mrr, ndcg_at_k
│   ├── answer_clean.py          # clean_answer, reference_forms, detect_refusal (строгий и мягкий отказ)
│   ├── positions.py             # позиции полного прогона и G_h → results/subsets/full-v1.0.jsonl, gh-v1.jsonl
│   ├── subset.py                # подвыборка и промежуточный эталон предварительного прогона 12.11
│   ├── run_generation.py        # прогоны: подвыборка, full (открытые модели, оракул, Sumi), import-manual → results/runs/<run_id>/
│   ├── server_guard.py          # ожидание свободного окна на общем сервере ИВ РАН
│   ├── probe_sumi.py            # пробный прогон Sumi (закрытый файл, не в репозитории)
│   ├── chatgpt_batches.py       # пакеты вопросов и разбор ответов ручной строки ChatGPT (ext__chatgpt)
│   ├── judge.py                 # жюри J1, J2 (judge-v2): вход судьи, детерминированный шаг, разбор JSON, проверка семейств, согласие
│   ├── run_judge.py             # оценка прогона жюри → judge.jsonl, judge_reliability.jsonl, judge_meta.json
│   ├── score_run.py             # метрики, сбои, отказы, оценки судей → per_item.csv; --publish → results/tables/per_item_scores.csv
│   ├── human_validation.py      # страницы Яндекс Заданий (ослепление, контрольные страницы, шаблон, инструкция) и импорт оценок
│   ├── audit_unanswerable.py    # ручная проверка ответов Sumi на G⊥: таблица с подсказками → метки без текстов
│   ├── validate_metrics.py      # r_S на всех парах и на вызовах судьи, потолок, α_h, κ, H4, H5, отбор M' → validation_*.csv
│   ├── stats.py                 # критерий со сменой знаков, общий бутстреп, Q(f) по вопросам, Холм, интервалы рангов, защита ADR-034
│   └── make_tables.py           # LaTeX из CSV: tab_main.tex, tab_comparisons.tex, tab_validation.tex, numbers.tex; рисунки eval_*
├── notebooks/                   # только визуализация
└── requirements.txt
```

Соглашение о NA: значение `None` обозначает $`\mathrm{NA}`$ — метрика не определена для данной пары
(ответ, эталон); правило NA каждой метрики записано в её докстринге. Агрегация
$`\bar m_k(f)`$ идёт по $`I_k(f) = \{i : m_k \ne \mathrm{NA}\}`$.

## Запуск

Модули запускаются **из корня репозитория** как `python -m code.<пакет>.<модуль>` (имя пакета
`code` совпадает с модулем стандартной библиотеки; при запуске из корня локальный пакет имеет
приоритет). Удобнее — через `Makefile` в корне. Интерпретатор по умолчанию — `code/.venv/bin/python`,
если окружение есть, иначе `python3`; его можно переопределить переменной `PYTHON`.

| Цель | Что делает |
|---|---|
| `make audit` | базовый эксперимент: загрузка наборов, таблицы `results/audit/`, рисунки `results/figures/` |
| `make drafts` | отбор документов, черновики моделью $`g_{\mathrm{draft}}`$, листы разметки |
| `make agreement` | $`\alpha`$ Криппендорфа, Fleiss $`\kappa`$, попарный F1 ответов аннотаторов |
| `make build-gs` | сведение разметки аннотаторов и сборка Golden Set версии `GS_VERSION` (JSONL, sha256) |
| `make positions` | позиции полного прогона и $`G_h`$ → `results/subsets/full-v1.0.jsonl`, `gh-v1.jsonl` (повторный запуск даёт те же файлы) |
| `make run-full` | открытые модели × {$`f_0`$, $`f_\rho`$} на 286 позициях → `results/runs/FULL_RUN_ID/` (`FULL_RUN_ID` по умолчанию `full-v1.0`; `FULL_ARGS`: `--models`, `--modes oracle`, `--only-gh`, `--split`, `--limit 4`, `--systems`, `--retry-failed`) |
| `make sumi-probe` | пробный прогон Sumi: `SUMI_PROBE_N` позиций (10, сначала $`G_h`$) × без поиска и с поиском → `results/runs/<дата>-sumi-probe/` |
| `make run-sumi` | «Sumi без поиска» и «Sumi с поиском» на test-разбиении → тот же каталог `FULL_RUN_ID` |
| `make chatgpt-batches` | пакеты вопросов test-разбиения для ручного прогона ChatGPT → `_local/chatgpt_batches/` (не в git) |
| `make import-chatgpt` | строка `ext__chatgpt` из разобранных ответов (`python -m code.eval.chatgpt_batches import`) → каталог `FULL_RUN_ID` |
| `make judge` | жюри J1, J2 на прогоне `FULL_RUN_ID` → `judge.jsonl`, блок `judge` в `meta.json`, `judge_meta.json` (`JUDGE_ARGS`: `--judges`, `--split`, `--systems`, `--limit`, `--dry-run`, `--parallel-judges`) |
| `make judge-reliability` | повторная оценка seeded-выборки 10 % пар → `judge_reliability.jsonl` |
| `make score-full` | метрики и оценки судей прогона `FULL_RUN_ID` (сводка на test) → `per_item.csv`, `summary.csv`, `h3.csv`; оценки без текстов → `results/tables/per_item_scores.csv` |
| `make hv-export` | страницы $`G_h \times \mathcal{H}_h`$ для Яндекс Заданий (волны, контрольные страницы, ослепление) → `data/human_validation/`, `data/_private/human_validation/` (`HV_RUNS`, `HV_ARGS`: `--allow-missing`, `--force`) |
| `make hv-import` | выгрузки платформы → `data/human_validation/{ratings.csv, ratings_excluded.csv, raters.csv, import_report.json}` |
| `make validate` | $`r_S`$ на всех парах и на вызовах судьи, потолок, $`\alpha_h`$, $`\kappa`$, $`H_4`$, $`H_5`$, отбор $`M'`$ → `results/tables/validation_*.csv`, `validation_summary.json` |
| `make stats` | сводка систем, интервалы рангов, разложение по строкам DeepSeek, чувствительность $`Q`$ к весам; $`H_1`$–$`H_3`$ — только после ADR-034 в `stats.yaml` → `results/tables/*.csv` |
| `make stats-provisional` | $`H_1`$–$`H_3`$ до ADR-034 по обеим ветвям ($`m_J^{\mathrm{corr}}`$ и F1) → `results/tables/*_provisional.csv` |
| `make tables` | LaTeX из CSV: `tab_main.tex`, `tab_comparisons.tex`, `tab_validation.tex`, `numbers.tex`; рисунки `results/figures/eval_*` |
| `make oracle-contexts` | контексты оракула $`f_\star`$ → `data/_cache/retrieval/oracle_top5.jsonl` (не в git), `results/prelim/oracle_contexts_summary.csv` |
| `make rerank` | переранжирование топ-20 кросс-энкодером `bge-reranker-v2-m3` (скачивает модель; `DEVICE=mps`) → `results/prelim/rerank_*` |
| `make truncation-check` | векторы Qdrant против локальных при `max_seq_length` 128 и 512 (нужен туннель к корпусу) → `results/prelim/embedding_truncation*` |
| `make check` | `py_compile` всех модулей, импорт пакетов, валидация JSON и YAML |
| `make test` | `pytest tests` |

Пример с явным интерпретатором:

```bash
make check PYTHON=code/.venv/bin/python
```

Порядок для полного эксперимента. Построение выборки: `drafts → agreement → build-gs`. Полный
прогон (ADR-033a, ADR-033b): `positions → run-full → run-sumi → judge → score-full →
hv-export / hv-import → validate → stats` (до ADR-034 — `stats-provisional`) `→ tables`.
Уточнения:

- блоки идут по порядку `models` в `run_full.yaml`: первым DeepSeek-R1-Distill (генератор и
  переводчик Sumi); пробный прогон `sumi-probe` — до `run-sumi`, его итоги задают `tokens` в
  `sumi.yaml` и роль сравнения «с поиском — без поиска»;
- страницы человеческой валидации строятся по ответам на $`G_h`$, поэтому сначала идут прогоны
  с `--only-gh` (`data/human_validation/README.md`); `validate` читает
  `results/tables/per_item_scores.csv`, поэтому `judge` и `score-full` идут раньше неё;
- прерванный прогон продолжается тем же `FULL_RUN_ID`; после `--retry-failed` жюри запускают
  снова: оценки прежней генерации пары `score-full` не использует;
- окончательные $`H_1`$–$`H_3`$ появляются, когда в `code/configs/stats.yaml` записаны первичная
  метрика и sha коммита ADR-034 (`docs/metrics.md`, §12, п. 14).
