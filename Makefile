# Makefile каркаса ВКР «Система оценки качества ответов больших языковых моделей
# по новостным текстам стран Восточной Азии».
#
# Все цели вызывают модули пакета code/ из корня репозитория (python -m code.<пакет>.<модуль>),
# поэтому make запускается из корня. Интерпретатор переопределяется переменной PYTHON,
# например: make check PYTHON=code/.venv/bin/python
#
# Статус: каркас. Содержательные модули завершаются NotImplementedError; рабочими являются
# цели audit (базовый эксперимент, ADR-020) и check (компиляция, импорт, валидация JSON/YAML).

# Интерпретатор: виртуальное окружение проекта, если оно есть (там все зависимости тестов и прогонов).
PYTHON       ?= $(if $(wildcard code/.venv/bin/python),code/.venv/bin/python,python3)
EVAL_CONFIG  ?= code/configs/eval.yaml
JUDGE_CONFIG ?= code/configs/judge.yaml
SYSTEM       ?= code/configs/systems/sumi.yaml
GS_VERSION   ?= v1.0
# Полный прогон (ADR-033a): открытые модели, Sumi, оракул, внешний ориентир — в одном каталоге FULL_RUN_ID.
FULL_CONFIG  ?= code/configs/run_full.yaml
FULL_RUN_ID  ?= full-v1.0
RERUN_ID     ?= rerun-v1.0
FULL_ARGS    ?=
JUDGE_ARGS   ?=
STATS_CONFIG ?= code/configs/stats.yaml
HV_CONFIG    ?= code/configs/human_validation.yaml
HV_RUNS      ?= $(FULL_RUN_ID)
HV_ARGS      ?=
SUMI_PROBE_N ?= 10
# Разметка в Argilla: annotation.yaml — пилот, annotation_main.yaml — единый пул (300 позиций),
# annotation_expert.yaml — экспертное перекрытие (ADR-032; make annotation-progress ANNOTATION_CONFIG=…)
ANNOTATION_CONFIG ?= code/configs/annotation_main.yaml
# Идентификатор прогона: дата-время и имя конфигурации системы (например 20270115-093000-prod).
RUN_ID       ?= $(shell date +%Y%m%d-%H%M%S)-$(notdir $(basename $(SYSTEM)))
AUDIT_EXPORT ?= data/_private/audit/export_sumi.json   # выгрузка проверки ответов Sumi на G⊥ (Яндекс Задания)

.PHONY: help audit seed-remap snapshot sample drafts pilot-drafts main-menu-export main-menu-import main-balance main-translate main-topk translate topk annotation-setup annotation-push annotation-update-settings annotation-progress annotation-pull agreement build-gs golden run judge judge-reliability run-subset score-subset positions run-full run-sumi sumi-probe chatgpt-batches import-chatgpt score-full hv-export hv-import audit-export audit-import sumi-diag judge-summary validate stats stats-provisional tables oracle-contexts rerank retrieval-diag rerun-compare truncation-check check prelim prelim-progress test paper slides reproduce

help: ## список целей
	@grep -E '^[a-z-]+:.*## ' $(MAKEFILE_LIST) | awk -F':.*## ' '{printf "  %-10s %s\n", $$1, $$2}'

# --- Базовый эксперимент: аудит существующих наборов --------------------------------------

audit: ## загрузка FreshQA, RGB, CDQA, ChronoQA, DRAGOn в data/external/, таблицы results/audit/, рисунки results/figures/
	$(PYTHON) -m code.audit --stage all

# --- Предварительные эксперименты (ADR-030) --------------------------------------------------

prelim: ## фильтр аннотаторов и согласие (синтетика), построение пула, ретривер на черновиках → results/prelim/, results/figures/prelim_*
	$(PYTHON) -m code.prelim --stage all

prelim-progress: ## снимок хода разметки из Argilla (только счётчики) → results/prelim/annotation_progress.json
	$(PYTHON) -m code.prelim --stage progress

# --- Построение эталонной выборки G = G+ ⊔ G⊥ -------------------------------------------

seed-remap: ## seed pool: заголовки статей, warc_id → webpage_id (нужен туннель к корпусу), seed_pool.jsonl
	$(PYTHON) -m code.annotation.remap_seed_pool all

snapshot: ## снимок D_t0: все webpage_id коллекции Qdrant, data/corpus_snapshot/meta.json (нужен туннель)
	$(PYTHON) -m code.annotation.sample_documents snapshot

sample: ## 300 позиций для черновиков, резерв и пилот → data/seed_pool/sampled_documents.jsonl, тексты в data/_cache/
	$(PYTHON) -m code.annotation.sample_documents sample
	$(PYTHON) -m code.annotation.sample_documents fetch

drafts: ## отбор документов webmedia ∩ Qdrant, черновики генератором g_draft на модели ℓ_draft ∉ L, листы для R=3 аннотаторов
	$(PYTHON) -m code.annotation.sample_documents sample
	$(PYTHON) -m code.annotation.generate_drafts
	$(PYTHON) -m code.annotation.export_sheets --config $(EVAL_CONFIG)

pilot-drafts: ## черновики 30 позиций пилота моделью ℓ_draft ∉ L (code/configs/drafts.yaml) → data/golden_set/v0.1-pilot/drafts.jsonl
	$(PYTHON) -m code.annotation.generate_drafts --pilot

translate: ## перевод документов пилота по абзацам моделью перевода (ADR-025) → data/_cache/translations/, отчёт в v0.1-pilot/
	$(PYTHON) -m code.annotation.translate_documents --pilot

topk: ## топ-20 ретривера f_prod у всех позиций пилота (нужен туннель к корпусу) → data/_cache/retrieval/pilot_top20.jsonl (не в git)
	$(PYTHON) -m code.annotation.retrieve_topk

main-menu-export: ## основной раунд (draft-v2, ADR-026): запросы меню кандидатов по типам вопроса → data/_cache/draft_requests/main-v2/
	$(PYTHON) -m code.annotation.generate_drafts --main --prompt draft-v2 --export-requests data/_cache/draft_requests/main-v2

main-menu-import: ## основной раунд: меню из ответов data/_cache/draft_responses/main-v2/ → data/golden_set/drafts/candidates.jsonl
	$(PYTHON) -m code.annotation.generate_drafts --main --prompt draft-v2 --import-responses data/_cache/draft_responses/main-v2

main-balance: ## основной раунд: один кандидат на позицию, типы вопроса поровну → data/golden_set/drafts/drafts.jsonl, type_balance.md
	$(PYTHON) -m code.annotation.balance_types

main-translate: ## основной раунд: перевод 270 документов (ADR-025) → data/_cache/translations/, отчёт data/golden_set/drafts/
	$(PYTHON) -m code.annotation.translate_documents --main --report-path data/golden_set/drafts/translation_report.md

main-topk: ## основной раунд: топ-20 ретривера f_prod (нужен туннель к корпусу) → data/_cache/retrieval/main_top20.jsonl (не в git)
	$(PYTHON) -m code.annotation.retrieve_topk --config code/configs/annotation_main.yaml

annotation-setup: ## Argilla: рабочие пространства и учётные записи a1–a3, adj; пароли в data/_private/ (не в git)
	$(PYTHON) -m code.annotation.argilla_tasks setup --config $(ANNOTATION_CONFIG)

annotation-push: ## Argilla: датасет пилота (3 ответа на запись) и записи; предпросмотр — PREVIEW=путь.html
	$(PYTHON) -m code.annotation.argilla_tasks push $(if $(PREVIEW),--preview $(PREVIEW)) --config $(ANNOTATION_CONFIG)

annotation-update-settings: ## Argilla: обновить инструкцию, памятку и тексты формы у существующего датасета (записи и ответы не меняются)
	$(PYTHON) -m code.annotation.argilla_tasks update-settings --config $(ANNOTATION_CONFIG)

annotation-progress: ## Argilla: ход разметки по аннотаторам
	$(PYTHON) -m code.annotation.argilla_tasks progress --config $(ANNOTATION_CONFIG)

annotation-pull: ## Argilla: отправленные ответы → data/golden_set/v0.1-pilot/annotations.jsonl
	$(PYTHON) -m code.annotation.argilla_tasks pull --config $(ANNOTATION_CONFIG)

agreement: ## согласие аннотаторов: α Криппендорфа (≥0.67 допустимо, ≥0.8 надёжно), Fleiss κ, попарный F1 ≥ 0.8
	$(PYTHON) -m code.annotation.agreement --config $(EVAL_CONFIG)

build-gs: ## сведение разметки трёх аннотаторов (ADR-027) и сборка Golden Set версии GS_VERSION (JSONL по schema.json, split, sha256)
	$(PYTHON) -m code.annotation.aggregate --config $(ANNOTATION_CONFIG)
	$(PYTHON) -m code.annotation.build_golden_set --config $(EVAL_CONFIG) --version $(GS_VERSION)

golden: ## разметка Яндекс Заданий (data/_private/yatasks/, если есть) → annotations.jsonl; сведение с решениями экспертов, сборка GS_VERSION, сводка results/golden/ и рисунок golden_composition
	$(PYTHON) -m code.annotation.yatasks
	$(PYTHON) -m code.annotation.aggregate --config $(ANNOTATION_CONFIG)
	$(PYTHON) -m code.annotation.build_golden_set --config $(EVAL_CONFIG) --version $(GS_VERSION)
	$(PYTHON) -m code.annotation.golden_report --version $(GS_VERSION)

# --- Прогоны систем H_eval и судьи --------------------------------------------------------

run: ## генерации системы SYSTEM на split из eval.yaml → results/runs/RUN_ID/{generations.jsonl, meta.json}
	$(PYTHON) -m code.eval.run_generation --config $(EVAL_CONFIG) --system $(SYSTEM) --run-id $(RUN_ID)

judge: ## жюри J1, J2 (judge-v2): m_J^corr на G+, отказ или ответ на G⊥ прогона FULL_RUN_ID → results/runs/FULL_RUN_ID/judge.jsonl
	$(PYTHON) -m code.eval.run_judge --config $(EVAL_CONFIG) --judge-config $(JUDGE_CONFIG) --run-id $(FULL_RUN_ID) $(JUDGE_ARGS)

judge-reliability: ## повторная оценка seeded-выборки 10 % пар → judge_reliability.jsonl; доля одинаковых меток, κ Коэна
	$(PYTHON) -m code.eval.run_judge --config $(EVAL_CONFIG) --judge-config $(JUDGE_CONFIG) --run-id $(FULL_RUN_ID) --reliability $(JUDGE_ARGS)

# Предварительный прогон 12 открытых систем {f_0, f_ρ} × 6 моделей на подвыборке 40 G+ / 10 G⊥ (без f_prod
# и судьи, только детерминированные метрики). Прерванный прогон продолжается тем же SUBSET_RUN_ID.
SUBSET_CONFIG ?= code/configs/run_subset.yaml
SUBSET_RUN_ID ?= $(shell date +%Y%m%d-%H%M%S)-open12-subset

run-subset: ## 6 моделей × {f_0, f_ρ} на подвыборке results/subsets/open12-v1.jsonl → results/runs/SUBSET_RUN_ID/{generations.jsonl, meta.json}
	$(PYTHON) -m code.eval.run_generation --config $(SUBSET_CONFIG) --run-id $(SUBSET_RUN_ID)

score-subset: ## EM, F1, CP_id, CR_id, AR, 1−FAR и H3 (f_ρ против f_0) прогона SUBSET_RUN_ID → per_item.csv, summary.csv, h3.csv, summary.md
	$(PYTHON) -m code.eval.score_run --config $(SUBSET_CONFIG) --run-id $(SUBSET_RUN_ID)

# --- Полный прогон (ADR-033a) ---------------------------------------------------------------

positions: ## results/subsets/full-v1.0.jsonl и gh-v1.jsonl (G_h: 100 test G+, seed 20261122, волны 60 + 40)
	$(PYTHON) -m code.eval.positions

run-full: ## открытые модели × {f_0, f_ρ} на 286 позициях → results/runs/FULL_RUN_ID/ (FULL_ARGS: --models, --modes oracle, --only-gh, --limit 4 …)
	$(PYTHON) -m code.eval.run_generation full --config $(FULL_CONFIG) --run-id $(FULL_RUN_ID) $(FULL_ARGS)

run-sumi: ## «Sumi без поиска» и «Sumi с поиском» на test → тот же каталог FULL_RUN_ID
	$(PYTHON) -m code.eval.run_generation full --config $(FULL_CONFIG) --run-id $(FULL_RUN_ID) --models sumi $(FULL_ARGS)

sumi-probe: ## пробный прогон Sumi: SUMI_PROBE_N позиций (сначала G_h) × без поиска / с поиском → results/runs/<дата>-sumi-probe/
	$(PYTHON) -m code.eval.probe_sumi --n $(SUMI_PROBE_N)

chatgpt-batches: ## пакеты вопросов test-разбиения для ручного прогона ChatGPT → _local/chatgpt_batches/
	$(PYTHON) -m code.eval.chatgpt_batches export

import-chatgpt: ## строка ext__chatgpt из _local/chatgpt_batches/chatgpt_answers.jsonl → каталог FULL_RUN_ID
	$(PYTHON) -m code.eval.run_generation import-manual --run-id $(FULL_RUN_ID)

score-full: ## метрики (с BERTScore) и оценки судей прогона FULL_RUN_ID (сводка на test); оценки без текстов → results/tables/per_item_scores.csv
	$(PYTHON) -m code.eval.score_run --config $(FULL_CONFIG) --run-id $(FULL_RUN_ID) --split test --bertscore --publish

oracle-contexts: ## контексты оракула f_★: золотой фрагмент + 4 отвлекающих из топ-20 → data/_cache/retrieval/oracle_top5.jsonl (не в git), results/prelim/oracle_contexts_summary.csv
	$(PYTHON) -m code.prelim.oracle_contexts

rerank: ## переранжирование топ-20 кросс-энкодером bge-reranker-v2-m3 (скачивает модель; DEVICE=mps) → results/prelim/rerank_*.csv
	$(PYTHON) -m code.prelim.rerank_top20 $(if $(DEVICE),--device $(DEVICE))

retrieval-diag: ## вид письма запроса и опорных документов, год документов выдачи против года в вопросе (кэш топ-20) → results/prelim/retrieval_diagnostics*.csv
	$(PYTHON) -m code.prelim.retrieval_diagnostics

rerun-compare: ## недетерминированность сервера: повтор (RERUN_ID) против FULL_RUN_ID на общих парах → results/prelim/rerun_determinism.csv
	$(PYTHON) -m code.prelim.rerun_determinism --base $(FULL_RUN_ID) --rerun $(RERUN_ID)

truncation-check: ## векторы Qdrant против локальных distiluse при max_seq_length 128 и 512 (нужен туннель к корпусу) → results/prelim/embedding_truncation*.csv
	$(PYTHON) -m code.prelim.check_truncation

# --- Человеческая валидация, статистика, таблицы ---------------------------------------------

hv-export: ## страницы G_h × H_h для Яндекс Заданий (волны 1 и 2, контрольные страницы, ослепление) → data/_private/human_validation/, data/human_validation/
	$(PYTHON) -m code.eval.human_validation --config $(HV_CONFIG) export --runs $(HV_RUNS) $(HV_ARGS)

hv-import: ## выгрузки Яндекс Заданий → data/human_validation/{ratings.csv,ratings_excluded.csv,raters.csv,import_report.json}
	$(PYTHON) -m code.eval.human_validation --config $(HV_CONFIG) import

audit-export: ## ответы обеих строк Sumi на G⊥ test → закрытая таблица ручной проверки data/_private/audit/g_bot_audit.csv (ADR-033a, п. 2)
	$(PYTHON) -m code.eval.audit_unanswerable export --run-id $(FULL_RUN_ID)

audit-import: ## проверенные метки G⊥ (отказ, опора на интернет, без опоры; с выгрузкой Яндекс Заданий — по голосам исполнителей) → results/tables/g_bot_audit.csv, g_bot_audit_summary.csv
	$(PYTHON) -m code.eval.audit_unanswerable import $(if $(wildcard $(AUDIT_EXPORT)),--export $(AUDIT_EXPORT))

sumi-diag: ## строки Sumi на test: доля ответов с веб-выдачей, различие переведённых запросов двух режимов, неразрешённые ссылки → results/tables/sumi_diagnostics.csv
	$(PYTHON) -m code.eval.sumi_diagnostics --run-id $(FULL_RUN_ID)

judge-summary: ## жюри на test: оценки вызовом, NA, разбор из текста, воспроизводимость J1 и J2 на текущей выборке, согласие J1–J2 → results/tables/judge_summary.csv
	$(PYTHON) -m code.eval.judge_summary --judge-config $(JUDGE_CONFIG) --run-id $(FULL_RUN_ID)

validate: ## r_S(m, h̄) на всех парах и на вызовах судьи, потолок, α_h, κ, H4, H5, отбор M' → results/tables/validation_*.csv, validation_summary.json
	$(PYTHON) -m code.eval.validate_metrics --config $(EVAL_CONFIG) --hv-config $(HV_CONFIG)

stats: ## сводка систем, интервалы рангов, разложение DeepSeek; H1–H3 только после ADR-034 в stats.yaml → results/tables/*.csv
	$(PYTHON) -m code.eval.stats --config $(STATS_CONFIG)

stats-provisional: ## H1–H3 до ADR-034 по обеим ветвям (m_corr и F1) → results/tables/*_provisional.csv
	$(PYTHON) -m code.eval.stats --config $(STATS_CONFIG) --provisional

tables: ## LaTeX из CSV: tab_main.tex, tab_comparisons.tex, tab_validation.tex, numbers.tex; рисунки results/figures/eval_*
	$(PYTHON) -m code.eval.make_tables --config $(STATS_CONFIG)

# --- Проверки каркаса ---------------------------------------------------------------------

check: ## py_compile всех модулей, импорт пакетов, валидация всех JSON и YAML (включая CITATION.cff)
	@echo "py_compile: code/**/*.py"
	@find code -name '*.py' -not -path '*/.venv/*' -print0 | xargs -0 $(PYTHON) -m py_compile
	@echo "import: code, code.annotation, code.systems, code.eval и все модули"
	@$(PYTHON) -c "import importlib, pkgutil, code as pkg; \
	  mods = [m.name for m in pkgutil.walk_packages(pkg.__path__, 'code.')]; \
	  [importlib.import_module(m) for m in mods]; \
	  print('  ok', len(mods), 'модулей')"
	@echo "JSON:"
	@find . \( -path ./.git -o -path '*/.venv' -o -path './results/runs' -o -path './data/external' \) -prune -o -name '*.json' -print | sort | \
	  while read -r f; do \
	    $(PYTHON) -c "import json, sys; json.load(open(sys.argv[1], encoding='utf-8'))" "$$f" || exit 1; \
	    echo "  ok $$f"; \
	  done
	@echo "YAML:"
	@if $(PYTHON) -c "import yaml" 2>/dev/null; then \
	  { find code -name '*.yaml' -not -path '*/.venv/*' | sort; echo CITATION.cff; } | \
	  while read -r f; do \
	    $(PYTHON) -c "import sys, yaml; yaml.safe_load(open(sys.argv[1], encoding='utf-8'))" "$$f" || exit 1; \
	    echo "  ok $$f"; \
	  done; \
	else \
	  echo "  pyyaml не установлен — проверка YAML пропущена (pip install -r code/requirements.txt)"; \
	fi
	@echo "check: успешно"

test: ## pytest: модель аннотаторов (предложения 2 и 3), метрики поиска, ответов, цитирования, отказа и статистика
	$(PYTHON) -m pytest tests -q

# --- Статья и слайды -----------------------------------------------------------------------

LATEX = pdflatex -interaction=nonstopmode -halt-on-error

paper: ## paper/main.pdf: pdflatex → bibtex → pdflatex ×2
	cd paper && $(LATEX) main.tex >/dev/null && bibtex main >/dev/null && $(LATEX) main.tex >/dev/null && $(LATEX) main.tex >/dev/null
	@grep -E "Warning: (Citation|Reference).*undefined" paper/main.log || echo "paper: ссылки разрешены"

slides: ## slides/main.pdf и slides/one_slide.pdf
	cd slides && $(LATEX) main.tex >/dev/null && $(LATEX) main.tex >/dev/null && $(LATEX) one_slide.tex >/dev/null

reproduce: ## всё заново из закреплённых входов: аудит (расчёт и рисунки), предварительные эксперименты, тесты, статья, слайды
	$(PYTHON) -m code.audit --stage compute
	$(PYTHON) -m code.audit --stage plots
	$(MAKE) prelim test paper slides PYTHON=$(PYTHON)
