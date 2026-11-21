# Makefile каркаса ВКР «Система оценки качества ответов больших языковых моделей
# по новостным текстам стран Восточной Азии».
#
# Все цели вызывают модули пакета code/ из корня репозитория (python -m code.<пакет>.<модуль>),
# поэтому make запускается из корня. Интерпретатор переопределяется переменной PYTHON,
# например: make check PYTHON=code/.venv/bin/python
#
# Статус: каркас. Содержательные модули завершаются NotImplementedError; рабочими являются
# цели audit (базовый эксперимент, ADR-020) и check (компиляция, импорт, валидация JSON/YAML).

PYTHON       ?= python3
EVAL_CONFIG  ?= code/configs/eval.yaml
JUDGE_CONFIG ?= code/configs/judge.yaml
SYSTEM       ?= code/configs/systems/prod.yaml
GS_VERSION   ?= v1.0
# Разметка в Argilla: annotation.yaml — пилот, annotation_main.yaml — единый пул (300 позиций),
# annotation_expert.yaml — экспертное перекрытие (ADR-032; make annotation-progress ANNOTATION_CONFIG=…)
ANNOTATION_CONFIG ?= code/configs/annotation_main.yaml
# Идентификатор прогона: дата-время и имя конфигурации системы (например 20270115-093000-prod).
RUN_ID       ?= $(shell date +%Y%m%d-%H%M%S)-$(notdir $(basename $(SYSTEM)))

.PHONY: help audit seed-remap snapshot sample drafts pilot-drafts main-menu-export main-menu-import main-balance main-translate main-topk translate topk annotation-setup annotation-push annotation-update-settings annotation-progress annotation-pull agreement build-gs golden run judge run-subset score-subset validate stats tables check prelim prelim-progress test paper slides reproduce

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

judge: ## оценка генераций прогона RUN_ID судьёй ℓ_J (рубрика из 8 критериев) → results/runs/RUN_ID/judge.jsonl
	$(PYTHON) -m code.eval.run_judge --config $(EVAL_CONFIG) --judge-config $(JUDGE_CONFIG) --run-id $(RUN_ID)

# Предварительный прогон 12 открытых систем {f_0, f_ρ} × 6 моделей на подвыборке 40 G+ / 10 G⊥ (без f_prod
# и судьи, только детерминированные метрики). Прерванный прогон продолжается тем же SUBSET_RUN_ID.
SUBSET_CONFIG ?= code/configs/run_subset.yaml
SUBSET_RUN_ID ?= $(shell date +%Y%m%d-%H%M%S)-open12-subset

run-subset: ## 6 моделей × {f_0, f_ρ} на подвыборке results/subsets/open12-v1.jsonl → results/runs/SUBSET_RUN_ID/{generations.jsonl, meta.json}
	$(PYTHON) -m code.eval.run_generation --config $(SUBSET_CONFIG) --run-id $(SUBSET_RUN_ID)

score-subset: ## EM, F1, CP_id, CR_id, AR, 1−FAR и H3 (f_ρ против f_0) прогона SUBSET_RUN_ID → per_item.csv, summary.csv, h3.csv, summary.md
	$(PYTHON) -m code.eval.score_run --config $(SUBSET_CONFIG) --run-id $(SUBSET_RUN_ID)

# --- Валидация метрик, статистика, таблицы -----------------------------------------------

validate: ## отбор M' = {m_k : r_S(m_k, h̄) ≥ r_s_min} ∪ M_det по человеческим оценкам → results/tables/validation.csv
	$(PYTHON) -m code.eval.validate_metrics --config $(EVAL_CONFIG)

stats: ## парный бутстреп (B=10^4), двусторонний Уилкоксон, Холм (significance_level=0.05, четыре семьи), Δ_C Клиффа: f' ≠ f_prod и пары (f_ρ^{(ℓ)}, f_0^{(ℓ)})
	$(PYTHON) -m code.eval.stats --config $(EVAL_CONFIG)

tables: ## results/tables/main_table.md и main_table_long.csv (mean [lo; hi], звёздочка при p_Holm < 0.05, Q(f), ранг)
	$(PYTHON) -m code.eval.make_tables --config $(EVAL_CONFIG)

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
