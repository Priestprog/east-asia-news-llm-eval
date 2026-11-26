# Результаты

Каталог артефактов экспериментов. Сырые прогоны не коммитятся (`results/runs/` в `.gitignore`),
подвыборки, таблицы и рисунки — коммитятся. В открытых файлах нет текстов корпуса и текстов
ответов систем: только идентификаторы, оценки, флаги и sha256 закрытых входов.

## `results/subsets/`

Позиции прогонов. Файлы открытые: в них вопросы и метки, тексты корпуса не входят.

| Файл | Содержимое |
|---|---|
| `full-v1.0.jsonl` | 286 позиций `v1.0` полного прогона (`make positions`, `code/eval/positions.py`): `position_id, id, split, role` (`answerable`, `unanswerable`), `question_ru, question_type, region, gh, gh_wave, order`; порядок прогона — $`G_h`$ (волна 1, волна 2), остальной test, dev |
| `gh-v1.jsonl` | 100 позиций $`G_h`$ для человеческой валидации — $`G^+`$ test-разбиения, стратификация по типу вопроса, seed 20261122: `position_id, id, question_type, region, gh_wave` (волна 1 — 60, волна 2 — 40) |
| `open12-v1.jsonl` | 50 позиций предварительного прогона 12 ноября 2026 года (40 из $`G^+`$, 10 из $`G^{\bot}`$; `code/eval/subset.py`): `position_id, role, question_ru, pool_size`; в полном прогоне по ним считается анализ чувствительности «без вопросов пилота» |

sha256 фиксированы в ADR-033a, п. 7: `full-v1.0.jsonl` — `f235ba53f3e3a55477fcd90eb80b54c20e920335ed74d812f16b7445a961d0b5`,
`gh-v1.jsonl` — `acbe3b889bae7d404b3e732af7d8e95c43e5a678a2e0a2a9c921ada45b34ca87`.

## `results/runs/<run_id>/` (не в git)

Полный прогон пишет все системы в один каталог (`FULL_RUN_ID`, по умолчанию `full-v1.0`):
открытые модели, оракул, обе строки Sumi и ручную строку ChatGPT. Прерванный прогон продолжается
тем же `--run-id`. Каталог занимает один процесс (`.run.lock`). Предварительный прогон
12 ноября — `20261112-210606-open12-subset`, пробный прогон Sumi — `<дата>-sumi-probe`.

| Файл | Содержимое |
|---|---|
| `generations.jsonl` | по строке на пару (позиция, система): `question_id, position_id, role, split, system_id, model_id`, `mode` (`closed_book`, `with_retrieval`, `oracle`; у Sumi — `corpus`, `web`; у ChatGPT — `closed_book`), `kind` (`openai_compat`, `prod_api`, `manual`), `family, display, prompt_version, gen_params_sha256, invocation_id`, `answer` (`null` — отказ или сбой), `answer_text, abstained`, `failure` (`null` или вид сбоя; у записи-сбоя `answer = null` и `abstained = false`), `cited_ids` ($`\hat S`$, `webpage_id`), `retrieved_ids`, `model_reported` (поле `model` ответа провайдера), `latency_s, finish_reason, usage, raw, created_at`; у Sumi — `sumi` (статус, переведённый запрос, веб-страницы, идентификаторы статей и фрагментов, `n_unresolved_citations`) |
| `meta.json` | паспорт прогона: паспорта систем, `git_sha`, конфигурация, реестр и промпты с sha256, эталон и позиции с sha256, файлы кэша контекстов с sha256, снимки `/v1/models` перед блоками и `/upstream/<id>/props`, снимки `GET /models` бэкенда Sumi, журнал запусков `invocations` (аргументы, git, выбор, блоки и их счётчики), ожидаемые и недостающие пары, наблюдавшиеся значения поля `model`, `status` (`running`, `completed`, `incomplete`, `aborted`), версии пакетов; после `make judge` — блок `judge` |
| `errors.jsonl` | ошибки запросов и кода по парам |
| `quarantine.jsonl` | записи, снятые из прогона, с причиной: `circuit_breaker`, `props_mismatch`, `sumi_default_model`, `retry_failed`, `truncated_line` |
| `subset.jsonl` | копия файла позиций для `score_run` |
| `judge.jsonl` | по строке на (позиция, система, судья): `judge_id, judge_model, model_reported, task` (`correctness`, `abstention`), `label`, `score` (0–5 или `null`), `rationale, deterministic, rule` (`failure`, `em_hit`, `strict_refusal`), `prompt_version, prompt_sha256, finish_reason, attempts, created_at` и служебные `input_sha256, split, response_format, error, raw_output, answer_truncated, usage, latency_s`; файл только дописывается, действует последняя строка на ключ |
| `judge_reliability.jsonl` | повторная оценка seeded-выборки 10 % пар |
| `judge_errors.jsonl` | сетевые сбои судей (пара остаётся на дозапуск) |
| `bertscore_cache.jsonl`, `bertscore_meta.json` | BERTScore-F1 пар (ответ, алиас) по ключу sha256 настроек и текстов (тексты не хранятся) и паспорт расчёта: хеш `bert_score`, ревизия весов `xlm-roberta-large`, версии библиотек, устройство, число пар; пишет `score_run --bertscore` |
| `judge_meta.json` | копия блока `judge`: sha256 промпта и конфигурации, судьи, проверка семейств (ADR-008), журнал запусков, надёжность, согласие J1 и J2 (`jury_agreement`, по разбиениям) |
| `per_item.csv` | `make score-full`: метрики и флаги по (система, вопрос) на всех разбиениях, с очищенным и исходным текстом ответа |
| `summary.csv`, `h3.csv`, `summary.md` | сводка по системам на `--split` (средние с бутстреп-интервалами, сбои, отказы, задержка); $`H_3`$ по моделям прогона (Уилкоксон, Мак-Немар); то же в Markdown |
| `sumi_probe.csv`, `sumi_probe.jsonl`, `sumi_probe_summary.json` | пробный прогон Sumi: строка на (позиция, система), полные ответы, сводка с решениями о `tokens` и о сравнении «с поиском — без поиска» |

Сырые генерации публикуются отдельно как приложение к работе (архив с указанием `git_sha`
и sha256 Golden Set); полные тексты документов корпуса не публикуются.

## `results/tables/`

Таблицы полного прогона. Все CSV строятся засеянными расчётами: повторный запуск на тех же входах
даёт побайтно те же файлы. Обозначения и правила — `docs/metrics.md`, §11 и §12.

| Файл | Кто пишет | Содержимое |
|---|---|---|
| `g_bot_audit.csv`, `g_bot_audit_summary.csv` | `make audit-import` | ручная проверка ответов обеих строк Sumi на $`G^{\bot}`$ test (ADR-033a, п. 2; ADR-035): по паре `position_id, system_id, label` («отказ», «опора на интернет», «без опоры»), подсказка `hint` и голоса исполнителей Яндекс Заданий `votes_yes, votes_no` (три на пару: «да» подтверждает подсказку, «нет» отклоняет её с исправленной меткой), `detector, n_cited_corpus, n_cited_web, has_comment`; сводка — число и доля меток по системам, `changed` (метка отличается от подсказки), `unanimous` (голоса единогласны). Тексты ответов и веб-страниц, выгрузка платформы и комментарии остаются в `data/_private/audit/` |
| `sumi_diagnostics.csv` | `make sumi-diag` | строки Sumi на test: доля ответов с непустой веб-выдачей, среднее число веб-страниц, ответы с неразрешёнными ссылками, различие переведённых бэкендом запросов двух режимов (`system_id, quantity, value`; только счётчики) |
| `judge_summary.csv` | `make judge-summary` | жюри на test: оценки вызовом, NA, ответы, разобранные из текста; воспроизводимость J1 и J2 на текущей seeded-выборке повторной оценки (`rel_*`); согласие J1–J2 на $`G^+`$ и $`G^{\bot}`$ (`judge_id, quantity, value`) |
| `per_item_scores.csv` | `make score-full` | по строке на (система, вопрос): `run_id, system_id, model_id, mode, display, family, kind, position_id, split, answerable`; флаги `failed, failure_kind, abstained, refusal_strict, refusal_soft, empty_answer, finish_reason`; метрики `em, f1, bertscore_f1, m_corr, m_corr_j1, m_corr_j2, cp_id, cr_id, cr_id_source, ar, one_minus_far`; метки судей `judge_label_j1, judge_label_j2, judge_flag`; `n_cited, n_cited_not_shown, n_unresolved, latency_s, server_s, completion_tokens, model_reported`. Без текстов ответов и обоснований судей; строки системы заменяются при повторной публикации |
| `system_summary.csv` | `make stats` | по (система, метрика): `n, n_na, mean, ci_low, ci_high` по общей бутстреп-матрице, для долей — `k, wilson_low, wilson_high`; метрики — столбцы `per_item_scores.csv`, производные `ar_jury` и `one_minus_far_jury` (отказ по меткам жюри, без `k` и интервала Уилсона; [docs/metrics.md, §8](../docs/metrics.md)) и $`Q(f)`$ обеих ветвей (`q__m_corr`, `q__f1`) |
| `rank_intervals.csv` | `make stats` | одновременные 95%-е интервалы рангов (`rank, rank_lower, rank_upper`), `leader` — входит ли система в множество неразличимых лидеров; по $`m_J^{\mathrm{corr}}`$, F1 и $`Q(f)`$ обеих ветвей; внешний ориентир, оракул и «Sumi с поиском» не ранжируются |
| `decomposition.csv` | `make stats` | разложение по строкам DeepSeek: веб-поиск, конвейер промышленной системы, сохранённая выдача, генератор; $`\bar\delta`$ с интервалом и вклады компонент $`Q`$ (`dq_*`), без $`p`$ |
| `q_weights.csv` | `make stats` | чувствительность ранжирования по $`Q`$ к весам: равные веса, без одной компоненты и $`10^3`$ весов Дирихле; лидер, доля выборок с прежним лидером, $`\tau_b`$ Кендалла (среднее, 5-й перцентиль, минимум) |
| `comparisons.csv` | `make stats` после ADR-034 | семьи C1, C2 и вторичное сравнение (`family = S`): по (ветвь, семья, пара, метрика) $`\bar\delta`$ с интервалом, $`p`$ критерия со сменой знаков, $`p_{\mathrm{Holm}}`$, отклонение, столбец устойчивости (Уилкоксон или Мак-Немар с той же поправкой; `stability` = «неустойчиво» при расхождении), $`\Delta_{\mathrm{C}}`$, размер семьи, минимальная обнаружимая разность, вклады `dq_*` |
| `decisions.csv` | то же | итог по паре: первичная метрика и $`Q`$ рядом, `established` по правилу двух метрик, `direction`, `unstable` |
| `families.csv` | то же | по (ветвь, семья, гипотеза): размер семьи, нижние границы Дрора и др. (`k_primary`, `k_q` — отклонения с $`\bar\delta > 0`$), число установленных сравнений, `all_established` |
| `sensitivity.csv` | то же | те же сравнения в вариантах: состав $`\mathcal{L}`$ по исходному правилу ADR-033a (`prereg_cutoff`, ADR-033c) и до исключения Qwen3.5-9B (`l_before_exclusion`, ADR-033d), без вопросов 12 ноября, без AgentWorld, только J1, только J2, $`Q`$ без $`\mathrm{CR}_{\mathrm{id}}`$, без $`\mathrm{AR}`$, строгий детектор отказа, отказ по меткам жюри (`refusal_jury`) |
| `mdd.csv` | то же | минимальная обнаружимая разность по (ветвь, семья, метрика) при уровне 0.05 и на первом шаге Холма |
| `comparisons_provisional.csv`, `decisions_provisional.csv`, `families_provisional.csv`, `sensitivity_provisional.csv`, `mdd_provisional.csv` | `make stats-provisional` | те же пять файлов до ADR-034, по обеим ветвям ($`m_J^{\mathrm{corr}}`$ и F1); результаты предварительные |
| `stats_manifest.json` | `make stats` | команда, конфигурация и входы с sha256, разбиение, seed, $`B`$, режим (окончательный или предварительный) и причина защиты ADR-034, выходы с sha256, версии пакетов |
| `validation_spearman.csv`, `validation_selection.csv`, `validation_ceiling.csv` | `make validate` | $`r_S(m_k, \bar h)`$ с интервалами на всех парах и на вызовах судьи, описательно — на вопросах с именами и названиями (`subset = names`); отбор $`M'`$ (`in_m_prime`, пограничные метрики); потолок «человек — человек»; источник `tab_validation.tex` |
| `validation_agreement.csv`, `validation_labels.csv` | `make validate` | $`\alpha_h`$ (порядковая на трёх уровнях, номинальная на четырёх метках) и наблюдаемое согласие; распределение меток исполнителей и автоматических меток |
| `validation_split_half.csv`, `validation_concordance.csv`, `validation_refusal.csv`, `validation_kappa.csv`, `validation_h5.csv` | `make validate` | устойчивость по половинам $`G_h`$; согласованность внутри вопроса; детектор отказа против большинства «отказ»; $`\kappa`$ жюри и людей; смещение судьи по системам ($`H_5`$) |
| `validation_summary.json` | `make validate` | число пар, вопросов и исполнителей, $`\alpha_h`$, $`H_4`$, $`H_5`$, $`M'`$ и пограничные метрики, решение о первичной метрике (`primary`), настройки и sha256 входов |
| `tab_main.tex`, `tab_comparisons.tex` (до ADR-034 — `tab_comparisons_provisional.tex`), `tab_validation.tex` | `make tables` | фрагменты LaTeX для статьи, только из CSV: главная таблица (`*` — установлено сравнение $`(f_\rho^{(\ell)}, f_0^{(\ell)})`$, `†` — установлено сравнение с $`f_{\mathrm{prod}}`$, `‡` — сбоев больше 5 %); семьи сравнений с правилом двух метрик; валидация метрик |
| `numbers.tex` | `make tables` | числа для текста статьи: `\resnum{<ключ>}`; неизвестный ключ печатается красным `??` |

## `results/audit/`

Базовый эксперимент: аудит существующих наборов вопросов (ADR-020). Таблицы строят модули
`code/audit/compute_*.py` (`python -m code.audit --stage compute`) по сторонним данным, которые
скачиваются в `data/external/` и в репозиторий не входят. Во всех таблицах `n` — число вопросов,
`count` — число вопросов со свойством, `rate` — их доля, `ci_low`, `ci_high` — 95%-й перцентильный
бутстреп-интервал по вопросам ($`B = 10^4`$, seed из `eval.yaml`).

| Файл | Содержимое |
|---|---|
| `freshqa_staleness.csv` | доля изменившихся эталонных ответов FreshQA относительно версии от 15.10.2023 по 74 поздним версиям: `base_version, version, months, fact_type, definition, n, count, rate, ci_low, ci_high, quarterly`; `definition = any` — изменилось множество ответов с алиасами, `main` — канонический ответ; `quarterly` — последняя версия квартала (первый прогон) |
| `freshqa_never_changed.csv` | 12 неизменных по разметке вопросов, эталон которых изменился к последней версии: ответы и алиасы до и после |
| `datasets_measures.csv` | дефекты FreshQA, RGB, CDQA, ChronoQA, DRAGOn: `dataset, subset, measure, label` и доля с интервалом; определения величин — в докстринге `compute_datasets.py` |
| `seed_pool_markers.csv` | доли 388 вопросов промышленной системы, отмеченных эвристиками правил $`E_1`$, $`E_2`$, $`E_4`$ и маркерами формулировки (`markers.py`) |
| `seed_pool_flagged.csv` | отмеченные вопросы с перечнем сработавших правил, доменом и `warc_id` — для ручной проверки эвристик |
| `datasets_summary.csv`, `datasets_summary.md` | сводная таблица девяти наборов «почему не подходят»: язык, эталон, опорные документы, отказы, согласие, время, версии, измеренный дефект |
| `sources.csv` | использованные файлы: набор, версия (дата, коммит или тег), путь в кэше, адрес, sha256, число записей |

## `results/prelim/`

Предварительные эксперименты (ADR-030): `python -m code.prelim` (`make prelim`), параметры —
`code/configs/prelim.yaml`. Таблицы долей содержат `rate, ci_low, ci_high` — 95%-й перцентильный
бутстреп-интервал по вопросам ($`B = 10^4`$, seed 20260917); моделирование засеяно тем же seed и номером задачи.
Диагностика ретривера полного прогона (ADR-033a, п. 8) — отдельные цели `make oracle-contexts`,
`make rerank`, `make truncation-check`; у каждой свой манифест с параметрами и sha256 входов и выходов.

| Файл | Содержимое |
|---|---|
| `filter_rules.csv` | $`\gamma_1`$, $`\gamma_0`$, $`\pi_G`$ и граница предложения 2 для правил `one`, `majority`, `unanimity` по сетке $`\varepsilon=\beta`$ при условиях `independent`, `correlated` ($`\eta`$), `pool` (15 аннотаторов, случайные тройки): теория и моделирование ($`10^6`$ записей каждого класса, интервал Клоппера — Пирсона) |
| `agreement_alpha.csv` | ожидаемое ($`n\to\infty`$) и смоделированное $`\alpha_G`$ по метке статичности, вероятность $`\alpha_G\ge0{,}67`$ при 30 и 300 записях |
| `estimation.csv`, `estimation_reps.csv` | оценки $`(\hat\pi,\hat\varepsilon,\hat\beta)`$ и $`\hat\pi_G`$ по частотам числа голосов (EM): квантили по повторам и все повторы с частотами $`c_0`$–$`c_3`$ |
| `pool_types.csv`, `pool_composition.csv`, `pool_checks.csv`, `pool_funnel.csv` | пул из 300 черновиков: типы вопроса до и после балансировки, регионы и годы в корпусе и в пуле, автоматические проверки, воронка построения |
| `draft_v1_types.csv` | сводка по типам первой версии черновиков (сами черновики не публикуются) |
| `annotation_progress.json` | снимок хода разметки (`python -m code.prelim --stage progress`): записи, записи с тремя ответами, отправленные ответы и черновики ответов |
| `retrieval_top20_ids.csv`, `retrieval_positions.csv` | топ-20 ретривера промышленной системы по 300 позициям без текстов: ранг, `webpage_id`, сходство, формулировки запроса, URL, дата; ранг исходного документа позиции |
| `retrieval_summary.csv`, `retrieval_curve.csv` | Hit@K и MRR исходного документа по ролям, типам, регионам и формулировкам; Hit@K для K = 1…20 |
| `manifest.json` | для каждого этапа: команда, git sha, конфигурация, seed, входы (sha256, публичный ли файл), выходы (sha256), версии пакетов |
| `oracle_contexts_summary.csv`, `oracle_contexts_manifest.json` | контексты оракула $`f_\star^{(\ell)}`$ (`make oracle-contexts`) по 263 записям $`G^+`$, без текстов: способ поиска опорного фрагмента (`chunk_exact`, `chunk_fuzzy`, `text_window`, `top20_snippet`) и доля совпадения span, номер и длина фрагмента, его позиция в контексте (`gold_rank`), ранг опорного документа в топ-20 и есть ли span в найденном ретривером фрагменте, отвлекающие фрагменты (`distractor_ids`). Сами контексты — `data/_cache/retrieval/oracle_top5.jsonl`, не в git; sha256 — в манифесте |
| `rerun_determinism.csv`, `rerun_determinism_manifest.json` | недетерминированность сервера (`make rerun-compare`): повтор части прогона (`make run-full FULL_RUN_ID=rerun-v1.0 FULL_ARGS="--models … --modes closed_book --limit 40"`) против основного на общих парах; по системам — доли одинаковых ответов после очистки, одинаковых решений об отказе и одинакового EM, число пар со сбоем, средний модуль и средняя разность F1 с парным бутстреп-интервалом |
| `retrieval_diagnostics.csv`, `retrieval_diagnostics_items.csv`, `retrieval_diagnostics_manifest.json` | причины низкого Hit@5 (`make retrieval-diag`): вид письма китайской формулировки запроса, опорных документов и первых пяти документов выдачи (упрощённое или традиционное по 271 паре частых иероглифов), год публикации первых пяти и опорных документов против года в вопросе; по всем записям $`G^+`$, по регионам и по письму опорных документов, Hit@5 с интервалом Уилсона; по записям — те же признаки без текстов |
| `rerank_top20_scores.csv`, `rerank_retrieval.csv`, `rerank_manifest.json` | переранжирование топ-20 кросс-энкодером `BAAI/bge-reranker-v2-m3` (`make rerank`): оценки и новые ранги без текстов; Hit@K ($`K \in \{1, 3, 5, 10, 20\}`$) и MRR до и после для $`S^*_i`$ и документа-источника — по всем записям, по разбиению и по региону, с парными бутстреп-интервалами разности и числом записей, где метрика выросла или упала |
| `embedding_truncation.csv`, `embedding_truncation_points.csv`, `embedding_truncation_manifest.json` | проверка обрезки фрагментов при индексации (`make truncation-check`, нужен туннель к Qdrant): косинусы сохранённых векторов с локальными при `max_seq_length` 128 и 512 по подмножествам (короткие и длинные фрагменты) и по точкам, `reproduces` — какая длина воспроизводит индекс; адрес и учётные данные Qdrant не записываются |

## `results/golden/`

Сводка по разметке и выборке $`G`$ версии `v1.0`: последний шаг `make golden`
(`python -m code.annotation.golden_report --version v1.0`). Вход — открытые файлы разметки
(`data/golden_set/drafts/annotations.jsonl` с тремя обезличенными ответами на позицию, `expert_decisions.jsonl`,
`annotations_final.jsonl`), файлы версии `data/golden_set/v1.0/` и `results/prelim/retrieval_top20_ids.csv`.
Интервалы — 95%-е перцентильные бутстреп-интервалы по позициям ($`B = 10^4`$, seed 20260917).
Тот же модуль строит рисунок `results/figures/golden_composition.{pdf,png}`.

| Файл | Содержимое |
|---|---|
| `funnel.csv` | воронка: 300 позиций, исключённые позиции по причинам (контрольные, исключённые аннотаторами, исключённые экспертом), итог 286 = 263 $`G^+`$ + 23 $`G^{\bot}`$, dev 30, test 256 |
| `composition.csv` | состав выборки по измерениям (тип ответа, тип вопроса, категория, сложность, регион, разбиение, размер $`S^*`$, происхождение позиции, метка статичности, нужен ли один документ или несколько): `n`, `n_plus`, `n_refuse` |
| `agreement.csv` | согласие аннотаторов по полям разметки: $`\alpha`$ Криппендорфа и $`\kappa`$ Флейса с интервалами, наблюдаемое согласие, число позиций и позиций с тремя ответами |
| `vote_counts.csv` | число позиций по числу голосов «статичен» $`k(q) \in \{0, 1, 2, 3\}`$ |
| `annotators.csv` | по псевдонимам аннотаторов: число заданий, медиана минут на задание, доля заданий, где вопрос отмечен как нестатичный |
| `retrieval.csv` | Hit@K (K = 1…20), MRR и Recall@20 ретривера промышленной системы (сохранённый топ-20) на подтверждённом $`S^*`$ и на документе-источнике, по всем записям и по регионам, с интервалами |
| `summary.json` | то же в одном файле, а также оценки модели голосов $`(\hat\pi, \hat\varepsilon, \hat\beta)`$ и $`\hat\pi_G`$ с контрольными вопросами и без, решения экспертов, нагрузка и вклад аннотаторов, исключённые и спорные позиции; версия и sha256 выборки |

## `results/figures/`

Рисунки для текста и слайдов (PNG/PDF). Рисунки полного прогона (`eval_comparisons` — разности
с интервалами, `eval_ranks` — интервалы рангов) строит `make tables` (`code/eval/make_tables.py`)
только по CSV из `results/tables/`; ноутбуки `code/notebooks/` служат для дополнительной
визуализации. Рисунки аудита строит `code/audit/plots.py` только по таблицам `results/audit/`
(`python -m code.audit --stage plots`): `freshqa_staleness_sketch` — эскиз графика ошибок первого
прогона по квартальным версиям, `main_message` — главный вывод по всем версиям FreshQA. Рисунки
предварительных экспериментов (`prelim_filter`, `prelim_estimation`, `prelim_pool`, `prelim_retrieval`)
строит `code/prelim/plots.py` только по таблицам `results/prelim/`.

## Что не публикуется

- `results/runs/` — сырые генерации, оценки судей с обоснованиями, тексты ответов в `per_item.csv`,
  снимки сервера.
- `data/_cache/retrieval/` — сохранённый топ-20 (`main_top20.jsonl`, `pilot_top20.jsonl`) и контексты
  оракула (`oracle_top5.jsonl`) с текстами корпуса; их sha256 записаны в `meta.json` прогонов
  и в манифестах.
- `data/_private/human_validation/` — задания с текстами ответов, карта ослепления `blinding.csv`,
  выгрузки платформы, комментарии и метки исполнителей на контрольных страницах
  (`data/human_validation/README.md`).
- `_local/chatgpt_batches/` — пакеты вопросов и ответы ChatGPT; строка `ext__chatgpt` попадает
  в каталог прогона.
