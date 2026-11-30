r"""Прогон систем $f \in \mathcal{H}_{\mathrm{eval}}$ на позициях Golden Set.

Результат — каталог ``results/runs/<run_id>/`` с файлами:

* ``generations.jsonl`` — по строке на пару (позиция, система): ``question_id, position_id, role, system_id,
  model_id, mode, prompt_version, answer`` (``None`` — отказ или сбой), ``answer_text, abstained, cited_ids,
  retrieved_ids, model_reported, latency_s, finish_reason, usage, raw, created_at``;
* ``meta.json`` — паспорт прогона: ``run_id, system`` (паспорта систем), ``git_sha`` репозитория,
  ``models_snapshot`` (ответ ``/v1/models`` провайдера), эталон, ``date``, версии ключевых пакетов.

Условия воспроизводимости: ``temperature = 0``, фиксированный ``seed``; fail-fast при
неизвестной модели (``UnknownModelError``). Выдача Sumi в кэш ретривера не пишется: кэш — вход
$f_\rho^{(\ell)}$ с зафиксированным sha256.

Режим подвыборки (``--config code/configs/run_subset.yaml``, ``make run-subset``): 12 открытых систем
$\{f_0^{(\ell)}, f_\rho^{(\ell)}\}_{\ell \in \mathcal{L}}$ на seeded-подвыборке вопросов (``code.eval.subset``),
все системы пишут в один каталог прогона. Модели идут по очереди (все вопросы, оба режима), чтобы
llama-swap не перезагружал веса; внутри модели — ``concurrency`` параллельных запросов, упавшие
запросы повторяются по одному. Прогон возобновляем: пары (``position_id``, ``system_id``), уже
записанные в ``generations.jsonl``, пропускаются. Ошибки запросов пишутся в ``errors.jsonl``.
В ``meta.json`` дополнительно: конфигурация, промпты с sha256, подвыборка и эталон (путь, sha256),
наблюдавшиеся значения поля ``model`` по каждой модели.

Полный прогон (подкоманда ``full``, ``code/configs/run_full.yaml``, ADR-033a): открытые модели $\ell \in \mathcal{L}$
из реестра ``code/configs/models.yaml`` в режимах ``closed_book`` ($f_0^{(\ell)}$, ``f_0__<slug>``),
``with_retrieval`` ($f_\rho^{(\ell)}$, ``f_rho__<slug>``) и ``oracle`` ($f_\star^{(\ell)}$, ``f_star__<slug>``:
тот же промпт, что у $f_\rho^{(\ell)}$, контекст — кэш идеального контекста) и блок Sumi (``sumi__corpus``,
``sumi__web``, ``kind: prod_api``) на позициях ``results/subsets/full-v1.0.jsonl`` (``code.eval.positions``:
сначала $G_h$, затем test, затем dev). Отличия от подвыборки:

* параметры каждой модели — из реестра (``max_tokens``, ``timeout_s``, ``concurrency``, ``stop``, ``extra_body``,
  ``merge_system``, ``role_glue_guard``, ``path_regex``); ``--concurrency`` — верхняя граница;
* у каждой записи ``split, kind`` (``openai_compat`` | ``prod_api`` | ``manual``), ``family, display``,
  ``gen_params_sha256`` (sha256 канонического JSON параметров, влияющих на ответ: модель, режим, промпт и его
  sha256, температура, seed, бюджет, стоп-строки, ``extra_body``, sha256 файлов кэша контекстов; без
  таймаутов, параллельности и адресов), ``invocation_id`` и ``failure`` (``None`` | ``length_no_answer`` | ``empty``
  | ``format_error`` | ``backend_error`` | ``llm_fallback`` | ``empty_query`` | ``timeout``); у Sumi — ``sumi``;
* возобновление запрещено, если у уже записанной пары той же системы другой ``gen_params_sha256``, и при
  незакоммиченных изменениях в отслеживаемых файлах (кроме ``--allow-dirty``, отметка — в ``meta``);
  каталог прогона занят одним процессом (``.run.lock``);
* ``meta.invocations`` пополняется при каждом запуске (аргументы, git, выбор, блоки); перед каждым блоком
  модели — снимок ``/v1/models``, после первого ответа блока — best-effort ``/upstream/<id>/props`` (путь весов,
  сборка, контекст слота, sha256 шаблона); путь весов из ``/props``, не совпавший с ``path_regex`` реестра, —
  подмена модели (блок прерывается, его записи этого запуска — в ``quarantine.jsonl``); при включённом
  ``server_guard`` блок ждёт окна на общем сервере (``code.eval.server_guard``: не с 00:00 до 04:00 по Москве с
  запасом ``blackout_margin_minutes`` и не пока занята модель коллег) и приостанавливается внутри блока: ночное
  окно проверяется по часам перед каждой новой отправкой и перед повторами, занятость сервера — каждые
  ``check_every`` ответов;
* автомат прерывания блока (ADR-033a, п. 4): больше 10 % ответов среди первых 40 ответов блока обрезаны по
  ``max_tokens`` (``length_no_answer`` или ``raw.truncated`` — ответ есть, но генерация шла до предела), содержат
  служебные теги или склеенные реплики (``format_error``, у GigaChat-20B — отсечённая склейка ``raw.role_glue_cut``):
  записи блока этого запуска переносятся в ``quarantine.jsonl``, после исправления сервера блок повторяется
  целиком; или 5 ошибок запроса подряд (записи остаются); ``--no-circuit-breaker`` выключает. Учитываемые
  признаки — ``circuit_breaker.failures`` конфигурации; у Sumi признаков ``truncated``/``role_glue`` нет, там
  считаются только сбои ответа;
* в паспорте блока — ``n_truncated``, ``n_role_glue`` и ``n_reasoning`` (ответов с рассуждением); у модели с
  ``thinking: hybrid | always``, ни разу не рассуждавшей за блок (не меньше 5 ответов), — ``thinking_not_observed``
  (сервер не включил рассуждение: нет ``--jinja`` или ``chat_template_kwargs`` проигнорированы; ADR-033a, п. 4);
* упавший запрос повторяется один раз по одному (таймаут открытой модели уже повторён клиентом); если повтор
  не удался, пишется запись-сбой — пара не пропадает молча; внутренние ошибки кода оставляют пару
  пустой и видны в ``errors.jsonl`` и в ``meta.missing``;
* ``meta.expected`` — ожидаемые пары по системам (объединение по запускам начатых блоков); статус прогона
  ``completed``, если все пары есть и все выбранные блоки запуска пройдены, иначе ``incomplete``
  (``meta.missing``, ``invocations[-1].blocks_not_run``); ``aborted`` — при остановке всего прогона
  (смена модели по умолчанию Sumi, прерывание с клавиатуры);
* Sumi: параметры запроса — только в ``code/configs/systems/sumi.yaml`` (раздел ``sumi.config``; тот же файл читает
  зонд ``code.eval.probe_sumi``); до и после блока модель по умолчанию бэкенда сверяется с ``expected_default``
  (``preflight``/``postflight``, точное равенство). Несовпадение или смена — остановка прогона, а записи блока этого
  запуска переносятся в ``quarantine.jsonl``: неизвестно, какие ответы получены уже с другим переводчиком.
  ``GET /models`` недоступен до блока — блок не начинается; после блока — повтор (``sumi.check_retries`` раз), затем
  блок отмечается непроверенным (статус ``aborted``, записи остаются); остальные блоки идут дальше;
* ``--retry-failed`` повторяет записи-сбои инфраструктуры (``timeout``, ``backend_error``, ``llm_fallback``,
  ``empty_query``) выбранных пар (системы, разбиение, ``--only-gh``, ``--limit``): они переносятся в
  ``quarantine.jsonl`` и генерируются заново;
* оборванная последняя строка ``generations.jsonl`` (процесс убит во время записи) при запуске переносится в
  ``quarantine.jsonl`` (``reason: truncated_line``), пара генерируется заново; целая запись без перевода строки
  сохраняется.

Подкоманда ``import-manual`` добавляет ручную строку ``ext__chatgpt`` (``kind: manual``) из разобранных
ответов ``code.eval.chatgpt_batches`` в тот же каталог; ``subset.jsonl`` каталога — копия файла позиций
(для ``code.eval.score_run``).
"""

from __future__ import annotations

import argparse
import fnmatch
import hashlib
import json
import math
import os
import platform
import statistics
import subprocess
import sys
import threading
import time
from collections import Counter, deque
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, as_completed, wait
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

from code import REPO_ROOT, load_config

GENERATION_FIELDS: tuple[str, ...] = (
    "question_id", "system_id", "answer", "cited_ids", "retrieved_ids",
    "model_reported", "latency_s", "raw", "created_at",
)
META_FIELDS: tuple[str, ...] = (
    "run_id", "system", "git_sha", "models_snapshot", "golden_set", "date", "packages", "status",
)
MODE_PREFIX = {"closed_book": "f_0", "with_retrieval": "f_rho"}


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def log(message: str) -> None:
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {message}", flush=True)


def load_golden_set(path: str | Path, split: str | None = None) -> list[dict]:
    """Читает JSONL Golden Set; при ``split`` оставляет записи с этим значением поля ``split``."""
    with open(path, encoding="utf-8") as fh:
        records = [json.loads(line) for line in fh if line.strip()]
    return [r for r in records if split is None or r.get("split") == split]


def git_sha(repo_root: str | Path | None = None) -> str:
    """``git rev-parse HEAD`` репозитория (с пометкой ``-dirty`` при незакоммиченных изменениях)."""
    root = str(repo_root or REPO_ROOT)
    try:
        sha = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True,
                             check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=root,
                               capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
    return sha + ("-dirty" if dirty else "")


def snapshot_models(base_url: str | None, api_key: str | None) -> dict:
    """Снимок ``/v1/models`` провайдера до прогона — защита от тихой подмены модели."""
    from openai import OpenAI

    if not base_url or not api_key:
        raise RuntimeError("нет IVRAN_LLM_BASE_URL или IVRAN_LLM_API_KEY в .env (см. code/README.md)")
    page = OpenAI(base_url=base_url, api_key=api_key, timeout=60, max_retries=2).models.list()
    return {"taken_at": _now(), "ids": [m.id for m in page.data], "data": [m.model_dump() for m in page.data]}


def write_meta(run_dir: Path, meta: dict) -> None:
    """Записывает ``meta.json`` (поля ``META_FIELDS`` и дополнительные поля прогона)."""
    tmp = run_dir / "meta.json.tmp"
    tmp.write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(run_dir / "meta.json")


def _packages() -> dict:
    from importlib.metadata import PackageNotFoundError, version

    out = {"python": platform.python_version()}
    for name in ("openai", "numpy", "scipy", "pymorphy3", "pyyaml", "requests"):
        try:
            out[name] = version(name)
        except PackageNotFoundError:
            out[name] = None
    return out


def run(system_config_path: str, eval_config_path: str, run_id: str, resume: bool = False) -> Path:
    r"""Прогон одной системы по ``eval.yaml``: конфигурации → ``load_system`` → снимок моделей → цикл по $q_i$ →
    ``generations.jsonl`` + ``meta.json``. ``resume`` — продолжить прерванный прогон по уже
    записанным ``question_id``."""
    raise NotImplementedError("прогон одной системы на Golden Set не реализован; полный прогон — run_full() "
                              "(code/configs/run_full.yaml), подвыборка открытых систем — run_subset()")


# ------------------------------------------------------------------ прогон подвыборки открытых систем

def model_slug(model_id: str) -> str:
    return model_id.lower().replace("/", "_").replace(":", "_")


def system_config(cfg: dict, model_id: str, mode: str, prompts: dict) -> dict:
    r"""Конфигурация $f_0^{(\ell)}$ / $f_\rho^{(\ell)}$: шаблон из ``code/configs/systems/`` и параметры прогона."""
    mode_cfg = cfg["modes"][mode]
    base = load_config(REPO_ROOT / mode_cfg["system_template"])
    gen = cfg["generation"]
    prov = cfg["provider"]
    version = mode_cfg["prompt_version"]
    base.update({
        "system_id": f"{MODE_PREFIX[mode]}__{model_slug(model_id)}",
        "model_id": model_id,
        "quantization": None,
        "base_url": prov["base_url"],
        "api_key": prov["api_key"],
        "timeout_s": prov.get("timeout_s", 900),
        "max_retries": prov.get("max_retries", 3),
        "temperature": gen["temperature"],
        "seed": gen["seed"],
        "max_tokens": gen["max_tokens"],
        "prompt_version": version,
        "prompt": prompts[version],
        "fail_fast_on_unknown_model": True,
    })
    if mode == "with_retrieval":
        base.update({"k": mode_cfg.get("k", 5), "doc_max_chars": mode_cfg.get("doc_max_chars", 1500),
                     "retriever_cache": list(mode_cfg["retriever_cache"])})
    return base


def public_passport(config: dict) -> dict:
    """Паспорт системы для ``meta.json`` без секретов и без текста промпта (он — в ``prompts``)."""
    return {k: v for k, v in config.items() if k not in {"api_key", "base_url", "prompt"}}


def load_done(path: Path) -> set[tuple[str, str]]:
    done: set[tuple[str, str]] = set()
    if path.exists():
        with path.open(encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    rec = json.loads(line)
                    done.add((rec["position_id"], rec["system_id"]))
    return done


def _record(item: dict, system, mode: str, out) -> dict:
    raw = dict(out.raw)
    return {
        "question_id": item["position_id"],
        "position_id": item["position_id"],
        "role": item["role"],
        "system_id": system.system_id,
        "model_id": system.model_id,
        "mode": mode,
        "prompt_version": system.config["prompt_version"],
        "answer": out.answer,
        "answer_text": raw.get("answer_text"),
        "abstained": out.answer is None,
        "cited_ids": sorted(out.cited_ids),
        "retrieved_ids": list(out.retrieved_ids),
        "model_reported": out.model_reported,
        "latency_s": out.latency_s,
        "finish_reason": raw.get("finish_reason"),
        "usage": raw.get("usage"),
        "failure": raw.get("failure"),
        "raw": raw,
        "created_at": _now(),
    }


def run_subset(config_path: str, run_id: str, subset_path: str | None = None, models: Sequence[str] | None = None,
               modes: Sequence[str] | None = None, limit: int | None = None, concurrency: int | None = None) -> Path:
    """Прогон 12 открытых систем на подвыборке (см. докстринг модуля); возвращает каталог прогона."""
    import yaml

    from code.eval.subset import (build_interim_reference, build_subset, file_sha256, read_jsonl,
                                  write_jsonl)
    from code.systems.base import UnknownModelError
    from code.systems.openai_compat import OpenAICompatSystem, sha256_text
    from code.systems.retriever_cache import RetrieverCache

    cfg = load_config(REPO_ROOT / config_path)
    run_dir = REPO_ROOT / "results" / "runs" / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    # подвыборка и промежуточный эталон
    sub_cfg = cfg["subset"]
    subset_file = REPO_ROOT / (subset_path or sub_cfg["path"])
    if not subset_file.exists():
        rows = build_subset(REPO_ROOT / sub_cfg["assignments"], sub_cfg["n_answerable"], sub_cfg["n_unanswerable"],
                            cfg["seed"])
        write_jsonl(subset_file, rows)
        log(f"подвыборка построена: {subset_file.relative_to(REPO_ROOT)} ({len(rows)} позиций)")
    subset = read_jsonl(subset_file)
    if limit:
        by_role: dict[str, list[dict]] = {}
        for item in subset:
            by_role.setdefault(item["role"], []).append(item)
        subset = [it for items in by_role.values() for it in items[:limit]]
    write_jsonl(run_dir / "subset.jsonl", subset)
    reference_file = run_dir / "reference_interim.jsonl"
    if not reference_file.exists() and (REPO_ROOT / sub_cfg["assignments"]).exists():
        write_jsonl(reference_file, build_interim_reference(subset, REPO_ROOT / sub_cfg["assignments"]))

    prompts_path = REPO_ROOT / cfg["generation"]["prompts"]
    prompts = yaml.safe_load(prompts_path.read_text(encoding="utf-8"))
    models = list(models or cfg["models"])
    modes = list(modes or cfg["modes"].keys())
    concurrency = int(concurrency or cfg["provider"].get("concurrency", 4))

    snapshot = snapshot_models(cfg["provider"]["base_url"], cfg["provider"]["api_key"])
    missing = [m for m in models if m not in snapshot["ids"]]
    if missing:
        raise UnknownModelError(f"нет у провайдера: {', '.join(missing)}; доступны: {', '.join(snapshot['ids'])}")

    cache = RetrieverCache([REPO_ROOT / p for p in cfg["modes"]["with_retrieval"]["retriever_cache"]]) \
        if "with_retrieval" in modes else None
    if cache is not None:
        cov = cache.coverage(it["position_id"] for it in subset)
        if cov < 1:
            raise RuntimeError(f"кэш ретривера покрывает {cov:.0%} подвыборки")

    systems = {(m, mode): OpenAICompatSystem(system_config(cfg, m, mode, prompts), cache if mode == "with_retrieval" else None)
               for m in models for mode in modes}
    meta_path = run_dir / "meta.json"
    old_meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    meta = {
        "run_id": run_id,
        "kind": "subset_open_systems",
        "system": [public_passport(s.config) | {"kind": s.kind} for s in systems.values()],
        "git_sha": git_sha(),
        "models_snapshot": snapshot,
        "golden_set": None,
        "subset": {"path": str(subset_file.relative_to(REPO_ROOT)), "sha256": file_sha256(subset_file),
                   "n": len(subset), "limit": limit,
                   "n_by_role": {r: sum(1 for it in subset if it["role"] == r) for r in ("answerable", "unanswerable")},
                   "selection": {k: sub_cfg[k] for k in ("n_answerable", "n_unanswerable")} | {"seed": cfg["seed"]}},
        "reference_interim": {"path": str(reference_file.relative_to(REPO_ROOT)),
                              "sha256": file_sha256(reference_file)} if reference_file.exists() else None,
        "config": {"path": config_path, "sha256": file_sha256(REPO_ROOT / config_path),
                   "generation": cfg["generation"], "models": models, "modes": modes, "concurrency": concurrency},
        "prompts": {"path": str(prompts_path.relative_to(REPO_ROOT)), "sha256": file_sha256(prompts_path),
                    "versions": {cfg["modes"][m]["prompt_version"]: sha256_text(json.dumps(
                        prompts[cfg["modes"][m]["prompt_version"]], ensure_ascii=False, sort_keys=True)) for m in modes}},
        "retriever_cache": [{"path": p, "sha256": file_sha256(REPO_ROOT / p)}
                            for p in cfg["modes"]["with_retrieval"]["retriever_cache"]] if cache else None,
        "date": _now(),
        "started_at": old_meta.get("started_at") or _now(),
        "resumed_at": _now() if old_meta else None,
        "packages": _packages(),
        "argv": sys.argv,
        "status": "running",
        "models_reported": old_meta.get("models_reported", {}),
        "per_model": old_meta.get("per_model", {}),
    }
    write_meta(run_dir, meta)

    gen_path = run_dir / "generations.jsonl"
    err_path = run_dir / "errors.jsonl"
    done = load_done(gen_path)
    lock = threading.Lock()

    def one(system, mode, item):
        out = system.answer(item["question_ru"], item["position_id"])
        rec = _record(item, system, mode, out)
        with lock:
            with gen_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        return rec

    def fail(system, item, exc):
        with lock:
            with err_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps({"position_id": item["position_id"], "system_id": system.system_id,
                                     "error": f"{type(exc).__name__}: {exc}", "at": _now()}, ensure_ascii=False) + "\n")

    try:
        for model_id in models:
            tasks = [(systems[(model_id, mode)], mode, item) for item in subset for mode in modes
                     if (item["position_id"], systems[(model_id, mode)].system_id) not in done]
            if not tasks:
                log(f"{model_id}: всё уже сделано")
                continue
            log(f"{model_id}: {len(tasks)} генераций, параллельно {concurrency}")
            started = time.time()
            records, failed = [], []
            with ThreadPoolExecutor(max_workers=concurrency) as pool:
                futures = {pool.submit(one, *t): t for t in tasks}
                for fut in as_completed(futures):
                    system, mode, item = futures[fut]
                    try:
                        rec = fut.result()
                    except UnknownModelError:
                        pool.shutdown(wait=False, cancel_futures=True)
                        raise
                    except Exception as exc:  # noqa: BLE001 — сеть/провайдер: повтор по одному ниже
                        failed.append(futures[fut])
                        fail(system, item, exc)
                        log(f"  ошибка {system.system_id} {item['position_id']}: {type(exc).__name__}: {exc}")
                        continue
                    records.append(rec)
                    if len(records) % 10 == 0 or len(records) == len(tasks):
                        log(f"  {model_id}: {len(records)}/{len(tasks)} за {time.time() - started:.0f} с")
            for system, mode, item in failed:
                try:
                    records.append(one(system, mode, item))
                    log(f"  повтор успешен: {system.system_id} {item['position_id']}")
                except UnknownModelError:
                    raise
                except Exception as exc:  # noqa: BLE001
                    fail(system, item, exc)
                    log(f"  повтор не удался: {system.system_id} {item['position_id']}: {exc}")
            lat = [r["latency_s"] for r in records if r["latency_s"] is not None]
            meta["models_reported"][model_id] = sorted({r["model_reported"] for r in records}
                                                       | set(meta["models_reported"].get(model_id, [])))
            meta["per_model"][model_id] = {
                "n_new": len(records), "n_failed": len(tasks) - len(records), "wall_s": round(time.time() - started, 1),
                "latency_median_s": round(statistics.median(lat), 2) if lat else None,
                "n_empty_answer": sum(1 for r in records if not (r["answer_text"] or "").strip()),
                "n_finish_length": sum(1 for r in records if r["finish_reason"] == "length"),
            }
            write_meta(run_dir, meta)
            log(f"{model_id}: готово за {time.time() - started:.0f} с; {meta['per_model'][model_id]}")
    except UnknownModelError as exc:
        meta["status"] = "aborted"
        meta["abort_reason"] = str(exc)
        meta["finished_at"] = _now()
        write_meta(run_dir, meta)
        log(f"ПРЕРВАНО: {exc}")
        raise
    meta["status"] = "completed"
    meta["finished_at"] = _now()
    write_meta(run_dir, meta)
    log(f"прогон {run_id} завершён: {run_dir.relative_to(REPO_ROOT)}")
    return run_dir


# ------------------------------------------------------------------ полный прогон (ADR-033a)

FULL_MODE_PREFIX = {"closed_book": "f_0", "with_retrieval": "f_rho", "oracle": "f_star"}
MODE_RETRIEVER = {"closed_book": "none", "with_retrieval": "cached_prod", "oracle": "oracle"}
SUMI_BLOCK = "sumi"
FAILURE_KINDS: tuple[str, ...] = ("length_no_answer", "empty", "format_error", "backend_error", "llm_fallback",
                                  "empty_query", "timeout")
BEHAVIOUR_FAILURES: tuple[str, ...] = ("length_no_answer", "empty", "format_error")
"""Сбои поведения модели: повтор при temperature 0 даёт тот же ответ, в счётчик ошибок запроса не входят."""
RETRYABLE_FAILURES: tuple[str, ...] = ("timeout", "backend_error", "llm_fallback", "empty_query")
"""Сбои инфраструктуры: ``--retry-failed`` повторяет такие записи."""
OPENAI_GEN_KEYS: tuple[str, ...] = (
    "kind", "system_id", "model_id", "mode", "retriever", "prompt_version", "temperature", "seed", "max_tokens",
    "stop", "extra_body", "merge_system", "role_glue_guard", "k", "doc_max_chars", "prompt_sha256", "cache_sha256",
)
PROD_GEN_KEYS: tuple[str, ...] = (
    "kind", "system_id", "endpoint", "deep_search", "k", "m", "treshold", "num_docs", "tokens", "temp", "model",
    "expected_model", "expected_default", "prompt_version", "system_prompt_sha256",
)
PASSPORT_EXCLUDE = frozenset({"api_key", "base_url", "prompt", "system_prompt"})
REQUEST_ERROR_MODULES = frozenset({"openai", "httpx", "httpcore", "requests", "urllib3"})


class RunRefused(RuntimeError):
    """Запуск отклонён до генерации: грязное дерево git, смена параметров генерации, занятый каталог прогона."""


class SumiDefaultModelError(RuntimeError):
    """Модель по умолчанию бэкенда Sumi не та, что закреплена, или сменилась за блок — прогон останавливается."""


def canonical_json(obj: Any) -> str:
    """Канонический JSON: ключи по алфавиту, без пробелов, UTF-8."""
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def canonical_sha256(obj: Any) -> str:
    return hashlib.sha256(canonical_json(obj).encode("utf-8")).hexdigest()


def _file_sha256(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _rel(path: str | Path) -> str:
    """Путь относительно корня репозитория (вне его — как есть)."""
    path = Path(path)
    try:
        return str(path.resolve().relative_to(REPO_ROOT))
    except ValueError:
        return str(path)


def _read_jsonl(path: str | Path) -> list[dict]:
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def load_registry(path: str | Path = "code/configs/models.yaml") -> dict[str, dict]:
    """Реестр моделей ``code/configs/models.yaml``: ``id`` → запись (поля — в шапке файла)."""
    import yaml

    path = Path(path)
    if not path.is_absolute():
        path = REPO_ROOT / path
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    out: dict[str, dict] = {}
    for entry in data.get("models") or []:
        if entry["id"] in out:
            raise ValueError(f"{path}: модель {entry['id']} описана дважды")
        out[entry["id"]] = entry
    return out


def git_state(repo_root: str | Path | None = None) -> dict:
    """``{"sha": HEAD, "dirty": [строки git status по отслеживаемым файлам]}`` (неотслеживаемые не считаются)."""
    root = str(repo_root or REPO_ROOT)
    try:
        sha = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True,
                             check=True).stdout.strip()
        status = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=root,
                                capture_output=True, text=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError):
        return {"sha": "unknown", "dirty": []}
    return {"sha": sha, "dirty": [line.rstrip() for line in status.splitlines() if line.strip()]}


def props_snapshot(base_url: str | None, api_key: str | None, model_id: str, timeout: float = 30.0) -> dict:
    """Best-effort ``GET /upstream/<model_id>/props`` llama-swap после первого ответа блока (модель загружена):
    путь весов, сборка llama.cpp, число слотов, контекст слота, sha256 шаблона чата."""
    import httpx

    taken = _now()
    if not base_url:
        return {"taken_at": taken, "error": "нет base_url"}
    root = base_url.rstrip("/")
    root = root[:-3] if root.endswith("/v1") else root
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    try:
        resp = httpx.get(f"{root}/upstream/{model_id}/props", headers=headers, timeout=timeout)
        data = resp.json()
    except Exception as exc:  # noqa: BLE001 — служебный снимок не должен прерывать прогон
        return {"taken_at": taken, "error": f"{type(exc).__name__}: {exc}"}
    if not isinstance(data, dict):
        return {"taken_at": taken, "status_code": resp.status_code, "error": "ответ не объект JSON"}
    settings = data.get("default_generation_settings") or {}
    template = data.get("chat_template")
    return {"taken_at": taken, "status_code": resp.status_code, "model_path": data.get("model_path"),
            "build_info": data.get("build_info"), "total_slots": data.get("total_slots"),
            "n_ctx": settings.get("n_ctx") or data.get("n_ctx"),
            "chat_template_sha256": hashlib.sha256(template.encode("utf-8")).hexdigest() if template else None}


def _as(cast: Callable[[Any], Any], value: Any) -> Any:
    """Число в каноническом типе (``None`` остаётся ``None``): ``0`` и ``0.0`` дают один хеш."""
    return None if value is None else cast(value)


def gen_params(config: dict) -> dict:
    """Параметры, влияющие на ответ системы (по ним — ``gen_params_sha256``; см. докстринг модуля). Числа приводятся
    к тому типу, в котором уходят в запрос, поэтому запись ``temp: 0`` или ``0.0`` в YAML хеш не меняет."""
    kind = config.get("kind")
    if kind == "openai_compat":
        p = {k: config.get(k) for k in OPENAI_GEN_KEYS}
        p["temperature"] = float(p["temperature"] or 0.0)
        p["seed"] = int(p["seed"])
        p["max_tokens"] = int(p["max_tokens"])
        p["k"] = _as(int, p["k"])
        p["doc_max_chars"] = _as(int, p["doc_max_chars"])
        p["merge_system"] = bool(p["merge_system"])
        p["role_glue_guard"] = bool(p["role_glue_guard"])
        p["stop"] = list(p["stop"]) if p["stop"] else None
        p["extra_body"] = p["extra_body"] or None
        return p
    if kind == "prod_api":
        p = {k: config.get(k) for k in PROD_GEN_KEYS}
        for key in ("k", "m", "num_docs", "tokens"):
            p[key] = _as(int, p[key])
        for key in ("treshold", "temp"):
            p[key] = _as(float, p[key])
        p["deep_search"] = bool(p["deep_search"])
        return p
    if kind == "manual":
        return {"kind": kind, "system_id": config.get("system_id"), "model": config.get("model_id"),
                "prompt_version": config.get("prompt_version")}
    raise ValueError(f"неизвестный kind системы: {kind!r}")


def gen_params_sha256(config: dict) -> str:
    return canonical_sha256(gen_params(config))


def full_system_config(cfg: dict, entry: dict, mode: str, prompts: dict,
                       cache_sha256: dict[str, list[str]] | None = None) -> dict:
    r"""Конфигурация $f_0^{(\ell)}$ / $f_\rho^{(\ell)}$ / $f_\star^{(\ell)}$ полного прогона: параметры прогона и
    ``overrides`` модели из реестра."""
    from code.systems.openai_compat import sha256_text

    mode_cfg = cfg["modes"][mode]
    gen = cfg["generation"]
    prov = cfg["provider"]
    ov = entry.get("overrides") or {}
    version = mode_cfg["prompt_version"]
    config = {
        "system_id": f"{FULL_MODE_PREFIX[mode]}__{model_slug(entry['id'])}",
        "kind": "openai_compat",
        "mode": mode,
        "retriever": MODE_RETRIEVER[mode],
        "model_id": entry["id"],
        "display": entry.get("display") or entry["id"],
        "family": entry.get("family"),
        "backbone": entry.get("backbone"),
        "quantization": entry.get("quantization"),
        "thinking": entry.get("thinking"),
        "path_regex": entry.get("path_regex"),
        "base_url": prov.get("base_url"),
        "api_key": prov.get("api_key"),
        "timeout_s": ov.get("timeout_s", prov.get("timeout_s", 240)),
        "max_retries": prov.get("max_retries", 3),
        "timeout_retries": prov.get("timeout_retries", 1),
        "concurrency": int(ov.get("concurrency", prov.get("concurrency", 4))),
        "temperature": gen["temperature"],
        "seed": gen["seed"],
        "max_tokens": ov.get("max_tokens", gen.get("max_tokens", 1024)),
        "stop": ov.get("stop"),
        "extra_body": ov.get("extra_body"),
        "merge_system": bool(ov.get("merge_system", False)),
        "role_glue_guard": bool(ov.get("role_glue_guard", False)),
        "prompt_version": version,
        "prompt": prompts[version],
        "prompt_sha256": sha256_text(json.dumps(prompts[version], ensure_ascii=False, sort_keys=True)),
        "abstention_instruction": True,
        "fail_fast_on_unknown_model": True,
    }
    if mode != "closed_book":
        config.update({"k": mode_cfg.get("k", 5), "doc_max_chars": mode_cfg.get("doc_max_chars", 1500),
                       "citation_format": "bracket_webpage_id", "retriever_cache": list(mode_cfg["retriever_cache"]),
                       "cache_sha256": list((cache_sha256 or {}).get(mode) or [])})
    return config


def sumi_system_configs(cfg: dict) -> list[dict]:
    """Конфигурации ``ProdApiSystem`` для систем блока ``sumi`` ``run_full.yaml`` (плоские ключи запроса).

    Основной вид — ``sumi.config``: файл систем Sumi (``code/configs/systems/sumi.yaml``, его же читает зонд
    ``code.eval.probe_sumi``), ``sumi.systems`` — какие системы файла и в каком порядке; так у прогона и зонда
    один источник параметров. Встроенный вид (``sumi.request`` и ``sumi.systems`` со словарями) оставлен для
    тестовых конфигураций.
    """
    s = cfg["sumi"]
    if s.get("config"):
        from code.systems.prod_api import load_sumi_configs

        configs = load_sumi_configs(s["config"], s.get("overrides"))
        ids = [str(i) for i in (s.get("systems") or configs)]
        unknown = [i for i in ids if i not in configs]
        if unknown:
            raise ValueError(f"нет систем {', '.join(unknown)} в {s['config']}; есть: {', '.join(configs)}")
        out = []
        for system_id in ids:
            c = dict(configs[system_id])
            c.setdefault("kind", "prod_api")
            c.setdefault("family", "Sumi")
            c.setdefault("display", system_id)
            c.setdefault("mode", "web" if c.get("deep_search") else "corpus")
            c.setdefault("fail_fast_on_unknown_model", True)
            c["concurrency"] = int(c.get("concurrency") or 2)
            out.append(c)
        return out
    request = dict(s.get("request") or {})
    model = request.get("model")
    common = {
        "kind": "prod_api",
        "base_url": s["base_url"],
        **request,
        "expected_model": s.get("expected_model", model),
        "expected_default": s.get("expected_default", model),
        "system_prompt_path": s["system_prompt_path"],
        "prompt_version": s.get("prompt_version"),
        "timeout_s": s.get("timeout_s", 600),
        "concurrency": int(s.get("concurrency", 2)),
        "family": s.get("family", "Sumi"),
        "fail_fast_on_unknown_model": True,
    }
    for key in ("endpoint", "models_endpoint"):
        if s.get(key):
            common[key] = s[key]
    out = []
    for item in s["systems"]:
        out.append(common | {"system_id": item["system_id"], "deep_search": bool(item["deep_search"]),
                             "display": item.get("display", item["system_id"]),
                             "mode": item.get("mode", "web" if item["deep_search"] else "corpus")})
    return out


def select_positions(positions: Iterable[dict], split: str = "all", only_gh: bool = False,
                     limit: int | None = None) -> list[dict]:
    """Позиции в порядке ``order``: фильтр разбиения (``all`` | ``test`` | ``dev``), только $G_h$, первые ``limit``
    позиций каждой роли."""
    rows = sorted(positions, key=lambda r: r["order"])
    if split not in ("all", "test", "dev"):
        raise ValueError(f"split должен быть all, test или dev, а не {split!r}")
    if split != "all":
        rows = [r for r in rows if r["split"] == split]
    if only_gh:
        rows = [r for r in rows if r.get("gh")]
    if limit:
        seen: Counter = Counter()
        kept = []
        for r in rows:
            if seen[r["role"]] < limit:
                kept.append(r)
                seen[r["role"]] += 1
        rows = kept
    return rows


def _is_request_error(exc: BaseException) -> bool:
    """Сбой запроса (сеть, провайдер, бэкенд), после которого пишется запись-сбой; прочее — ошибка кода."""
    from code.systems.base import RetryableSystemError

    if isinstance(exc, (RetryableSystemError, TimeoutError, ConnectionError, OSError)):
        return True
    return type(exc).__module__.split(".")[0] in REQUEST_ERROR_MODULES


def _failure_kind(exc: BaseException) -> str:
    """Класс сбоя по исключению: статус записи ``RetryableSystemError``, ``timeout`` или ``backend_error``."""
    record = getattr(exc, "record", None) or {}
    kind = record.get("failure") or record.get("status")
    if kind in FAILURE_KINDS:
        return kind
    if isinstance(exc, TimeoutError) or "Timeout" in type(exc).__name__:
        return "timeout"
    return "backend_error"


def _reasoned(raw: dict) -> bool:
    """В ответе было рассуждение: поле ``reasoning_content``, блок ``<think>…</think>`` или блок мысли Gemma."""
    content = raw.get("content") or ""
    return bool(str(raw.get("reasoning_content") or "").strip()) or "</think>" in content \
        or "<|channel>thought" in content


BREAKER_DEFAULT: tuple[str, ...] = ("length_no_answer", "truncated", "format_error", "role_glue")
"""Признаки неисправного сервера для автомата прерывания (ADR-033a, п. 4): обрыв по ``max_tokens`` без ответа и с
ответом, служебные теги каналов и склеенные реплики (в том числе отсечённые защитой GigaChat-20B)."""


def breaker_events(rec: dict) -> tuple[str, ...]:
    """Признаки записи для автомата сверх класса сбоя: ``truncated`` — ответ есть, но генерация оборвана по
    ``max_tokens``; ``role_glue`` — хвост со склеенными репликами отсечён (``openai_compat.classify_output``)."""
    raw = rec.get("raw") or {}
    return tuple(name for name, flag in (("truncated", raw.get("truncated")), ("role_glue", raw.get("role_glue_cut")))
                 if flag)


class CircuitBreaker:
    r"""Автомат прерывания блока (ADR-033a, п. 4).

    Срабатывает, если среди первых ``window`` ответов блока ответов хотя бы с одним признаком из ``failures``
    (класс сбоя записи или признак ``breaker_events``) больше $\lfloor \mathrm{max\_rate} \cdot \mathrm{window}
    \rfloor$ (по умолчанию больше 4 из 40; проверяется по мере поступления), или после ``max_consecutive_errors``
    ошибок запроса подряд. ``kind``: ``failures`` | ``request_errors``.
    """

    def __init__(self, window: int = 40, max_rate: float = 0.10, failures: Iterable[str] = BREAKER_DEFAULT,
                 max_consecutive_errors: int = 5, enabled: bool = True) -> None:
        self.window = int(window)
        self.limit = math.floor(float(max_rate) * self.window + 1e-9)
        self.failures = frozenset(failures)
        self.max_errors = int(max_consecutive_errors)
        self.enabled = enabled
        self.n_seen = self.n_bad = self.consecutive = 0
        self.counts: Counter = Counter()
        self.kind: str | None = None
        self.reason: str | None = None

    def record(self, failure: str | None, events: Iterable[str] = ()) -> None:
        """Ответ получен (в том числе сбой поведения модели); ``events`` — признаки ``breaker_events``."""
        self.consecutive = 0
        if self.n_seen >= self.window:
            return
        self.n_seen += 1
        hits = ({failure} | set(events)) & self.failures
        if hits:
            self.n_bad += 1
            self.counts.update(hits)
            if self.enabled and self.reason is None and self.n_bad > self.limit:
                self.kind = "failures"
                found = ", ".join(f"{name}: {n}" for name, n in sorted(self.counts.items()))
                self.reason = (f"{self.n_bad} из первых {self.n_seen} ответов обрезаны или испорчены ({found}; "
                               f"допустимо не больше {self.limit} из {self.window})")

    def error(self) -> None:
        """Ошибка запроса (ответа нет)."""
        self.consecutive += 1
        if self.enabled and self.reason is None and self.consecutive >= self.max_errors:
            self.kind = "request_errors"
            self.reason = f"{self.consecutive} ошибок запроса подряд"

    @property
    def tripped(self) -> bool:
        return self.reason is not None


class RunLock:
    """Каталог прогона занят одним процессом: ``.run.lock`` с pid; файл умершего процесса снимается."""

    def __init__(self, run_dir: Path) -> None:
        self.path = Path(run_dir) / ".run.lock"

    def __enter__(self) -> "RunLock":
        for _ in range(2):
            try:
                fd = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            except FileExistsError:
                try:
                    pid = int(self.path.read_text(encoding="utf-8").split()[0])
                except (OSError, ValueError, IndexError):
                    pid = None
                if pid is not None and _pid_alive(pid):
                    raise RunRefused(f"каталог прогона занят процессом {pid} ({self.path})") from None
                self.path.unlink(missing_ok=True)
                continue
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(f"{os.getpid()} {_now()}\n")
            return self
        raise RunRefused(f"не удалось занять каталог прогона ({self.path})")

    def __exit__(self, *exc) -> None:
        self.path.unlink(missing_ok=True)


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False
    return True


class RunStore:
    """Файлы каталога прогона: ``generations.jsonl`` (единственный писатель — главный поток), ``errors.jsonl``,
    ``quarantine.jsonl`` (перенесённые записи с причиной) и ``meta.json``."""

    def __init__(self, run_dir: Path) -> None:
        self.run_dir = Path(run_dir)
        self.gen_path = self.run_dir / "generations.jsonl"
        self.err_path = self.run_dir / "errors.jsonl"
        self.quarantine_path = self.run_dir / "quarantine.jsonl"
        self.meta_path = self.run_dir / "meta.json"

    def records(self) -> list[dict]:
        return _read_jsonl(self.gen_path) if self.gen_path.exists() else []

    def repair(self, invocation_id: str | None = None) -> dict | None:
        """Оборванная последняя строка ``generations.jsonl`` (процесс убит во время записи): целая запись без
        перевода строки дописывается переводом строки, обрывок переносится в ``quarantine.jsonl``
        (``reason: truncated_line``) и отрезается — иначе файл не читается и следующая запись склеится с ним."""
        if not self.gen_path.exists():
            return None
        data = self.gen_path.read_bytes()
        if not data or data.endswith(b"\n"):
            return None
        start = data.rfind(b"\n") + 1
        tail = data[start:]
        try:
            json.loads(tail.decode("utf-8"))
        except (UnicodeDecodeError, ValueError):
            row = {"quarantined_at": _now(), "reason": "truncated_line", "by_invocation": invocation_id,
                   "raw_line": tail.decode("utf-8", errors="replace")}
            self._append(self.quarantine_path, row)
            with self.gen_path.open("r+b") as fh:
                fh.truncate(start)
            return row
        with self.gen_path.open("ab") as fh:
            fh.write(b"\n")
        return None

    def _append(self, path: Path, row: dict) -> None:
        with path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            fh.flush()

    def append(self, rec: dict) -> None:
        self._append(self.gen_path, rec)

    def error(self, row: dict) -> None:
        self._append(self.err_path, row | {"at": _now()})

    def quarantine(self, predicate: Callable[[dict], bool], reason: str, invocation_id: str) -> list[dict]:
        """Переносит записи, для которых ``predicate`` истинен, из ``generations.jsonl`` в ``quarantine.jsonl``."""
        if not self.gen_path.exists():
            return []
        keep, moved = [], []
        for line in self.gen_path.read_text(encoding="utf-8").splitlines(keepends=True):
            if not line.strip():
                continue
            rec = json.loads(line)
            if predicate(rec):
                moved.append(rec)
            else:
                keep.append(line if line.endswith("\n") else line + "\n")
        if not moved:
            return []
        for rec in moved:
            self._append(self.quarantine_path, {"quarantined_at": _now(), "reason": reason,
                                                "by_invocation": invocation_id, "record": rec})
        tmp = self.gen_path.with_name(self.gen_path.name + ".tmp")
        tmp.write_text("".join(keep), encoding="utf-8")
        tmp.replace(self.gen_path)
        return moved

    def load_meta(self) -> dict:
        return json.loads(self.meta_path.read_text(encoding="utf-8")) if self.meta_path.exists() else {}

    def write_meta(self, meta: dict) -> None:
        meta["updated_at"] = _now()
        write_meta(self.run_dir, meta)


@dataclass
class RunDeps:
    """Внешние зависимости полного прогона; ``None`` — настоящая реализация (тесты подставляют заглушки)."""

    snapshot_models: Callable[[str | None, str | None], dict] | None = None
    git_state: Callable[[], dict] | None = None
    openai_factory: Callable[[dict, Any], Any] | None = None
    prod_factory: Callable[[dict], Any] | None = None
    props_snapshot: Callable[[str | None, str | None, str], dict] | None = None
    guard_factory: Callable[..., Any] | None = None


@dataclass
class _Task:
    system: Any
    mode: str
    item: dict
    gen_sha: str


def _passport(system) -> dict:
    """Паспорт системы для ``meta.systems``: без ключа API, адреса провайдера и текстов промптов."""
    if getattr(system, "kind", None) == "prod_api" and hasattr(system, "describe"):
        passport = dict(system.describe())
    else:
        passport = {k: v for k, v in system.config.items() if k not in PASSPORT_EXCLUDE}
    return {k: v for k, v in passport.items() if k not in PASSPORT_EXCLUDE}


def _system_model_id(system) -> str | None:
    return getattr(system, "model_id", None) or system.config.get("model_id") or system.config.get("model")


def _system_mode(system, mode: str | None) -> str | None:
    return mode if mode is not None else system.config.get("mode")


class FullRun:
    """Полный прогон (см. докстринг модуля); ``run()`` возвращает каталог прогона."""

    def __init__(self, cfg: dict, config_path: str, run_id: str, *, models: Sequence[str] | None = None,
                 modes: Sequence[str] | None = None, split: str | None = None, only_gh: bool = False,
                 limit: int | None = None, concurrency: int | None = None, systems: Sequence[str] | None = None,
                 allow_dirty: bool = False, retry_failed: bool = False, circuit_breaker: bool = True,
                 runs_dir: str | Path | None = None, deps: RunDeps | None = None) -> None:
        self.cfg = cfg
        self.config_path = config_path
        self.run_id = run_id
        self.models_arg = list(models) if models else None
        self.modes_arg = list(modes) if modes else None
        self.split_arg = split
        self.only_gh = only_gh
        self.limit = limit
        self.concurrency_cap = int(concurrency) if concurrency else None
        self.system_patterns = list(systems) if systems else None
        self.allow_dirty = allow_dirty
        self.retry_failed = retry_failed
        self.circuit_breaker = circuit_breaker
        self.runs_dir = Path(runs_dir) if runs_dir else REPO_ROOT / "results" / "runs"
        self.deps = deps or RunDeps()
        self.run_dir = self.runs_dir / run_id
        self.store = RunStore(self.run_dir)
        self.meta: dict = {}
        self.inv: dict = {}
        self.done: set[tuple[str, str]] = set()
        self._acc: dict[int, dict] = {}  # накопители блоков (задержки, модели ответа) вне meta.json
        self._last_own: tuple[str, float] | None = None  # модель нашего последнего блока с ответами и время конца

    # ------------------------------------------------------------------ подготовка

    def _path(self, value: str | Path) -> Path:
        return REPO_ROOT / value

    def _blocks(self) -> list[str]:
        config_models = list(self.cfg.get("models") or [])
        blocks = self.models_arg or config_models
        unknown = [b for b in blocks if b != SUMI_BLOCK and b not in config_models]
        if unknown:
            raise ValueError(f"моделей нет в {self.config_path}: {', '.join(unknown)}")
        if SUMI_BLOCK in blocks and not self.cfg.get("sumi"):
            raise ValueError(f"в {self.config_path} нет раздела sumi")
        if len(set(blocks)) != len(blocks):
            raise ValueError("модель указана дважды")
        return blocks

    def _modes(self) -> list[str]:
        modes = self.modes_arg or list(self.cfg.get("default_modes") or ["closed_book", "with_retrieval"])
        bad = [m for m in modes if m not in FULL_MODE_PREFIX or m not in self.cfg["modes"]]
        if bad:
            raise ValueError(f"неизвестные режимы: {', '.join(bad)}")
        return [m for m in FULL_MODE_PREFIX if m in modes]

    def _selected(self, system_id: str) -> bool:
        return not self.system_patterns or any(fnmatch.fnmatchcase(system_id, p) for p in self.system_patterns)

    def _limit_concurrency(self, value: int) -> int:
        value = max(1, int(value))
        return min(value, self.concurrency_cap) if self.concurrency_cap else value

    def _prepare(self) -> None:
        import yaml

        from code.systems.retriever_cache import RetrieverCache

        cfg = self.cfg
        self.blocks = self._blocks()
        self.modes = self._modes()
        self.registry_path = self._path(cfg.get("registry", "code/configs/models.yaml"))
        self.registry = load_registry(self.registry_path)
        open_models = [b for b in self.blocks if b != SUMI_BLOCK]
        for model_id in open_models:
            entry = self.registry.get(model_id)
            if entry is None:
                raise ValueError(f"модели {model_id} нет в реестре {_rel(self.registry_path)}")
            if entry.get("status") == "judge":
                raise ValueError(f"{model_id} — судья (status: judge), в прогон систем не входит")

        self.positions_path = self._path(cfg["positions"])
        self.positions = _read_jsonl(self.positions_path)
        need = {"position_id", "role", "question_ru", "split", "order", "gh"}
        for row in self.positions:
            if not need <= row.keys():
                raise ValueError(f"{_rel(self.positions_path)}: в строке {row.get('position_id')} нет "
                                 f"{', '.join(sorted(need - row.keys()))}")
        self.open_split = self.split_arg or cfg.get("split", "all")
        self.open_items = select_positions(self.positions, self.open_split, self.only_gh, self.limit)
        sumi_cfg = cfg.get("sumi") or {}
        self.sumi_split = self.split_arg or sumi_cfg.get("split", self.open_split)
        self.sumi_items = select_positions(self.positions, self.sumi_split, self.only_gh, self.limit)

        self.prompts_path = self._path(cfg["generation"]["prompts"])
        self.prompts = yaml.safe_load(self.prompts_path.read_text(encoding="utf-8"))
        self.caches: dict[str, RetrieverCache] = {}
        self.cache_files: dict[str, list[dict]] = {}
        self.mode_items: dict[str, set[str]] = {"closed_book": {it["position_id"] for it in self.open_items}}
        cache_sha: dict[str, list[str]] = {}
        for mode in self.modes:
            if mode == "closed_book" or not open_models:
                continue
            mode_cfg = cfg["modes"][mode]
            paths = [self._path(p) for p in mode_cfg["retriever_cache"]]
            missing = [_rel(p) for p in paths if not p.exists()]
            if missing:
                raise FileNotFoundError(f"режим {mode}: нет файла кэша {', '.join(missing)}")
            cache = RetrieverCache(paths)
            self.caches[mode] = cache
            self.cache_files[mode] = [{"path": _rel(p), "sha256": _file_sha256(p)} for p in paths]
            cache_sha[mode] = [f["sha256"] for f in self.cache_files[mode]]
            roles = set(mode_cfg.get("roles") or ("answerable", "unanswerable"))
            pids = [it["position_id"] for it in self.open_items if it["role"] in roles]
            covered = [p for p in pids if cache.get(p)]
            if mode_cfg.get("require_full_coverage", True) and len(covered) < len(pids):
                raise RuntimeError(f"режим {mode}: кэш покрывает {len(covered)} из {len(pids)} позиций "
                                   f"({', '.join(sorted(set(pids) - set(covered))[:5])} …)")
            self.mode_items[mode] = set(covered)
        self.cache_sha = cache_sha

        # системы
        factory = self.deps.openai_factory or self._default_openai_factory
        self.open_systems: dict[str, list[tuple[str, Any]]] = {}
        for model_id in open_models:
            entry = self.registry[model_id]
            items = []
            for mode in self.modes:
                if mode == "oracle" and model_id not in (cfg["modes"]["oracle"].get("models") or []):
                    continue
                config = full_system_config(cfg, entry, mode, self.prompts, cache_sha)
                if not self._selected(config["system_id"]):
                    continue
                items.append((mode, factory(config, self.caches.get(mode))))
            self.open_systems[model_id] = items
        self.sumi_systems: list[Any] = []
        if SUMI_BLOCK in self.blocks:
            make = self.deps.prod_factory or self._default_prod_factory
            self.sumi_systems = [make(c) for c in sumi_system_configs(cfg) if self._selected(c["system_id"])]
        self.gen_sha: dict[str, str] = {}
        for system in [s for items in self.open_systems.values() for _, s in items] + self.sumi_systems:
            self.gen_sha[system.system_id] = gen_params_sha256(dict(system.config) | {"kind": system.kind})

    @staticmethod
    def _default_openai_factory(config: dict, cache) -> Any:
        from code.systems.openai_compat import OpenAICompatSystem

        return OpenAICompatSystem(config, cache)

    @staticmethod
    def _default_prod_factory(config: dict) -> Any:
        from code.systems.prod_api import ProdApiSystem

        return ProdApiSystem(config)

    def _check_resume(self, records: list[dict]) -> None:
        by_system: dict[str, set] = {}
        for rec in records:
            by_system.setdefault(rec["system_id"], set()).add(rec.get("gen_params_sha256"))
        conflicts = {sid: sorted(str(h) for h in hashes - {self.gen_sha[sid]})
                     for sid, hashes in by_system.items() if sid in self.gen_sha and hashes - {self.gen_sha[sid]}}
        if conflicts:
            lines = "; ".join(f"{sid}: записано {', '.join(h[:12] for h in hs)}, сейчас {self.gen_sha[sid][:12]}"
                              for sid, hs in sorted(conflicts.items()))
            raise RunRefused("параметры генерации изменились по сравнению с записанными парами — продолжать этот "
                             f"прогон нельзя (новый --run-id или вернуть параметры): {lines}")

    def _init_meta(self, git: dict) -> None:
        from code.eval.subset import write_jsonl

        meta = self.store.load_meta()
        positions_sha = _file_sha256(self.positions_path)
        golden_path = self._path((self.cfg.get("reference") or {}).get("golden_set",
                                                                       "data/golden_set/v1.0/golden_set.jsonl"))
        golden = {"path": _rel(golden_path), "sha256": _file_sha256(golden_path) if golden_path.exists() else None}
        if meta:
            if meta.get("kind") != "full_run":
                raise RunRefused(f"{self.run_dir} — каталог другого прогона ({meta.get('kind')})")
            old = (meta.get("positions") or {}).get("sha256")
            if old and old != positions_sha:
                raise RunRefused(f"файл позиций изменился ({old[:12]} → {positions_sha[:12]}): новый --run-id")
            old = (meta.get("golden_set") or {}).get("sha256")
            if old and golden["sha256"] and old != golden["sha256"]:
                raise RunRefused("Golden Set изменился с начала прогона: новый --run-id")
        else:
            meta = {"run_id": self.run_id, "kind": "full_run", "created_at": _now(), "started_at": _now(),
                    "invocations": [], "systems": {}, "expected": {}, "models_reported": {}}
        meta.setdefault("started_at", meta.get("created_at") or _now())
        meta["date"] = _now()
        subset_copy = self.run_dir / "subset.jsonl"
        if not subset_copy.exists():
            write_jsonl(subset_copy, sorted(self.positions, key=lambda r: r["order"]))
        meta.update({
            "positions": {"path": _rel(self.positions_path), "sha256": positions_sha, "n": len(self.positions),
                          "copy": "subset.jsonl"},
            "golden_set": golden,
            "config": {"path": self.config_path, "sha256": _file_sha256(self._path(self.config_path))},
            "registry": {"path": _rel(self.registry_path), "sha256": _file_sha256(self.registry_path)},
            "prompts": {"path": _rel(self.prompts_path), "sha256": _file_sha256(self.prompts_path),
                        "versions": {v: canonical_sha256(self.prompts[v]) for v in sorted(self.prompts)}},
            "git_sha": git["sha"] + ("-dirty" if git["dirty"] else ""),
            "status": "running",
        })
        meta.setdefault("retriever_cache", {}).update(self.cache_files)
        sumi_file = (self.cfg.get("sumi") or {}).get("config")
        if SUMI_BLOCK in self.blocks and sumi_file:
            path = self._path(sumi_file)
            meta["sumi_config"] = {"path": _rel(path), "sha256": _file_sha256(path)}
        meta.setdefault("invocations", [])
        meta.setdefault("systems", {})
        meta.setdefault("expected", {})
        meta.setdefault("models_reported", {})
        self.meta = meta
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        self.inv = {
            "invocation_id": f"{stamp}-{os.getpid()}",
            "kind": "generation",
            "started_at": _now(),
            "finished_at": None,
            "argv": list(sys.argv),
            "git_sha": git["sha"],
            "git_dirty": git["dirty"],
            "allow_dirty": self.allow_dirty,
            "config": meta["config"],
            "registry": meta["registry"],
            "sumi_config": meta.get("sumi_config") if SUMI_BLOCK in self.blocks else None,
            "prompts": {"path": meta["prompts"]["path"], "sha256": meta["prompts"]["sha256"]},
            "selection": {"blocks": self.blocks, "modes": self.modes, "split_open": self.open_split,
                          "split_sumi": self.sumi_split if SUMI_BLOCK in self.blocks else None,
                          "only_gh": self.only_gh, "limit": self.limit, "systems": self.system_patterns,
                          "n_positions_open": len(self.open_items),
                          "n_positions_sumi": len(self.sumi_items) if SUMI_BLOCK in self.blocks else None},
            "concurrency_cap": self.concurrency_cap,
            "retry_failed": self.retry_failed,
            "circuit_breaker": (self.cfg.get("circuit_breaker") or {}) | {"enabled": self.circuit_breaker},
            "server_guard": self.cfg.get("server_guard"),
            "packages": _packages(),
            "blocks": {},
            "status": "running",
        }
        meta["invocations"].append(self.inv)

    # ------------------------------------------------------------------ записи

    def _extra_fields(self, system, item: dict) -> dict:
        config = system.config
        return {"split": item.get("split"), "kind": system.kind, "family": config.get("family"),
                "display": config.get("display"), "gen_params_sha256": self.gen_sha[system.system_id],
                "invocation_id": self.inv["invocation_id"]}

    def full_record(self, task: _Task, out) -> dict:
        """Запись ``generations.jsonl`` по ответу системы (поля ``_record`` и поля полного прогона)."""
        system, item = task.system, task.item
        raw = dict(out.raw)
        failure = raw.get("failure")
        if failure is not None and failure not in FAILURE_KINDS:
            failure = "backend_error"
        answer_text = raw.get("answer_text") if "answer_text" in raw else out.answer
        rec = {
            "question_id": item["position_id"],
            "position_id": item["position_id"],
            "role": item["role"],
            "system_id": system.system_id,
            "model_id": _system_model_id(system),
            "mode": _system_mode(system, task.mode),
            "prompt_version": system.config.get("prompt_version"),
            "answer": None if failure else out.answer,
            "answer_text": answer_text,
            "abstained": failure is None and out.answer is None,
            "cited_ids": [] if failure else sorted(out.cited_ids),
            "retrieved_ids": list(out.retrieved_ids),
            "model_reported": out.model_reported,
            "latency_s": out.latency_s,
            "finish_reason": raw.get("finish_reason"),
            "usage": raw.get("usage"),
            "raw": raw,
            "created_at": _now(),
        } | self._extra_fields(system, item) | {"failure": failure}
        if system.kind == "prod_api" or "sumi" in raw:
            rec["sumi"] = raw.get("sumi")
        return rec

    def failure_record(self, task: _Task, failure: str, exc: BaseException) -> dict:
        """Запись-сбой после неудачного повтора: ответа нет, худшее значение каждой метрики."""
        system, item = task.system, task.item
        extra = dict(getattr(exc, "record", None) or {})
        raw = {"error": f"{type(exc).__name__}: {exc}", "failure": failure}
        if extra:
            raw["error_record"] = {k: v for k, v in extra.items() if k != "raw"}
            if isinstance(extra.get("raw"), dict):
                raw.update({k: v for k, v in extra["raw"].items() if k not in raw})
        rec = {
            "question_id": item["position_id"],
            "position_id": item["position_id"],
            "role": item["role"],
            "system_id": system.system_id,
            "model_id": _system_model_id(system),
            "mode": _system_mode(system, task.mode),
            "prompt_version": system.config.get("prompt_version"),
            "answer": None,
            "answer_text": extra.get("answer_text"),
            "abstained": False,
            "cited_ids": [],
            "retrieved_ids": list(extra.get("retrieved_ids") or []),
            "model_reported": extra.get("model_reported") or None,
            "latency_s": extra.get("latency_s"),
            "finish_reason": extra.get("finish_reason"),
            "usage": extra.get("usage"),
            "raw": raw,
            "created_at": _now(),
        } | self._extra_fields(system, item) | {"failure": failure}
        if system.kind == "prod_api" or extra.get("sumi") is not None:
            rec["sumi"] = extra.get("sumi")
        return rec

    def _write(self, rec: dict, block: dict) -> None:
        self.store.append(rec)
        self.done.add((rec["position_id"], rec["system_id"]))
        acc = self._acc[id(block)]
        block["n_new"] += 1
        if rec.get("failure"):
            block["failures"][rec["failure"]] = block["failures"].get(rec["failure"], 0) + 1
        if rec.get("finish_reason") == "length":
            block["n_finish_length"] += 1
        raw = rec.get("raw") or {}
        if raw.get("truncated"):
            block["n_truncated"] += 1
        if raw.get("role_glue_cut"):
            block["n_role_glue"] += 1
        if _reasoned(raw):
            block["n_reasoning"] += 1
        if rec.get("latency_s") is not None:
            acc["latencies"].append(rec["latency_s"])
        if rec.get("model_reported"):
            acc["reported"].add(rec["model_reported"])

    def _log_error(self, task: _Task, exc: BaseException, stage: str) -> None:
        row = {"position_id": task.item["position_id"], "system_id": task.system.system_id, "stage": stage,
               "invocation_id": self.inv["invocation_id"], "error": f"{type(exc).__name__}: {exc}",
               "failure": _failure_kind(exc) if _is_request_error(exc) else None}
        record = getattr(exc, "record", None)
        if record:
            row["record"] = {k: v for k, v in record.items() if k != "raw"}
        self.store.error(row)

    # ------------------------------------------------------------------ блоки

    def _new_block(self, block_id: str, kind: str, systems: list) -> dict:
        block = {"kind": kind, "systems": [s.system_id for s in systems], "status": "running", "abort_reason": None,
                 "started_at": _now(), "finished_at": None, "waited_s": 0.0, "pauses": 0, "n_tasks": 0, "n_new": 0,
                 "failures": {}, "n_errors": 0, "n_retried_ok": 0, "n_missing": 0, "n_quarantined": 0,
                 "n_finish_length": 0, "n_truncated": 0, "n_role_glue": 0, "n_reasoning": 0}
        self.inv["blocks"][block_id] = block
        self._acc[id(block)] = {"latencies": [], "reported": set(), "t0": time.time(),
                                "thinking": {s.config.get("thinking") for s in systems} - {None}}
        return block

    def _close_block(self, block_id: str, block: dict, model_key: str | None) -> None:
        acc = self._acc.pop(id(block))
        lat = acc["latencies"]
        reported = acc["reported"]
        block["wall_s"] = round(time.time() - acc["t0"], 1)
        block["latency_median_s"] = round(statistics.median(lat), 2) if lat else None
        block["models_reported"] = sorted(reported)
        block["finished_at"] = _now()
        if block["status"] == "running":
            block["status"] = "completed"
        if block.get("guard_model") and block.get("n_new"):
            self._last_own = (block["guard_model"], time.time())   # льгота на старт следующего блока (server_guard)
        if acc["thinking"] & {"hybrid", "always"} and block["n_new"] >= 5 and block["n_reasoning"] == 0:
            block["thinking_not_observed"] = True   # ADR-033a, п. 4: рассуждение включено, но сервер его не включил
            log(f"  ВНИМАНИЕ: {block_id}: рассуждающая модель ни разу не рассуждала (нет reasoning_content и "
                "</think>) — проверьте --jinja и chat_template_kwargs на сервере")
        if model_key:
            self.meta["models_reported"][model_key] = sorted(set(self.meta["models_reported"].get(model_key, []))
                                                             | reported)
        self.store.write_meta(self.meta)
        log(f"{block_id}: {block['status']} за {block['wall_s']:.0f} с; новых {block['n_new']}, сбоев "
            f"{sum(block['failures'].values())} {block['failures'] or ''}, ошибок {block['n_errors']}"
            + (f"; причина: {block['abort_reason']}" if block["abort_reason"] else ""))

    def _expect(self, system_id: str, pids: Iterable[str]) -> None:
        current = set(self.meta["expected"].get(system_id, []))
        self.meta["expected"][system_id] = sorted(current | set(pids))

    def _guard(self, block_model: str):
        gcfg = self.cfg.get("server_guard") or {}
        if not gcfg.get("enabled"):
            return None
        factory = self.deps.guard_factory
        if factory is None:
            from code.eval.server_guard import ServerGuard

            factory = ServerGuard
        protected = set(gcfg.get("protected_models") or [])
        # «Своя» модель — только модель этого блока. Любая другая загруженная модель чужая, даже из списка прогона:
        # ею могут пользоваться коллеги (23.11 коллега работал с Qwen3.6-27B). Модель нашего предыдущего блока
        # (закончился не раньше чем own_grace_minutes назад) можно выгрузить на старте блока без ожидания простоя,
        # если у неё нет занятых слотов (grace_models, code.eval.server_guard). Модели прода — без льготы.
        ours = [block_model]
        grace = {}
        if self._last_own is not None:
            prev, ended = self._last_own
            grace_s = float(gcfg.get("own_grace_minutes", 3)) * 60
            if prev != block_model and prev not in protected and time.time() - ended <= grace_s:
                from code.eval.server_guard import MOSCOW

                grace[prev] = datetime.fromtimestamp(ended + grace_s, MOSCOW)
        blackout = gcfg.get("blackout", [0, 4])
        prov = self.cfg["provider"]
        extra = {}
        if not prov.get("base_url"):  # нет адреса llama-swap: проверяется только ночное окно
            from code.eval.server_guard import ServerState

            log("  ВНИМАНИЕ: нет IVRAN_LLM_BASE_URL — занятость сервера не проверяется, только ночное окно")
            extra["fetch"] = lambda: ServerState(loaded=[])
        return factory(base_url=prov.get("base_url"), api_key=prov.get("api_key"), our_models=ours,
                       grace_models=grace,
                       idle_minutes=float(gcfg.get("idle_minutes", 5)), poll_s=float(gcfg.get("poll_s", 60)),
                       blackout=tuple(blackout) if blackout else None,
                       margin_minutes=float(gcfg.get("blackout_margin_minutes", 0)), log=log, **extra)

    def _guard_wait(self, guard, block_model: str, block: dict) -> bool:
        """Ждёт окна; ``False`` — окно не наступило за ``max_wait_s`` (блок пропускается)."""
        if guard is None:
            return True
        max_wait = (self.cfg.get("server_guard") or {}).get("max_wait_s")
        try:
            waited = guard.wait_for_window(block_model, max_wait_s=max_wait)
        except TimeoutError as exc:
            block["status"] = "no_window"
            block["abort_reason"] = str(exc)
            return False
        block["waited_s"] = round(block["waited_s"] + float(waited or 0.0), 1)
        return True

    @staticmethod
    def _guard_night(guard) -> bool:
        """Ночное окно с запасом — по часам, без запроса к серверу (проверка перед каждой новой отправкой)."""
        if guard is None or not getattr(guard, "blackout", None):
            return False
        near = getattr(guard, "near_blackout", None)
        if near is not None:
            return bool(near())
        from code.eval.server_guard import in_blackout

        return in_blackout(guard.clock(), *guard.blackout)

    def _breaker(self) -> CircuitBreaker:
        cb = self.cfg.get("circuit_breaker") or {}
        return CircuitBreaker(window=cb.get("window", 40), max_rate=cb.get("max_rate", 0.10),
                              failures=cb.get("failures", BREAKER_DEFAULT),
                              max_consecutive_errors=cb.get("max_consecutive_errors", 5),
                              enabled=self.circuit_breaker)

    def _execute(self, block_id: str, block: dict, tasks: list[_Task], concurrency: int, guard,
                 block_model: str, on_first: Callable[[], str | None] | None = None) -> None:
        """Задачи блока: не больше ``concurrency`` запросов одновременно; запись результатов — в главном потоке;
        ночное окно (с запасом) — по часам перед каждой новой отправкой, занятость сервера — каждые ``check_every``
        ответов; автомат прерывания; один повтор упавших по одному (тоже не в ночное окно).
        ``on_first`` вызывается после первого записанного ответа (модель заведомо загружена); непустой результат —
        причина прервать блок как подмену модели (записи блока этого запуска — в карантин)."""
        breaker = self._breaker()
        check_every = int((self.cfg.get("server_guard") or {}).get("check_every", 20))
        failed: list[tuple[_Task, BaseException]] = []
        state = {"aborted": None}
        pending = deque(tasks)
        started = time.time()

        def call(task: _Task):
            return task.system.answer(task.item["question_ru"], task.item["position_id"])

        def abort(reason: str, kind: str) -> None:
            if state["aborted"] is None:
                state["aborted"] = kind
                block["status"] = "aborted"
                block["abort_reason"] = reason
                log(f"  {block_id}: блок прерван — {reason}")

        def handle(task: _Task, fut) -> None:
            from code.systems.base import RetryableSystemError, UnknownModelError

            try:
                out = fut.result()
            except UnknownModelError as exc:
                self._log_error(task, exc, "answer")
                block["n_errors"] += 1
                abort(f"подмена модели: {exc}", "unknown_model")
                return
            except Exception as exc:  # noqa: BLE001 — разбор ниже: сбой запроса, сбой поведения, ошибка кода
                self._log_error(task, exc, "answer")
                block["n_errors"] += 1
                failed.append((task, exc))
                kind = _failure_kind(exc)
                if isinstance(exc, RetryableSystemError) and kind in BEHAVIOUR_FAILURES:
                    breaker.record(kind)
                else:
                    breaker.error()
                log(f"  ошибка {task.system.system_id} {task.item['position_id']}: {type(exc).__name__}: {exc}")
            else:
                rec = self.full_record(task, out)
                self._write(rec, block)
                breaker.record(rec["failure"], breaker_events(rec))
                n = block["n_new"]
                if n == 1 and on_first is not None:
                    reason = on_first()
                    if reason:
                        abort(reason, "props_mismatch")
                        return
                if n % 10 == 0 or n == len(tasks):
                    log(f"  {block_id}: {n}/{len(tasks)} за {time.time() - started:.0f} с")
            if breaker.tripped:
                abort(breaker.reason, breaker.kind)

        in_flight: dict = {}
        completed = 0
        next_check = check_every
        with ThreadPoolExecutor(max_workers=concurrency) as pool:
            while pending or in_flight:
                while pending and len(in_flight) < concurrency and not state["aborted"]:
                    task = pending.popleft()
                    in_flight[pool.submit(call, task)] = task
                if not in_flight:
                    break
                done, _ = wait(list(in_flight), return_when=FIRST_COMPLETED)
                for fut in done:
                    task = in_flight.pop(fut)
                    if state["aborted"]:
                        continue  # ответы после прерывания не пишутся: блок будет повторён
                    handle(task, fut)
                    completed += 1
                if state["aborted"] or guard is None or not pending:
                    continue
                if self._guard_night(guard):
                    reason = "ночное окно"
                elif completed >= next_check:
                    next_check = completed + check_every
                    reason = None if guard.still_ours(block_model) else "сервер занят коллегами"
                else:
                    continue
                if reason is not None:
                    for fut in as_completed(list(in_flight)):  # допускаем начатые запросы, новые не шлём
                        task = in_flight.pop(fut)
                        if not state["aborted"]:
                            handle(task, fut)
                            completed += 1
                    block["pauses"] += 1
                    log(f"  {block_id}: {reason} — пауза")
                    if not state["aborted"] and not self._guard_wait(guard, block_model, block):
                        abort(f"окно не наступило: {block['abort_reason']}", "no_window")

        if state["aborted"] in ("failures", "props_mismatch"):
            label = "circuit_breaker" if state["aborted"] == "failures" else "props_mismatch"
            self._quarantine_block(block, f"{label}: {block['abort_reason']}")
            return
        if state["aborted"]:
            return
        self._retry(block_id, block, failed, call, guard, block_model)

    def _quarantine_block(self, block: dict, reason: str) -> list[dict]:
        """Записи систем блока, сделанные этим запуском, — в ``quarantine.jsonl``; пары снова ожидают генерации."""
        systems = set(block["systems"])
        moved = self.store.quarantine(
            lambda r: r.get("invocation_id") == self.inv["invocation_id"] and r["system_id"] in systems, reason,
            self.inv["invocation_id"])
        block["n_quarantined"] = block.get("n_quarantined", 0) + len(moved)
        for rec in moved:
            self.done.discard((rec["position_id"], rec["system_id"]))
        return moved

    def _retry(self, block_id: str, block: dict, failed: list[tuple[_Task, BaseException]], call, guard=None,
               block_model: str | None = None) -> None:
        """Один повтор упавших запросов по одному; после неудачи — запись-сбой (ошибка кода — пара пуста).
        Перед каждым повтором — проверка ночного окна по часам: в окне блок ждёт его конца."""
        from code.systems.base import UnknownModelError

        for task, exc in failed:
            if not _is_request_error(exc):
                continue
            kind = _failure_kind(exc)
            if task.system.kind == "openai_compat" and kind == "timeout":
                self._write(self.failure_record(task, kind, exc), block)  # клиент уже повторил таймаут
                continue
            if self._guard_night(guard):
                block["pauses"] += 1
                log(f"  {block_id}: ночное окно — пауза перед повторами")
                if not self._guard_wait(guard, block_model, block):
                    block["status"] = "aborted"
                    block["abort_reason"] = f"окно не наступило: {block['abort_reason']}"
                    return
            try:
                out = call(task)
            except UnknownModelError as exc2:
                self._log_error(task, exc2, "retry")
                block["status"] = "aborted"
                block["abort_reason"] = f"подмена модели: {exc2}"
                return
            except Exception as exc2:  # noqa: BLE001
                self._log_error(task, exc2, "retry")
                if _is_request_error(exc2):
                    self._write(self.failure_record(task, _failure_kind(exc2), exc2), block)
                log(f"  повтор не удался: {task.system.system_id} {task.item['position_id']}: "
                    f"{type(exc2).__name__}: {exc2}")
            else:
                self._write(self.full_record(task, out), block)
                block["n_retried_ok"] += 1
                log(f"  повтор успешен: {task.system.system_id} {task.item['position_id']}")

    def _selected_pairs(self) -> set[tuple[str, str]]:
        """Пары (позиция, система) этого запуска: выбранные системы × выбранные позиции их режима."""
        pairs = {(pid, system.system_id) for items in self.open_systems.values() for mode, system in items
                 for pid in (it["position_id"] for it in self.open_items) if pid in self.mode_items[mode]}
        pairs |= {(it["position_id"], system.system_id) for system in self.sumi_systems for it in self.sumi_items}
        return pairs

    def _tasks(self, pairs: Iterable[tuple[Any, str, dict]]) -> list[_Task]:
        return [_Task(system, mode, item, self.gen_sha[system.system_id]) for system, mode, item in pairs
                if (item["position_id"], system.system_id) not in self.done]

    def _register(self, system, pids: Iterable[str]) -> None:
        """Ожидаемые пары и паспорт системы в ``meta`` (только для начатых блоков)."""
        self._expect(system.system_id, pids)
        self.meta["systems"][system.system_id] = _passport(system) | {
            "gen_params": gen_params(dict(system.config) | {"kind": system.kind}),
            "gen_params_sha256": self.gen_sha[system.system_id]}

    def _run_open_block(self, model_id: str) -> None:
        systems = self.open_systems.get(model_id) or []
        block = self._new_block(model_id, "openai_compat", [s for _, s in systems])
        if not systems:
            block["status"] = "skipped"
            block["abort_reason"] = "нет выбранных систем (--modes/--systems)"
            self._close_block(model_id, block, None)
            return
        tasks = self._tasks((system, mode, item) for item in self.open_items for mode, system in systems
                            if item["position_id"] in self.mode_items[mode])
        block["n_tasks"] = len(tasks)
        if not tasks:  # всё записано раньше: ни окна сервера, ни снимка не нужно
            for mode, system in systems:
                self._register(system, (it["position_id"] for it in self.open_items
                                        if it["position_id"] in self.mode_items[mode]))
            log(f"{model_id}: всё уже сделано")
            self._close_block(model_id, block, None)
            return
        prov = self.cfg["provider"]
        guard = self._guard(model_id)
        block["guard_model"] = model_id
        if not self._guard_wait(guard, model_id, block):
            self._close_block(model_id, block, None)
            return
        try:
            snapshot = (self.deps.snapshot_models or snapshot_models)(prov.get("base_url"), prov.get("api_key"))
        except Exception as exc:  # noqa: BLE001 — сервер недоступен: блок не начат
            block["status"] = "aborted"
            block["abort_reason"] = f"снимок /v1/models не получен: {type(exc).__name__}: {exc}"
            self._close_block(model_id, block, None)
            return
        block["models_snapshot"] = snapshot
        if model_id not in snapshot.get("ids", []):
            block["status"] = "missing_model"
            block["abort_reason"] = f"модели нет у провайдера; доступны: {', '.join(snapshot.get('ids', []))}"
            self._close_block(model_id, block, None)
            return
        for mode, system in systems:
            self._register(system, (it["position_id"] for it in self.open_items
                                    if it["position_id"] in self.mode_items[mode]))
        concurrency = self._limit_concurrency(systems[0][1].config.get("concurrency", 4))
        block["concurrency"] = concurrency
        self.store.write_meta(self.meta)
        log(f"{model_id}: {len(tasks)} генераций, параллельно {concurrency}")

        path_regex = self.registry[model_id].get("path_regex")

        def take_props() -> str | None:  # модель обслуживает наши запросы — /props не вызовет перезагрузку
            from code.systems.openai_compat import model_matches

            props = (self.deps.props_snapshot or props_snapshot)(prov.get("base_url"), prov.get("api_key"), model_id)
            block["props"] = props
            path = (props or {}).get("model_path")
            if path and path_regex and not model_matches(str(path), model_id, path_regex):
                return f"подмена модели: путь весов в /props {path!r} не совпадает с реестром ({path_regex})"
            return None

        self._execute(model_id, block, tasks, concurrency, guard, model_id,
                      on_first=take_props if prov.get("snapshot_props", False) else None)
        self._close_block(model_id, block, model_id)

    def _sumi_postflight(self, lead) -> tuple[str | None, str | None]:
        """``postflight()`` с повтором сбоев сети (``sumi.check_retries`` попыток, пауза ``sumi.check_pause_s``):
        ``(default, None)`` или ``(None, причина)``; ``UnknownModelError`` (дефолт не тот) пробрасывается."""
        from code.systems.base import UnknownModelError

        s = self.cfg.get("sumi") or {}
        attempts = max(1, int(s.get("check_retries", 3)))
        pause = float(s.get("check_pause_s", 10))
        error = None
        for attempt in range(attempts):
            try:
                return lead.postflight(), None
            except UnknownModelError:
                raise
            except Exception as exc:  # noqa: BLE001 — сеть/бэкенд: повтор, затем блок не подтверждён
                error = f"{type(exc).__name__}: {exc}"
                log(f"  Sumi: GET /models после блока не удался ({attempt + 1}/{attempts}): {error}")
                if attempt + 1 < attempts and pause > 0:
                    time.sleep(pause)
        return None, error

    @staticmethod
    def _sumi_snapshots(lead, block: dict) -> None:
        snapshots = getattr(lead, "models_snapshots", None)
        if snapshots:
            block["sumi_models_snapshots"] = list(snapshots)

    def _sumi_default_changed(self, block: dict, reason: str) -> SumiDefaultModelError:
        """Дефолт бэкенда не тот или сменился за блок: записи блока этого запуска — в карантин, прогон
        останавливается (``SumiDefaultModelError``)."""
        block["status"] = "aborted"
        block["abort_reason"] = reason
        moved = self._quarantine_block(block, f"sumi_default_model: {reason}")
        if moved:
            log(f"  Sumi: {len(moved)} записей блока перенесены в quarantine.jsonl")
        self._close_block(SUMI_BLOCK, block, None)
        return SumiDefaultModelError(reason)

    def _run_sumi_block(self) -> None:
        from code.systems.base import UnknownModelError

        systems = self.sumi_systems
        block = self._new_block(SUMI_BLOCK, "prod_api", systems)
        if not systems:
            block["status"] = "skipped"
            block["abort_reason"] = "нет выбранных систем Sumi (--systems)"
            self._close_block(SUMI_BLOCK, block, None)
            return
        lead = systems[0]
        tasks = self._tasks((system, None, item) for item in self.sumi_items for system in systems)
        block["n_tasks"] = len(tasks)
        if not tasks:
            for system in systems:
                self._register(system, (it["position_id"] for it in self.sumi_items))
            log("Sumi: всё уже сделано")
            self._close_block(SUMI_BLOCK, block, None)
            return
        backend_model = str(lead.config.get("model") or "")
        guard = self._guard(backend_model)
        block["guard_model"] = backend_model
        if not self._guard_wait(guard, backend_model, block):
            self._close_block(SUMI_BLOCK, block, None)
            return
        expected = str(lead.config.get("expected_default") or backend_model)
        before = None
        block["sumi_default_model"] = {"expected": expected, "before": None, "after": None}
        if hasattr(lead, "preflight"):
            try:
                before = lead.preflight()
            except UnknownModelError as exc:
                block["status"] = "aborted"
                block["abort_reason"] = str(exc)
                self._sumi_snapshots(lead, block)
                self._close_block(SUMI_BLOCK, block, None)
                raise SumiDefaultModelError(str(exc)) from exc
            except Exception as exc:  # noqa: BLE001 — бэкенд недоступен: блок не начат, остальные блоки идут
                block["status"] = "aborted"
                block["abort_reason"] = f"GET /models до блока не удался: {type(exc).__name__}: {exc}"
                self._close_block(SUMI_BLOCK, block, None)
                return
            # дефолт бэкенда — идентификатор llama-swap, а не путь весов: сравнение точное
            if before is not None and expected and str(before) != expected:
                block["status"] = "aborted"
                block["abort_reason"] = f"модель по умолчанию бэкенда {before!r}, ожидалась {expected!r}"
                self._sumi_snapshots(lead, block)
                self._close_block(SUMI_BLOCK, block, None)
                raise SumiDefaultModelError(block["abort_reason"])
        else:
            log("  ВНИМАНИЕ: у системы Sumi нет preflight() — модель по умолчанию бэкенда не сверяется")
        block["sumi_default_model"]["before"] = before
        for system in systems:
            self._register(system, (it["position_id"] for it in self.sumi_items))
        concurrency = self._limit_concurrency(lead.config.get("concurrency", 2))
        block["concurrency"] = concurrency
        self.store.write_meta(self.meta)
        log(f"Sumi: {len(tasks)} запросов, параллельно {concurrency}")
        self._execute(SUMI_BLOCK, block, tasks, concurrency, guard, backend_model)
        after = None
        if hasattr(lead, "postflight"):
            try:
                after, error = self._sumi_postflight(lead)
            except UnknownModelError as exc:
                block["sumi_default_model"]["after"] = str(exc)
                self._sumi_snapshots(lead, block)
                raise self._sumi_default_changed(block, str(exc)) from exc
            self._sumi_snapshots(lead, block)
            if error is not None:
                block["status"] = "aborted"
                block["abort_reason"] = (f"модель по умолчанию после блока не проверена (GET /models: {error}); "
                                         "записи оставлены, прогон не считается завершённым")
                self._close_block(SUMI_BLOCK, block, None)
                return
        block["sumi_default_model"]["after"] = after
        if after is not None and (str(after) != expected or (before is not None and str(after) != str(before))):
            reason = f"модель по умолчанию бэкенда сменилась за блок: {before!r} → {after!r} (ожидалась {expected!r})"
            raise self._sumi_default_changed(block, reason)
        self._close_block(SUMI_BLOCK, block, SUMI_BLOCK)

    # ------------------------------------------------------------------ итог

    def _finalize(self) -> None:
        done: dict[str, set[str]] = {}
        for rec in self.store.records():
            done.setdefault(rec["system_id"], set()).add(rec["position_id"])
        missing = {sid: len(set(pids) - done.get(sid, set())) for sid, pids in self.meta["expected"].items()}
        missing = {sid: n for sid, n in missing.items() if n}
        self.meta["missing"] = missing
        self.meta["n_records"] = {sid: len(p) for sid, p in sorted(done.items())}
        for block_id, block in self.inv["blocks"].items():
            block["n_missing"] = sum(missing.get(sid, 0) for sid in block["systems"])
        # выбранные, но не пройденные блоки (модели нет у провайдера, не было окна, прерывание)
        not_run = {b: blk["status"] for b, blk in self.inv["blocks"].items()
                   if blk["status"] in ("aborted", "no_window", "missing_model")}
        self.inv["blocks_not_run"] = not_run
        status = "incomplete" if missing or not_run else "completed"
        self.inv["status"] = status
        self.inv["finished_at"] = _now()
        self.meta["status"] = status
        self.meta["finished_at"] = _now()
        self.store.write_meta(self.meta)
        log(f"прогон {self.run_id}: {status}" + (f"; не хватает пар: {missing}" if missing else "")
            + (f"; блоки не пройдены: {not_run}" if not_run else ""))

    def run(self) -> Path:
        self.run_dir.mkdir(parents=True, exist_ok=True)
        with RunLock(self.run_dir):
            git = (self.deps.git_state or git_state)()
            if git["dirty"] and not self.allow_dirty:
                raise RunRefused("незакоммиченные изменения в отслеживаемых файлах: " + "; ".join(git["dirty"][:10])
                                 + " — закоммитьте их или запустите с --allow-dirty (отметка попадёт в meta.json)")
            self._prepare()
            torn = self.store.repair()
            if torn is not None:
                log("ВНИМАНИЕ: последняя строка generations.jsonl оборвана (процесс был убит во время записи) — "
                    "перенесена в quarantine.jsonl, пара будет сгенерирована заново")
            records = self.store.records()
            self._check_resume(records)
            self._init_meta(git)
            if torn is not None:
                self.inv["truncated_line_quarantined"] = True
            if self.retry_failed:
                selected = self._selected_pairs()
                moved = self.store.quarantine(lambda r: (r["position_id"], r["system_id"]) in selected
                                              and r.get("failure") in RETRYABLE_FAILURES,
                                              "retry_failed", self.inv["invocation_id"])
                self.inv["n_retry_failed"] = len(moved)
                if moved:
                    log(f"--retry-failed: {len(moved)} записей-сбоев инфраструктуры перенесены в quarantine.jsonl")
            self.done = {(r["position_id"], r["system_id"]) for r in self.store.records()}
            self.store.write_meta(self.meta)
            try:
                for block_id in self.blocks:
                    if block_id == SUMI_BLOCK:
                        self._run_sumi_block()
                    else:
                        self._run_open_block(block_id)
            except BaseException as exc:
                self.inv["status"] = "aborted"
                self.inv["finished_at"] = _now()
                self.inv["abort_reason"] = f"{type(exc).__name__}: {exc}"
                self.meta["status"] = "aborted"
                self.meta["abort_reason"] = self.inv["abort_reason"]
                for block in self.inv["blocks"].values():
                    if block.get("status") == "running":
                        block["status"] = "aborted"
                self.store.write_meta(self.meta)
                log(f"ПРЕРВАНО: {self.inv['abort_reason']}")
                raise
            self._finalize()
        return self.run_dir


def run_full(config_path: str, run_id: str, *, models: Sequence[str] | None = None,
             modes: Sequence[str] | None = None, split: str | None = None, only_gh: bool = False,
             limit: int | None = None, concurrency: int | None = None, systems: Sequence[str] | None = None,
             allow_dirty: bool = False, retry_failed: bool = False, circuit_breaker: bool = True,
             runs_dir: str | Path | None = None, deps: RunDeps | None = None) -> Path:
    """Полный прогон по ``code/configs/run_full.yaml`` (см. докстринг модуля); возвращает каталог прогона.

    ``models`` — модели из конфигурации и/или ``sumi`` (по умолчанию все открытые модели, без Sumi), в порядке
    аргумента; ``modes`` — ``closed_book``, ``with_retrieval``, ``oracle`` (по умолчанию ``default_modes``);
    ``split`` — ``all`` | ``test`` | ``dev`` (по умолчанию ``split`` конфигурации, у Sumi — ``sumi.split``);
    ``systems`` — шаблоны ``fnmatch`` идентификаторов систем.
    """
    cfg = load_config(REPO_ROOT / config_path)
    return FullRun(cfg, config_path, run_id, models=models, modes=modes, split=split, only_gh=only_gh, limit=limit,
                   concurrency=concurrency, systems=systems, allow_dirty=allow_dirty, retry_failed=retry_failed,
                   circuit_breaker=circuit_breaker, runs_dir=runs_dir, deps=deps).run()


# ------------------------------------------------------------------ ручная строка (ChatGPT)

def import_manual(run_id: str, answers_path: str | Path, *, config_path: str = "code/configs/run_full.yaml",
                  system_id: str = "ext__chatgpt", model_name: str | None = None, date: str | None = None,
                  prompt_version: str = "chatgpt-batch-v1", display: str = "ChatGPT", family: str = "OpenAI",
                  runs_dir: str | Path | None = None, git: Callable[[], dict] | None = None) -> Path:
    """Добавляет ручную строку (``kind: manual``) из разобранных ответов в каталог прогона.

    Вход — JSONL ``code.eval.chatgpt_batches import``: ``position_id``, ``answer_text`` (или ``answer``),
    ``missing``, ``model_ui``, ``date``. Ответ без текста — запись-сбой ``empty``; «Я не знаю.» — отказ.
    Ожидаемые пары — все строки файла; уже записанные пары пропускаются; смена модели или версии пакетов
    вопросов (``gen_params_sha256``) запрещена.
    """
    from code.systems.abstention import detect_abstention

    cfg = load_config(REPO_ROOT / config_path)
    runs_dir = Path(runs_dir) if runs_dir else REPO_ROOT / "results" / "runs"
    run_dir = runs_dir / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    answers_path = Path(answers_path)
    rows = _read_jsonl(answers_path)
    positions = {r["position_id"]: r for r in _read_jsonl(REPO_ROOT / cfg["positions"])}
    unknown = [r.get("position_id") for r in rows if r.get("position_id") not in positions]
    if unknown:
        raise ValueError(f"позиций нет в файле позиций: {', '.join(map(str, unknown[:5]))}")
    names = {r.get("model_ui") for r in rows if r.get("model_ui")}
    if model_name is None:
        if len(names) != 1:
            raise ValueError(f"название модели в файле не единственное ({sorted(names)}): укажите --model-name")
        model_name = names.pop()
    dates = {r.get("date") for r in rows if r.get("date")}
    if date is None and len(dates) == 1:
        date = dates.pop()
    config = {"kind": "manual", "system_id": system_id, "model_id": model_name, "prompt_version": prompt_version}
    sha = gen_params_sha256(config)
    store = RunStore(run_dir)
    with RunLock(run_dir):
        old_kind = store.load_meta().get("kind")
        if old_kind not in (None, "full_run"):
            raise RunRefused(f"{run_dir} — каталог другого прогона ({old_kind})")
        store.repair()
        records = store.records()
        bad = {r.get("gen_params_sha256") for r in records if r["system_id"] == system_id} - {sha}
        if bad:
            raise RunRefused(f"{system_id}: записи с другими параметрами ({', '.join(map(str, bad))}): "
                             "модель или версия пакетов другая — новый --run-id")
        done = {r["position_id"] for r in records if r["system_id"] == system_id}
        state = (git or git_state)()
        meta = store.load_meta() or {"run_id": run_id, "kind": "full_run", "created_at": _now(), "invocations": [],
                                     "systems": {}, "expected": {}, "models_reported": {}}
        for key, default in (("invocations", []), ("systems", {}), ("expected", {}), ("models_reported", {})):
            meta.setdefault(key, default)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        inv = {"invocation_id": f"{stamp}-{os.getpid()}", "kind": "manual_import", "started_at": _now(),
               "argv": list(sys.argv), "git_sha": state["sha"], "git_dirty": state["dirty"],
               "source": {"path": _rel(answers_path), "sha256": _file_sha256(answers_path), "n_rows": len(rows)},
               "system_id": system_id, "model_name": model_name, "date": date}
        meta["invocations"].append(inv)
        meta["systems"][system_id] = {"system_id": system_id, "kind": "manual", "model_id": model_name,
                                      "display": display, "family": family, "mode": "closed_book",
                                      "prompt_version": prompt_version, "date": date,
                                      "gen_params": gen_params(config), "gen_params_sha256": sha}
        n_new = n_failed = 0
        for row in rows:
            pid = row["position_id"]
            if pid in done:
                continue
            item = positions[pid]
            text = row["answer_text"] if "answer_text" in row else row.get("answer")
            missing = bool(row.get("missing")) or text is None or not str(text).strip()
            clean = None if missing else str(text).strip()
            answer = None if missing or detect_abstention(clean) else clean
            rec = {"question_id": pid, "position_id": pid, "role": item["role"], "system_id": system_id,
                   "model_id": model_name, "mode": "closed_book", "prompt_version": prompt_version,
                   "answer": answer, "answer_text": clean, "abstained": not missing and answer is None,
                   "cited_ids": [], "retrieved_ids": [], "model_reported": model_name, "latency_s": None,
                   "finish_reason": None, "usage": None,
                   "raw": {"source": _rel(answers_path), "code": row.get("code"), "date": row.get("date") or date,
                           "missing": missing, "failure": "empty" if missing else None},
                   "created_at": _now(), "split": item.get("split"), "kind": "manual", "family": family,
                   "display": display, "gen_params_sha256": sha, "invocation_id": inv["invocation_id"],
                   "failure": "empty" if missing else None}
            store.append(rec)
            done.add(pid)
            n_new += 1
            n_failed += int(missing)
        expected = set(meta["expected"].get(system_id, [])) | {r["position_id"] for r in rows}
        meta["expected"][system_id] = sorted(expected)
        meta["models_reported"][system_id] = [model_name]
        inv.update({"n_new": n_new, "n_failed": n_failed, "finished_at": _now()})
        have: dict[str, set[str]] = {}
        for rec in store.records():
            have.setdefault(rec["system_id"], set()).add(rec["position_id"])
        missing_pairs = {sid: len(set(p) - have.get(sid, set())) for sid, p in meta["expected"].items()}
        meta["missing"] = {sid: n for sid, n in missing_pairs.items() if n}
        # блоки, не пройденные последним запуском генерации, ручная строка не закрывает
        generation = [i for i in meta["invocations"] if i.get("kind") == "generation"]
        not_run = (generation[-1].get("blocks_not_run") or {}) if generation else {}
        inv["blocks_not_run"] = not_run
        meta["status"] = "incomplete" if meta["missing"] or not_run else "completed"
        inv["status"] = meta["status"]
        store.write_meta(meta)
    log(f"{system_id}: добавлено {n_new} записей (без ответа {n_failed}); статус прогона {meta['status']}")
    return run_dir


# ------------------------------------------------------------------ командная строка

SUBCOMMANDS = ("full", "import-manual")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0],
                                     epilog="полный прогон: подкоманда full; ручная строка: import-manual")
    parser.add_argument("--config", default="code/configs/eval.yaml",
                        help="eval.yaml (одна система) или run_subset.yaml (подвыборка открытых систем)")
    parser.add_argument("--system", help="YAML системы из code/configs/systems/ (прогон одной системы на Golden Set)")
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--subset", help="JSONL подвыборки; по умолчанию subset.path из конфигурации (строится при отсутствии)")
    parser.add_argument("--models", nargs="*", help="модели из конфигурации (по умолчанию все, в порядке конфигурации)")
    parser.add_argument("--modes", nargs="*", choices=sorted(MODE_PREFIX), help="режимы (по умолчанию оба)")
    parser.add_argument("--limit", type=int, help="первые N позиций каждой роли (замер задержки)")
    parser.add_argument("--concurrency", type=int, help="параллельных запросов к модели (по умолчанию из конфигурации)")
    return parser


def build_full_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m code.eval.run_generation full",
                                     description="Полный прогон открытых моделей и Sumi (code/configs/run_full.yaml)")
    parser.add_argument("--config", default="code/configs/run_full.yaml")
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--models", nargs="+", help="модели из конфигурации и/или sumi, в порядке прогона "
                                                    "(по умолчанию все открытые модели, без Sumi)")
    parser.add_argument("--modes", nargs="+", choices=sorted(FULL_MODE_PREFIX),
                        help="режимы открытых моделей (по умолчанию default_modes)")
    parser.add_argument("--split", choices=("all", "test", "dev"),
                        help="разбиение (по умолчанию split конфигурации; у Sumi — sumi.split)")
    parser.add_argument("--only-gh", action="store_true", help="только позиции G_h")
    parser.add_argument("--limit", type=int, help="первые N позиций каждой роли (проба)")
    parser.add_argument("--concurrency", type=int, help="верхняя граница параллельных запросов")
    parser.add_argument("--systems", nargs="+", help="шаблоны идентификаторов систем (fnmatch), например 'f_0__*'")
    parser.add_argument("--allow-dirty", action="store_true",
                        help="запуск при незакоммиченных изменениях (отметка в meta)")
    parser.add_argument("--retry-failed", action="store_true",
                        help="повторить записи-сбои инфраструктуры (timeout, backend_error, llm_fallback, empty_query)")
    parser.add_argument("--no-circuit-breaker", action="store_true", help="не прерывать блок по доле сбоев")
    return parser


def build_import_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m code.eval.run_generation import-manual",
                                     description="Ручная строка ChatGPT (kind: manual) из разобранных ответов")
    parser.add_argument("--config", default="code/configs/run_full.yaml")
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--answers", default="_local/chatgpt_batches/chatgpt_answers.jsonl")
    parser.add_argument("--system-id", default="ext__chatgpt")
    parser.add_argument("--model-name", help="название модели в интерфейсе (по умолчанию model_ui из файла)")
    parser.add_argument("--date", help="дата ответов ГГГГ-ММ-ДД (по умолчанию из файла)")
    parser.add_argument("--prompt-version", default="chatgpt-batch-v1")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "full":
        a = build_full_parser().parse_args(argv[1:])
        run_full(a.config, a.run_id, models=a.models, modes=a.modes, split=a.split, only_gh=a.only_gh,
                 limit=a.limit, concurrency=a.concurrency, systems=a.systems, allow_dirty=a.allow_dirty,
                 retry_failed=a.retry_failed, circuit_breaker=not a.no_circuit_breaker)
        return 0
    if argv and argv[0] == "import-manual":
        a = build_import_parser().parse_args(argv[1:])
        answers = Path(a.answers)
        import_manual(a.run_id, answers if answers.is_absolute() else REPO_ROOT / answers, config_path=a.config,
                      system_id=a.system_id, model_name=a.model_name, date=a.date, prompt_version=a.prompt_version)
        return 0
    args = build_parser().parse_args(argv)
    if args.system:
        run(args.system, args.config, args.run_id, resume=args.resume)
        return 0
    run_subset(args.config, args.run_id, subset_path=args.subset, models=args.models, modes=args.modes,
               limit=args.limit, concurrency=args.concurrency)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
