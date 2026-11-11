r"""Прогон системы $f \in \mathcal{H}_{\mathrm{eval}}$ на split Golden Set.

Результат — каталог ``results/runs/<run_id>/`` с файлами:

* ``generations.jsonl`` — по строке на вопрос: ``question_id, system_id, answer, cited_ids,
  retrieved_ids, model_reported, latency_s, raw, created_at``;
* ``meta.json`` — паспорт прогона: ``run_id, system`` (``System.describe()``), ``git_sha``
  репозитория, ``models_snapshot`` (ответ ``/v1/models`` провайдера до прогона), ``golden_set``
  (путь, версия, sha256, split, $n$), ``date``, версии ключевых пакетов.

Условия воспроизводимости: ``temperature = 0``, фиксированный ``seed``; fail-fast при
неизвестной модели (``UnknownModelError``) — прогон прерывается, частичный результат
помечается ``meta.json['status'] = 'aborted'``. Для $f_{\mathrm{prod}}$ выдача ретривера
пишется в кэш (``RetrieverCache``) для последующих прогонов $f_\rho^{(\ell)}$.

Режим подвыборки (``--config code/configs/run_subset.yaml``, ``make run-subset``): 12 открытых систем
$\{f_0^{(\ell)}, f_\rho^{(\ell)}\}_{\ell \in \mathcal{L}}$ на seeded-подвыборке вопросов (``code.eval.subset``),
все системы пишут в один каталог прогона. Модели идут по очереди (все вопросы, оба режима), чтобы
llama-swap не перезагружал веса; внутри модели — ``concurrency`` параллельных запросов, упавшие
запросы повторяются по одному. Прогон возобновляем: пары (``position_id``, ``system_id``), уже
записанные в ``generations.jsonl``, пропускаются. Ошибки запросов пишутся в ``errors.jsonl``.
В ``meta.json`` дополнительно: конфигурация, промпты с sha256, подвыборка и эталон (путь, sha256),
наблюдавшиеся значения поля ``model`` по каждой модели.
"""

from __future__ import annotations

import argparse
import json
import platform
import statistics
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Sequence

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
    for name in ("openai", "numpy", "scipy", "pymorphy3", "pyyaml"):
        try:
            out[name] = version(name)
        except PackageNotFoundError:
            out[name] = None
    return out


def run(system_config_path: str, eval_config_path: str, run_id: str, resume: bool = False) -> Path:
    r"""Полный прогон: конфигурации → ``load_system`` → снимок моделей → цикл по $q_i$ →
    ``generations.jsonl`` + ``meta.json``. ``resume`` — продолжить прерванный прогон по уже
    записанным ``question_id``."""
    raise NotImplementedError("прогон одной системы на Golden Set (в том числе f_prod) не реализован; "
                              "подвыборка открытых систем — run_subset()")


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


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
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


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.system:
        run(args.system, args.config, args.run_id, resume=args.resume)
        return 0
    run_subset(args.config, args.run_id, subset_path=args.subset, models=args.models, modes=args.modes,
               limit=args.limit, concurrency=args.concurrency)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
