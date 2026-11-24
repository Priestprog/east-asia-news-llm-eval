r"""Оценка генераций прогона жюри судей-LLM (промпт ``judge-v2``, ``code/eval/judge.py``).

Вход — ``results/runs/<run_id>/generations.jsonl`` (последняя запись каждой пары (``position_id``, ``system_id``)),
Golden Set v1.0 и ``positions.jsonl`` рядом с ним (``id`` ↔ ``position_id``). Выход —
``results/runs/<run_id>/judge.jsonl``: строка на (``position_id``, ``system_id``, ``judge_id``) с полями
``JUDGE_FIELDS`` (метка, балл, обоснование, детерминированность и правило, задача, версия и sha256 промпта,
``finish_reason``, число попыток, время) и служебными ``EXTRA_FIELDS`` (sha256 входа судьи, разбиение,
``response_format``, причина NA, сырой ответ судьи, ``usage``, задержка).

Файл только дописывается. Дозапуск пропускает пары, для которых уже есть строка с тем же судьёй, задачей,
sha256 промпта и sha256 входа; если ответ системы изменился (новая генерация), пара оценивается заново и новая
строка ложится в конец. При чтении действует последняя строка на ключ (``load_judgments``; с проверкой входа —
``current_judgments``). Сетевые сбои пишутся в ``judge_errors.jsonl`` и строки не дают: пара остаётся на дозапуск.

В ``meta.json`` прогона добавляется блок ``judge`` (копия — ``judge_meta.json``, если генерация перезапишет
``meta.json``): sha256 промпта и конфигурации, судьи и их модели, параметры запроса, снимок ``/v1/models``,
наблюдавшиеся значения поля ``model``, проверка семейств (ADR-008), журнал запусков, отчёт о воспроизводимости,
согласие и расхождения J1 и J2 на парах, оценённых вызовом (``jury_agreement``, по разбиениям — ``by_split``).

Судьи идут по очереди: на одной GPU llama-swap перезагружал бы веса при каждом чередовании моделей; внутри
судьи — ``concurrency`` параллельных запросов. ``--parallel-judges`` (или ``parallel_judges: true``) запускает
судей одновременно, если сервер держит обе модели.

Общий сервер ИВ РАН (раздел ``server_guard`` конфигурации судьи, те же правила, что у генерации в
``run_full.yaml``; ``code.eval.server_guard``): судья начинает, когда загруженная модель коллег простаивает
``idle_minutes`` и до ночного окна Sumi больше ``blackout_margin_minutes`` минут; внутри судьи ночное окно
проверяется по часам перед каждой новой отправкой, занятость сервера — каждые ``check_every`` ответов. В обоих
случаях начатые запросы завершаются, новые не отправляются до следующего окна. «Наши» модели — только судьи
этого запуска: остальными загруженными моделями могут пользоваться коллеги.

Режим ``--reliability``: seeded-выборка доли ``reliability.fraction`` пар, оцениваемых вызовом судьи (без
детерминированного прохода), оценивается повторно в ``judge_reliability.jsonl``; по каждому судье — доля
одинаковых меток, $\kappa$ Коэна, доля одинаковых баллов и $r_S$ между прогонами (docs/metrics.md, §5.4).

Пример: ``python -m code.eval.run_judge --run-id 20261123-full --judges J1 --split test --systems 'f_0__*'``.
"""

from __future__ import annotations

import argparse
import fnmatch
import hashlib
import json
import random
import sys
import threading
import time
from collections import Counter, deque
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, as_completed, wait
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from code import REPO_ROOT, load_config
from code.eval.judge import (Judge, JudgeItem, JudgePrompt, JudgeSpec, JudgeTransportError, JudgeVerdict,
                             agreement_report, build_item, build_messages, check_judge_families, judge_specs,
                             jury_agreement, load_prompt, prepass, verdict_fields)

JUDGE_FIELDS: tuple[str, ...] = (
    "position_id", "system_id", "judge_id", "judge_model", "model_reported", "label", "score", "rationale",
    "deterministic", "rule", "task", "prompt_version", "prompt_sha256", "finish_reason", "attempts", "created_at",
)
EXTRA_FIELDS: tuple[str, ...] = (
    "input_sha256", "split", "response_format", "error", "raw_output", "answer_truncated", "usage", "latency_s",
)
JUDGE_FILE = "judge.jsonl"
RELIABILITY_FILE = "judge_reliability.jsonl"
ERRORS_FILE = "judge_errors.jsonl"
JUDGE_META_FILE = "judge_meta.json"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def log(message: str) -> None:
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {message}", flush=True)


def _path(path: str | Path) -> Path:
    """Путь относительно корня репозитория (абсолютный остаётся как есть)."""
    return REPO_ROOT / path


def _rel(path: str | Path) -> str:
    try:
        return str(Path(path).resolve().relative_to(REPO_ROOT))
    except ValueError:
        return str(path)


def read_jsonl(path: str | Path) -> list[dict]:
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def file_sha256(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _write_json(path: Path, data: Mapping[str, Any]) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


# ---------------------------------------------------------------- входы

def load_generations(run_dir: str | Path) -> list[dict]:
    """Последняя запись каждой пары (``position_id``, ``system_id``) из ``generations.jsonl``; порядок пар — порядок
    их первого появления (у полного прогона — сначала $G_h$)."""
    latest: dict[tuple[str, str], dict] = {}
    for rec in read_jsonl(Path(run_dir) / "generations.jsonl"):
        latest[(rec["position_id"], rec["system_id"])] = rec
    return list(latest.values())


def load_reference(golden_path: str | Path, positions_path: str | Path | None = None) -> dict[str, dict]:
    """Записи Golden Set по ``position_id``: соответствие ``id`` → ``position_id`` из ``positions.jsonl`` (по умолчанию —
    рядом с выборкой), иначе поле ``position_id`` записи."""
    positions = Path(positions_path) if positions_path else Path(golden_path).with_name("positions.jsonl")
    id_to_pid = {r["id"]: r["position_id"] for r in read_jsonl(positions)} if positions.exists() else {}
    out: dict[str, dict] = {}
    for rec in read_jsonl(golden_path):
        pid = id_to_pid.get(rec.get("id")) or rec.get("position_id")
        if pid:
            out[str(pid)] = rec
    return out


def load_registry(path: str | Path | None) -> dict | None:
    """Реестр моделей ``code/configs/models.yaml``; ``None`` (с предупреждением), если файла нет."""
    if path is None or not Path(path).exists():
        log(f"ПРЕДУПРЕЖДЕНИЕ: нет реестра моделей {path}; семейства судей сверяются только с генерациями прогона")
        return None
    return load_config(path)


def select_items(
    generations: Iterable[Mapping[str, Any]],
    reference: Mapping[str, Mapping[str, Any]],
    split: str | None = None,
    systems: Sequence[str] | None = None,
    limit: int | None = None,
    answer_max_chars: int | None = 8000,
) -> tuple[list[JudgeItem], dict]:
    """Пары для оценки: позиция есть в Golden Set, разбиение ``split`` (``None`` — все), ``system_id`` подходит под
    один из шаблонов ``systems`` (fnmatch), не больше ``limit`` пар на систему. Возвращает пары и счётчики отбора."""
    stats: Counter = Counter()
    per_system: Counter = Counter()
    items = []
    for rec in generations:
        stats["n_generations"] += 1
        golden = reference.get(rec["position_id"])
        if golden is None:
            stats["n_not_in_reference"] += 1
            continue
        if split and golden.get("split") != split:
            stats["n_other_split"] += 1
            continue
        if systems and not any(fnmatch.fnmatchcase(rec["system_id"], pat) for pat in systems):
            stats["n_filtered_system"] += 1
            continue
        if limit is not None and per_system[rec["system_id"]] >= limit:
            stats["n_over_limit"] += 1
            continue
        if rec.get("role") and (rec["role"] == "answerable") != bool(golden.get("answerable")):
            stats["n_role_mismatch"] += 1
        item = build_item(rec, golden, answer_max_chars)
        per_system[rec["system_id"]] += 1
        stats[f"task_{item.task}"] += 1
        stats["n_answer_truncated"] += int(item.answer_truncated)
        items.append(item)
    stats["n_items"] = len(items)
    stats["n_systems"] = len(per_system)
    return items, dict(stats)


def resume_key(item: JudgeItem, judge_id: str, prompt_sha256: str) -> tuple[str, ...]:
    """Ключ дозапуска: пара, судья, задача, sha256 промпта и sha256 входа судьи."""
    return (item.position_id, item.system_id, judge_id, item.task, prompt_sha256, item.input_sha256())


def done_keys(path: str | Path) -> set[tuple[str, ...]]:
    """Ключи ``resume_key`` строк, уже записанных в файл оценок."""
    if not Path(path).exists():
        return set()
    return {(r["position_id"], r["system_id"], r["judge_id"], r["task"], r["prompt_sha256"], r.get("input_sha256"))
            for r in read_jsonl(path)}


def load_judgments(path: str | Path, prompt_sha256: str | None = None) -> dict[tuple[str, str, str], dict]:
    """Оценки по ключу (``position_id``, ``system_id``, ``judge_id``): последняя строка файла на ключ (дозапуск
    дописывает более новые оценки в конец); при ``prompt_sha256`` — только строки с этим sha256 промпта."""
    out: dict[tuple[str, str, str], dict] = {}
    if not Path(path).exists():
        return out
    for row in read_jsonl(path):
        if prompt_sha256 and row.get("prompt_sha256") != prompt_sha256:
            continue
        out[(row["position_id"], row["system_id"], row["judge_id"])] = row
    return out


_UNSET = object()


def _current_rows(rows: Mapping[tuple[str, str, str], dict], generations: Iterable[Mapping[str, Any]],
                  reference: Mapping[str, Mapping[str, Any]], answer_max_chars: int | None) -> dict:
    """Строки, чей ``input_sha256`` совпадает с входом судьи по последней генерации пары (все разбиения)."""
    items, _ = select_items(generations, reference, answer_max_chars=answer_max_chars)
    current = {(it.position_id, it.system_id): it.input_sha256() for it in items}
    return {key: row for key, row in rows.items() if current.get(key[:2]) == row.get("input_sha256")}


def current_judgments(
    run_dir: str | Path,
    golden_path: str | Path = "data/golden_set/v1.0/golden_set.jsonl",
    prompt_sha256: str | None = None,
    answer_max_chars: int | None | object = _UNSET,
) -> dict[tuple[str, str, str], dict]:
    """Оценки, относящиеся к текущим генерациям прогона: как ``load_judgments``, но строка остаётся, только если её
    ``input_sha256`` совпадает с входом судьи, построенным по последней генерации пары. По умолчанию sha256
    промпта и обрезка ответа (``settings.answer_max_chars``) берутся из ``judge_meta.json`` прогона: вход
    строится так же, как при оценке (иначе длинные ответы дали бы другой sha256 и оценки пропали бы)."""
    run_dir = Path(run_dir)
    meta_path = run_dir / JUDGE_META_FILE
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    if prompt_sha256 is None:
        prompt_sha256 = meta.get("prompt_sha256")
    if answer_max_chars is _UNSET:
        settings = meta.get("settings") or {}
        answer_max_chars = settings["answer_max_chars"] if "answer_max_chars" in settings else 8000
    return _current_rows(load_judgments(run_dir / JUDGE_FILE, prompt_sha256), load_generations(run_dir),
                         load_reference(_path(golden_path)), answer_max_chars)


# ---------------------------------------------------------------- выборка для воспроизводимости

def reliability_candidates(items: Iterable[JudgeItem]) -> list[JudgeItem]:
    """Пары, которые судья оценивает вызовом (детерминированный проход не сработал), по (position_id, system_id)."""
    unique = {(it.position_id, it.system_id): it for it in items if prepass(it) is None}
    return [unique[key] for key in sorted(unique)]


def reliability_sample(items: Iterable[JudgeItem], fraction: float, seed: int) -> list[JudgeItem]:
    r"""Seeded-выборка доли ``fraction`` из ``reliability_candidates``: кандидаты упорядочены по ключу пары, поэтому
    выборка не зависит от порядка генераций. Размер — округлённая доля, не меньше одной пары при непустом множестве
    кандидатов; результат упорядочен по ключу пары."""
    candidates = reliability_candidates(items)
    if not candidates or fraction <= 0:
        return []
    k = min(len(candidates), max(1, int(fraction * len(candidates) + 0.5)))
    chosen = sorted(random.Random(seed).sample(range(len(candidates)), k))
    return [candidates[i] for i in chosen]


def _sample_sha256(sample: Sequence[JudgeItem]) -> str:
    keys = [[it.position_id, it.system_id] for it in sample]
    return hashlib.sha256(json.dumps(keys, ensure_ascii=False).encode("utf-8")).hexdigest()


def reliability_report(run_dir: str | Path, sample: Sequence[JudgeItem], specs: Sequence[JudgeSpec],
                       prompt_sha256: str) -> dict:
    """Согласие повторной оценки (``judge_reliability.jsonl``) с основной (``judge.jsonl``) по каждому судье на парах
    выборки с тем же sha256 промпта и входа; ``n_missing`` — пары выборки без одной из двух оценок."""
    run_dir = Path(run_dir)
    originals = load_judgments(run_dir / JUDGE_FILE, prompt_sha256)
    reruns = load_judgments(run_dir / RELIABILITY_FILE, prompt_sha256)
    out = {}
    for spec in specs:
        first, second, missing = [], [], 0
        for item in sample:
            key = (item.position_id, item.system_id, spec.id)
            a, b = originals.get(key), reruns.get(key)
            if a is None or b is None or not a.get("input_sha256") == b.get("input_sha256") == item.input_sha256():
                missing += 1
                continue
            first.append(a)
            second.append(b)
        out[spec.id] = agreement_report(first, second) | {"n_missing": missing}
    return out


# ---------------------------------------------------------------- оценка

def judgment_row(item: JudgeItem, spec: JudgeSpec, prompt: JudgePrompt, verdict: JudgeVerdict) -> dict:
    """Строка ``judge.jsonl``: поля ``JUDGE_FIELDS`` и ``EXTRA_FIELDS``."""
    fields = verdict_fields(verdict)
    row = {
        "position_id": item.position_id, "system_id": item.system_id, "judge_id": spec.id, "judge_model": spec.model,
        "model_reported": fields["model_reported"], "label": fields["label"], "score": fields["score"],
        "rationale": fields["rationale"], "deterministic": fields["deterministic"], "rule": fields["rule"],
        "task": item.task, "prompt_version": prompt.version, "prompt_sha256": prompt.sha256,
        "finish_reason": fields["finish_reason"], "attempts": fields["attempts"], "created_at": _now(),
        "input_sha256": item.input_sha256(), "split": item.split, "response_format": fields["response_format"],
        "error": fields["error"], "raw_output": fields["raw_output"], "answer_truncated": item.answer_truncated,
        "usage": fields["usage"], "latency_s": fields["latency_s"],
    }
    return {k: row[k] for k in JUDGE_FIELDS + EXTRA_FIELDS}


class _JsonlWriter:
    """Потокобезопасная дозапись строк JSONL."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self._lock = threading.Lock()

    def write(self, row: Mapping[str, Any]) -> None:
        line = json.dumps(row, ensure_ascii=False) + "\n"
        with self._lock:
            with self.path.open("a", encoding="utf-8") as fh:
                fh.write(line)


def judge_items(
    judge: Judge,
    items: Sequence[JudgeItem],
    writer: _JsonlWriter,
    errors: _JsonlWriter,
    done: set[tuple[str, ...]],
    *,
    use_prepass: bool = True,
    max_consecutive_errors: int = 10,
    guard: Any = None,
    check_every: int = 20,
    max_wait_s: float | None = None,
) -> dict:
    """Оценка пар одним судьёй: пропуск сделанных (``done``), детерминированный проход (``use_prepass``), затем
    вызовы с параллельностью ``judge.spec.concurrency``. Сетевой сбой → ``judge_errors.jsonl``; после
    ``max_consecutive_errors`` сбоев подряд судья останавливается. С ``guard`` (``make_guard``) вызовы начинаются в
    окне сервера, ночное окно проверяется по часам перед каждой новой отправкой, занятость — каждые
    ``check_every`` ответов; пауза — до следующего окна (не дождались за ``max_wait_s`` — судья остановлен, пары
    остаются на дозапуск). Возвращает счётчики."""
    counts: Counter = Counter()
    pending = []
    for item in items:
        if resume_key(item, judge.spec.id, judge.prompt.sha256) in done:
            counts["skipped"] += 1
            continue
        verdict = prepass(item) if use_prepass else None
        if verdict is not None:
            writer.write(judgment_row(item, judge.spec, judge.prompt, verdict))
            counts["deterministic"] += 1
            counts[f"rule_{verdict.rule}"] += 1
            continue
        pending.append(item)
    if not pending:
        log(f"{judge.spec.id}: вызовов нет ({dict(counts)})")
        return dict(counts)
    if guard is not None and not _guard_wait(guard, judge.spec, max_wait_s, counts):
        return dict(counts)
    log(f"{judge.spec.id} ({judge.spec.model}): {len(pending)} вызовов, параллельно {judge.spec.concurrency}")
    started = time.time()
    state = {"consecutive": 0, "finished": 0, "stop": False}

    def handle(item: JudgeItem, fut) -> None:
        try:
            verdict = fut.result()
        except JudgeTransportError as exc:
            counts["errors"] += 1
            state["consecutive"] += 1
            errors.write({"position_id": item.position_id, "system_id": item.system_id,
                          "judge_id": judge.spec.id, "task": item.task, "error": str(exc), "at": _now()})
            log(f"  ошибка {judge.spec.id} {item.system_id} {item.position_id}: {exc}")
            if state["consecutive"] >= max_consecutive_errors and not state["stop"]:
                state["stop"] = True
                counts["stopped"] = 1
                log(f"{judge.spec.id}: {state['consecutive']} сетевых сбоев подряд — судья остановлен, "
                    "пары остаются на дозапуск")
            return
        state["consecutive"] = 0
        writer.write(judgment_row(item, judge.spec, judge.prompt, verdict))
        counts["called"] += 1
        counts["na"] += int(verdict.is_na)
        state["finished"] += 1
        n = state["finished"]
        if n % 50 == 0 or n == len(pending):
            log(f"  {judge.spec.id}: {n}/{len(pending)} за {time.time() - started:.0f} с")

    queue = deque(pending)
    in_flight: dict = {}
    completed, next_check = 0, check_every
    pool = ThreadPoolExecutor(max_workers=judge.spec.concurrency)
    try:
        while queue or in_flight:
            while queue and len(in_flight) < judge.spec.concurrency and not state["stop"]:
                item = queue.popleft()
                in_flight[pool.submit(judge.call, item)] = item
            if not in_flight:
                break
            finished_now, _ = wait(list(in_flight), return_when=FIRST_COMPLETED)
            for fut in finished_now:
                handle(in_flight.pop(fut), fut)
                completed += 1
            if state["stop"]:
                break                     # начатые запросы дорабатывают при shutdown, их пары — на дозапуск
            if guard is None or not queue:
                continue
            if _guard_night(guard):
                reason = "ночное окно"
            elif completed >= next_check:
                next_check = completed + check_every
                reason = None if guard.still_ours(judge.spec.model) else "сервер занят коллегами"
            else:
                continue
            if reason is None:
                continue
            for fut in as_completed(list(in_flight)):   # начатые запросы завершаются, новые не отправляются
                handle(in_flight.pop(fut), fut)
                completed += 1
            counts["pauses"] += 1
            log(f"{judge.spec.id}: {reason} — пауза")
            if state["stop"] or not _guard_wait(guard, judge.spec, max_wait_s, counts):
                break
    finally:
        pool.shutdown(wait=True, cancel_futures=True)
    return dict(counts)


def _guard_night(guard) -> bool:
    """Ночное окно с запасом — по часам, без запроса к серверу (перед каждой новой отправкой)."""
    if guard is None or not getattr(guard, "blackout", None):
        return False
    return bool(guard.near_blackout())


def _guard_wait(guard, spec: JudgeSpec, max_wait_s: float | None, counts: Counter) -> bool:
    """Ждёт окна сервера для модели судьи; ``False`` — окно не наступило за ``max_wait_s`` (судья остановлен)."""
    try:
        waited = guard.wait_for_window(spec.model, max_wait_s=max_wait_s)
    except TimeoutError as exc:
        counts["stopped"] = 1
        counts["no_window"] = 1
        log(f"{spec.id}: {exc} — судья остановлен, пары остаются на дозапуск")
        return False
    counts["waited_s"] = round(counts.get("waited_s", 0) + float(waited or 0.0), 1)
    return True


def make_guard(cfg: Mapping[str, Any], registry: Mapping[str, Any] | None, specs: Sequence[JudgeSpec],
               factory: Any = None, grace_models: Mapping[str, datetime] | None = None):
    """Защита общего сервера по разделу ``server_guard`` конфигурации судьи; ``None``, если раздела нет или он
    выключен. «Наши» модели — судьи ``specs`` (при поочерёдной работе — один текущий судья); ``grace_models`` —
    модель предыдущего судьи этого запуска, которую можно выгрузить без ожидания, пока она простаивает."""
    gcfg = cfg.get("server_guard") or {}
    if not gcfg.get("enabled"):
        return None
    if factory is None:
        from code.eval.server_guard import ServerGuard

        factory = ServerGuard
    protected = set(gcfg.get("protected_models") or [])
    # «Свои» — только модели судей этого запуска: любой другой загруженной моделью (в том числе из реестра) могут
    # пользоваться коллеги, её выгружают только после простоя idle_minutes.
    ours = sorted({s.model for s in specs} - protected)
    blackout = gcfg.get("blackout", [0, 4])
    extra = {}
    if not cfg.get("base_url"):  # нет адреса llama-swap: проверяется только ночное окно
        from code.eval.server_guard import ServerState

        log("ВНИМАНИЕ: нет base_url судьи — занятость сервера не проверяется, только ночное окно")
        extra["fetch"] = lambda: ServerState(loaded=[])
    return factory(base_url=cfg.get("base_url"), api_key=cfg.get("api_key"), our_models=ours,
                   grace_models=dict(grace_models or {}), idle_minutes=float(gcfg.get("idle_minutes", 5)), poll_s=float(gcfg.get("poll_s", 60)),
                   blackout=tuple(blackout) if blackout else None,
                   margin_minutes=float(gcfg.get("blackout_margin_minutes", 0)), log=log, **extra)


def snapshot_models(client) -> dict:
    """Снимок ``/v1/models`` провайдера до оценки (ADR-009)."""
    page = client.models.list()
    return {"taken_at": _now(), "ids": [m.id for m in page.data],
            "data": [m.model_dump() if hasattr(m, "model_dump") else {"id": m.id} for m in page.data]}


def _git_sha() -> str:
    try:
        from code.eval.run_generation import git_sha
    except ImportError:
        return "unknown"
    return git_sha()


def _previous_block(run_dir: Path) -> dict:
    for path, key in ((run_dir / JUDGE_META_FILE, None), (run_dir / "meta.json", "judge")):
        if path.exists():
            data = json.loads(path.read_text(encoding="utf-8"))
            block = data.get(key) if key else data
            if block:
                return dict(block)
    return {}


def write_judge_meta(run_dir: Path, block: Mapping[str, Any]) -> None:
    """Блок ``judge`` в ``meta.json`` прогона (остальные поля сохраняются) и копия в ``judge_meta.json``."""
    meta_path = run_dir / "meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    meta["judge"] = dict(block)
    _write_json(meta_path, meta)
    _write_json(run_dir / JUDGE_META_FILE, block)


def _print_dry_run(items: Sequence[JudgeItem], work: Sequence[JudgeItem], prompt: JudgePrompt) -> None:
    rules = Counter((it.task, (prepass(it).rule if prepass(it) else "judge")) for it in work)
    log(f"пробный запуск: {len(work)} пар из {len(items)}; задача и правило: {dict(rules)}")
    example = next((it for it in work if prepass(it) is None), None)
    if example is not None:
        print(f"--- пример промпта ({example.system_id}, {example.position_id}, sha256 промпта {prompt.sha256}) ---")
        for message in build_messages(prompt, example):
            print(f"[{message['role']}]\n{message['content']}\n")


def run(
    run_id: str,
    judge_config_path: str | Path = "code/configs/judge.yaml",
    eval_config_path: str | Path = "code/configs/eval.yaml",
    *,
    judges: Sequence[str] | None = None,
    split: str | None = None,
    systems: Sequence[str] | None = None,
    limit: int | None = None,
    reliability: bool = False,
    parallel_judges: bool | None = None,
    dry_run: bool = False,
    clients: Mapping[str, Any] | None = None,
    runs_dir: str | Path | None = None,
    golden_path: str | Path | None = None,
    positions_path: str | Path | None = None,
    registry_path: str | Path | None = None,
    guard_factory: Any = None,
) -> Path:
    """Оценка прогона ``run_id`` жюри (см. докстринг модуля); возвращает каталог прогона.

    ``clients`` — клиенты по ``judge_id`` (в тестах — заглушки), ``runs_dir``, ``golden_path``, ``positions_path``,
    ``registry_path`` — замена путей из конфигураций, ``guard_factory`` — замена ``ServerGuard`` (в тестах).
    ``split = 'all'`` — без фильтра по разбиению.
    """
    from code.systems.base import UnknownModelError

    eval_cfg = load_config(_path(eval_config_path))
    cfg = load_config(_path(judge_config_path))
    prompt = load_prompt(_path(cfg["prompt_file"]))
    if cfg.get("prompt_version") and prompt.version != cfg["prompt_version"]:
        raise ValueError(f"версия промпта {prompt.version!r} не совпадает с prompt_version {cfg['prompt_version']!r}")
    registry = load_registry(_path(registry_path or cfg.get("models_registry") or "code/configs/models.yaml"))
    specs = judge_specs(cfg, registry)
    jury_ids = [s.id for s in specs]                 # все судьи конфигурации — для согласия J1 и J2
    if judges:
        unknown = sorted(set(judges) - {s.id for s in specs})
        if unknown:
            raise ValueError(f"нет судей {', '.join(unknown)} в {judge_config_path}")
        specs = [s for s in specs if s.id in set(judges)]

    run_dir = _path(runs_dir or eval_cfg["paths"]["runs_dir"]) / run_id
    if not (run_dir / "generations.jsonl").exists():
        raise FileNotFoundError(f"нет {run_dir / 'generations.jsonl'}")
    reference = load_reference(_path(golden_path or eval_cfg["paths"]["golden_set"]),
                               _path(positions_path) if positions_path else None)
    generations = load_generations(run_dir)
    split = split or eval_cfg.get("split")
    frozen = cfg.get("frozen_prompt_sha256")
    if frozen and frozen != prompt.sha256:
        raise ValueError(f"sha256 промпта {prompt.sha256} не совпадает с frozen_prompt_sha256 {frozen} "
                         "в конфигурации судьи (промпт зафиксирован в ADR-033b)")
    if not frozen and split in ("test", "all"):
        log(f"ПРЕДУПРЕЖДЕНИЕ: sha256 промпта {prompt.sha256} не зафиксирован (frozen_prompt_sha256 в "
            f"{judge_config_path}, ADR-033b), а оценивается разбиение {split}")
    answer_max_chars = cfg.get("answer_max_chars", 8000)
    items, selection = select_items(generations, reference, None if split == "all" else split, systems, limit,
                                    answer_max_chars)
    if selection.get("n_role_mismatch"):
        log(f"ПРЕДУПРЕЖДЕНИЕ: у {selection['n_role_mismatch']} генераций роль не совпадает с Golden Set; "
            "задача судьи выбрана по Golden Set")
    family = check_judge_families(specs, registry, generations)
    rel_cfg = cfg.get("reliability") or {}
    rel_fraction, rel_seed = float(rel_cfg.get("fraction", 0.1)), int(rel_cfg.get("seed", cfg.get("seed", 20260917)))
    work = reliability_sample(items, rel_fraction, rel_seed) if reliability else items
    out_path = run_dir / (RELIABILITY_FILE if reliability else JUDGE_FILE)
    log(f"прогон {run_id}: {len(items)} пар ({selection}); судьи {', '.join(s.id for s in specs)}; "
        f"{'повторная оценка ' + str(len(work)) + ' пар' if reliability else 'основная оценка'}")
    if dry_run:
        _print_dry_run(items, work, prompt)
        return run_dir

    judge_objs = [Judge(spec, prompt, cfg, client=(clients or {}).get(spec.id)) for spec in specs]
    snapshot = snapshot_models(judge_objs[0].client())
    missing = [s.model for s in specs if s.model not in snapshot["ids"]]
    if missing and cfg.get("fail_fast_on_unknown_model", True):
        raise UnknownModelError(f"нет у провайдера: {', '.join(missing)}; доступны: {', '.join(snapshot['ids'])}")

    previous = _previous_block(run_dir)
    if previous.get("prompt_sha256") and previous["prompt_sha256"] != prompt.sha256:
        log(f"ПРЕДУПРЕЖДЕНИЕ: sha256 промпта изменился ({previous['prompt_sha256'][:12]} → {prompt.sha256[:12]}); "
            "оценки с прежним промптом при чтении отбрасываются (load_judgments(..., prompt_sha256))")
    settings_keys = ("temperature", "seed", "max_tokens", "timeout_s", "max_retries", "transport_retries",
                     "response_format", "answer_max_chars")
    invocation = {
        "started_at": _now(), "argv": list(sys.argv), "git_sha": _git_sha(),
        "mode": "reliability" if reliability else "main", "judges": [s.id for s in specs], "split": split,
        "systems": list(systems) if systems else None, "limit": limit, "selection": selection,
        "n_work": len(work), "status": "running",
    }
    block = {
        "prompt_version": prompt.version,
        "prompt_file": _rel(prompt.path),
        "prompt_sha256": prompt.sha256,
        "config": {"path": _rel(_path(judge_config_path)), "sha256": file_sha256(_path(judge_config_path))},
        "judges": (previous.get("judges") or {}) | {
            s.id: {"model": s.model, "family": s.family, "concurrency": s.concurrency, "path_regex": s.path_regex,
                   "timeout_s": s.timeout_s or cfg.get("timeout_s")}
            for s in specs},
        "settings": {k: cfg.get(k) for k in settings_keys} | {"answer_max_chars": answer_max_chars},
        "parallel_judges": bool(cfg.get("parallel_judges", False) if parallel_judges is None else parallel_judges),
        "server_guard": dict(cfg.get("server_guard") or {}) or None,
        "models_snapshot": snapshot,
        "models_reported": previous.get("models_reported") or {},
        "response_format_fallback": previous.get("response_format_fallback") or {},
        "family_check": family,
        "counts": previous.get("counts") or {},
        "jury_agreement": previous.get("jury_agreement"),
        "reliability": previous.get("reliability"),
        "invocations": list(previous.get("invocations") or []) + [invocation],
        "status": "running",
        "updated_at": _now(),
    }
    write_judge_meta(run_dir, block)

    writer, errors = _JsonlWriter(out_path), _JsonlWriter(run_dir / ERRORS_FILE)
    done = done_keys(out_path)
    max_errors = int(cfg.get("max_consecutive_errors", 10))
    gcfg = cfg.get("server_guard") or {}
    parallel = bool(block["parallel_judges"] and len(judge_objs) > 1)
    shared_guard = make_guard(cfg, registry, specs, factory=guard_factory) if parallel else None
    grace_s = float(gcfg.get("own_grace_minutes", 3)) * 60
    last_judge: dict = {}                            # модель предыдущего судьи с вызовами и время конца

    def one(judge: Judge) -> dict:
        if parallel:
            guard = shared_guard
        else:                                        # «свой» — только текущий судья; предыдущий — льгота на старт
            grace = {}
            if last_judge and last_judge["model"] != judge.spec.model and time.time() - last_judge["ended"] <= grace_s:
                from code.eval.server_guard import MOSCOW

                grace[last_judge["model"]] = datetime.fromtimestamp(last_judge["ended"] + grace_s, MOSCOW)
            guard = make_guard(cfg, registry, [judge.spec], factory=guard_factory, grace_models=grace)
        counts = judge_items(judge, work, writer, errors, done, use_prepass=not reliability,
                             max_consecutive_errors=max_errors, guard=guard,
                             check_every=int(gcfg.get("check_every", 20)), max_wait_s=gcfg.get("max_wait_s"))
        if counts.get("called"):
            last_judge.update(model=judge.spec.model, ended=time.time())
        return counts

    counts: dict[str, dict] = {}
    try:
        if block["parallel_judges"] and len(judge_objs) > 1:
            with ThreadPoolExecutor(max_workers=len(judge_objs)) as pool:
                futures = {pool.submit(one, j): j.spec.id for j in judge_objs}
                for fut in as_completed(futures):
                    counts[futures[fut]] = fut.result()
        else:
            for judge in judge_objs:
                counts[judge.spec.id] = one(judge)
    except BaseException as exc:  # noqa: BLE001 — подмена модели, ошибка API, прерывание: статус в meta, затем выше
        invocation.update(status="aborted", abort_reason=f"{type(exc).__name__}: {exc}", finished_at=_now(),
                          counts=counts)
        block.update(status="aborted", updated_at=_now())
        _finish_block(block, judge_objs)
        write_judge_meta(run_dir, block)
        log(f"ПРЕРВАНО: {type(exc).__name__}: {exc}")
        raise

    invocation.update(status="completed", finished_at=_now(), counts=counts)
    _finish_block(block, judge_objs)
    block["counts"] = _file_counts(run_dir / JUDGE_FILE, prompt.sha256)
    if not reliability:
        block["jury_agreement"] = jury_agreement_block(run_dir, generations, reference, prompt.sha256, jury_ids,
                                                       answer_max_chars)
        for task in ("correctness", "abstention"):
            rep = (block["jury_agreement"] or {}).get(task)
            if rep and rep.get("n"):
                log(f"согласие {' и '.join(block['jury_agreement']['judges'])} ({task}): n = {rep['n']}, "
                    f"расхождений меток {rep['n_label_disagreements']}, κ Коэна {rep['cohen_kappa']}")
    if reliability:
        block["reliability"] = {
            "fraction": rel_fraction, "seed": rel_seed, "n_candidates": len(reliability_candidates(items)),
            "n_sample": len(work), "sample_sha256": _sample_sha256(work), "split": split,
            "systems": list(systems) if systems else None, "computed_at": _now(),
            "by_judge": reliability_report(run_dir, work, specs, prompt.sha256),
        }
        for jid, rep in block["reliability"]["by_judge"].items():
            log(f"воспроизводимость {jid}: n = {rep['n']}, одинаковых меток {rep['identical_label_share']}, "
                f"κ Коэна {rep['cohen_kappa']}, одинаковых баллов {rep['identical_score_share']}, r_S {rep['spearman_r']}")
    block.update(status="completed" if not any(c.get("stopped") for c in counts.values()) else "incomplete",
                 updated_at=_now())
    write_judge_meta(run_dir, block)
    log(f"оценка {run_id} завершена: {counts}")
    return run_dir


def jury_agreement_block(run_dir: str | Path, generations: Iterable[Mapping[str, Any]],
                         reference: Mapping[str, Mapping[str, Any]], prompt_sha256: str, judges: Sequence[str],
                         answer_max_chars: int | None = 8000) -> dict:
    """Согласие J1 и J2 (``judge.jury_agreement``) по оценкам ``judge.jsonl`` с текущим промптом, относящимся к
    текущим генерациям: все разбиения вместе и ``by_split`` (dev — калибровка, test — основной отчёт)."""
    rows = list(_current_rows(load_judgments(Path(run_dir) / JUDGE_FILE, prompt_sha256), generations, reference,
                              answer_max_chars).values())
    block = jury_agreement(rows, judges)
    splits = sorted({str(r["split"]) for r in rows if r.get("split")})
    block["by_split"] = {s: jury_agreement([r for r in rows if r.get("split") == s], judges) for s in splits}
    return block


def _finish_block(block: dict, judge_objs: Sequence[Judge]) -> None:
    for judge in judge_objs:
        seen = set(block["models_reported"].get(judge.spec.id) or []) | judge.models_reported
        block["models_reported"][judge.spec.id] = sorted(seen)
        if judge.schema_fallback:
            block["response_format_fallback"][judge.spec.id] = judge.schema_fallback


def _file_counts(path: Path, prompt_sha256: str) -> dict:
    """Итог по ``judge.jsonl`` (последняя строка на ключ, текущий промпт): по судье — число оценок, NA,
    детерминированных и распределение меток."""
    out: dict[str, Counter] = {}
    for (_, _, jid), row in load_judgments(path, prompt_sha256).items():
        c = out.setdefault(jid, Counter())
        c["n"] += 1
        c["na"] += int(row.get("label") is None)
        c["deterministic"] += int(bool(row.get("deterministic")))
        c[f"label_{row.get('label')}"] += 1
    return {jid: dict(c) for jid, c in sorted(out.items())}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--judges", nargs="+", help="судьи из judge.yaml (по умолчанию все: J1 J2)")
    parser.add_argument("--split", choices=("test", "dev", "all"), help="разбиение Golden Set (по умолчанию split из eval.yaml)")
    parser.add_argument("--systems", nargs="+", help="system_id или шаблоны fnmatch ('f_0__*', 'sumi__*')")
    parser.add_argument("--limit", type=int, help="не больше N пар каждой системы (пробный запуск)")
    parser.add_argument("--reliability", action="store_true",
                        help="повторная оценка seeded-выборки доли reliability.fraction → judge_reliability.jsonl")
    parser.add_argument("--parallel-judges", action="store_true", default=None,
                        help="судьи одновременно (по умолчанию parallel_judges из judge.yaml)")
    parser.add_argument("--dry-run", action="store_true",
                        help="без вызовов: состав пар, детерминированный проход, пример промпта")
    parser.add_argument("--config", default="code/configs/eval.yaml")
    parser.add_argument("--judge-config", default="code/configs/judge.yaml")
    parser.add_argument("--resume", action="store_true", help="для совместимости: дозапуск выполняется всегда")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    run(args.run_id, args.judge_config, args.config, judges=args.judges, split=args.split, systems=args.systems,
        limit=args.limit, reliability=args.reliability, parallel_judges=args.parallel_judges, dry_run=args.dry_run)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
