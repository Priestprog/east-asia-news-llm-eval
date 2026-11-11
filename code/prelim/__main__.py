r"""Предварительные эксперименты целиком: ``python -m code.prelim [--stage filter|pool|retrieval|plots|all]``.

Этап ``progress`` (снимок хода разметки из Argilla, нужен доступ к серверу разметки) в ``all`` не входит:
он запускается отдельно и пишет ``results/prelim/annotation_progress.json`` — только счётчики, без ответов.
Повторный запуск остальных этапов даёт те же таблицы: seed, сетки и число повторов заданы в
``code/configs/prelim.yaml``, входы закреплены sha256 в манифесте.
"""

from __future__ import annotations

import argparse
import json
from datetime import date
from typing import Sequence

from code import load_config
from code.prelim import CONFIG_PATH, RESULTS_DIR

STAGES = ("filter", "pool", "retrieval", "plots")


def snapshot_progress(config_path: str = "code/configs/annotation_main.yaml") -> dict:
    """Счётчики хода разметки: записей, записей с тремя ответами, отправленных ответов и черновиков ответов."""
    from code import load_env
    from code.annotation import argilla_tasks

    load_env()
    cfg = load_config(config_path)
    p = argilla_tasks.progress(cfg)
    users = p.get("users", {}) or {}
    count = lambda part, kind: sum(int(u.get(part, {}).get(kind, 0)) for u in users.values())
    snap = {
        "date": date.today().isoformat(),
        "dataset": cfg["argilla"]["dataset"],
        "records": int(p.get("total", 0)),
        "records_complete": int(p.get("completed", 0)),
        "submitted": count("completed", "submitted") + count("pending", "submitted"),
        "drafts": count("completed", "draft") + count("pending", "draft"),
        "annotators_started": sum(1 for u in users.values()
                                  if any(int(v) for part in u.values() for v in part.values())),
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / "annotation_progress.json").write_text(json.dumps(snap, ensure_ascii=False, indent=2) + "\n",
                                                          encoding="utf-8")
    return snap


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m code.prelim", description=__doc__.splitlines()[0])
    parser.add_argument("--stage", choices=(*STAGES, "progress", "all"), default="all")
    parser.add_argument("--config", default=str(CONFIG_PATH))
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    seed, B = int(cfg["seed"]), int(cfg["B"])
    stages = STAGES if args.stage == "all" else (args.stage,)

    from code.prelim import manifest

    if "progress" in stages:
        print(json.dumps(snapshot_progress(), ensure_ascii=False))
    if "filter" in stages:
        from code.prelim import compute_filter

        out = compute_filter.run(cfg, seed)
        manifest.record("filter", {k: cfg[k] for k in ("filter", "agreement", "estimation")}, [], out, seed=seed)
    if "pool" in stages:
        from code.prelim import compute_pool

        out = compute_pool.run(cfg)
        manifest.record("pool", cfg["pool"], compute_pool.inputs(cfg), out)
    if "retrieval" in stages:
        from code.prelim import compute_retrieval

        out = compute_retrieval.run(cfg, B, seed)
        manifest.record("retrieval", cfg["retrieval"], compute_retrieval.inputs(cfg), out, seed=seed, B=B)
    if "plots" in stages:
        from code.prelim import plots

        out = plots.run(cfg)
        manifest.record("plots", {}, [(p, True) for p in sorted(RESULTS_DIR.glob("*.csv"))], out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
