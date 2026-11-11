r"""Манифест воспроизводимости ``results/prelim/manifest.json``.

Для каждого этапа записываются: команда запуска, git sha кода и признак незакоммиченных изменений,
раздел конфигурации и sha256 файла ``code/configs/prelim.yaml``, seed и $B$, входы (путь, sha256, публичный ли
файл: закрытые кэши не публикуются, но их sha256 позволяет проверить совпадение при повторе), выходы с sha256,
версии Python и пакетов. Время записи берётся из ``SOURCE_DATE_EPOCH``, если переменная задана.
"""

from __future__ import annotations

import json
import os
import platform
import subprocess
import sys
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path
from typing import Iterable, Sequence

from code import REPO_ROOT
from code.audit.common import rel, sha256
from code.prelim import CONFIG_PATH, RESULTS_DIR

MANIFEST = RESULTS_DIR / "manifest.json"
PACKAGES = ("numpy", "scipy", "matplotlib", "krippendorff", "pyyaml", "argilla")


def _git(*args: str) -> str:
    try:
        return subprocess.run(["git", *args], cwd=REPO_ROOT, capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return ""


def _versions() -> dict:
    out = {"python": platform.python_version()}
    for name in PACKAGES:
        try:
            out[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            out[name] = None
    return out


def _now() -> str:
    epoch = os.environ.get("SOURCE_DATE_EPOCH")
    ts = datetime.fromtimestamp(int(epoch), timezone.utc) if epoch else datetime.now(timezone.utc)
    return ts.replace(microsecond=0).isoformat()


def record(stage: str, config: dict, inputs: Iterable[tuple[Path, bool]], outputs: Sequence[Path],
           seed: int | None = None, B: int | None = None) -> Path:
    """Добавляет или заменяет в манифесте запись этапа ``stage``."""
    data = json.loads(MANIFEST.read_text(encoding="utf-8")) if MANIFEST.exists() else {}
    data[stage] = {
        "command": "python -m code.prelim " + " ".join(sys.argv[1:]),
        "created_at": _now(),
        "git_sha": _git("rev-parse", "HEAD"),
        "git_dirty": bool(_git("status", "--porcelain", "--", "code")),
        "config_file": rel(CONFIG_PATH),
        "config_sha256": sha256(CONFIG_PATH),
        "config": config,
        "seed": seed,
        "B": B,
        "inputs": [{"path": rel(p), "public": public, "sha256": sha256(p) if Path(p).exists() else None}
                   for p, public in inputs],
        "outputs": [{"path": rel(p), "sha256": sha256(p)} for p in outputs],
        "versions": _versions(),
    }
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST.write_text(json.dumps(data, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return MANIFEST
