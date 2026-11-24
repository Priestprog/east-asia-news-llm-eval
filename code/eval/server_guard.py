r"""Работа на общем сервере моделей ИВ РАН (llama-swap): ожидание свободного окна.

Сервер один на всех: на нём работают Sumi (ночная обработка статей с 00:00 до 04:00 по Москве),
переводчик и прогоны коллег. Каждый запрос к модели, которая сейчас не загружена, заставляет
llama-swap выгрузить чужую модель, поэтому прогон оценки запускает блок модели только когда:

* сейчас не «чёрное окно» (по умолчанию 00:00–04:00 по Москве) и до него больше ``margin_minutes`` минут —
  запас, за который успевают завершиться уже отправленные запросы;
* загруженной модели нет, или она наша (модель этого блока), или это модель нашего предыдущего блока,
  закончившегося только что, и она простаивает (``grace_models``: только для начала блока), или чужая модель
  простаивает не меньше ``idle_minutes`` минут (ни один слот llama-server не занят).

Занятость слотов читается из ``/upstream/<модель>/slots`` той модели, что уже загружена, —
этот запрос не вызывает перезагрузку. Внутри блока ``still_ours`` проверяет, не загрузил ли кто-то
другую модель; тогда блок приостанавливается и снова ждёт окна.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Callable, Iterable
from zoneinfo import ZoneInfo

MOSCOW = ZoneInfo("Europe/Moscow")


@dataclass
class ServerState:
    """Снимок состояния llama-swap: загруженные модели и число занятых слотов у каждой."""

    loaded: list[str] = field(default_factory=list)
    busy_slots: dict[str, int] = field(default_factory=dict)
    error: str | None = None


def _root(base_url: str) -> str:
    """``https://host/llm/v1`` → ``https://host/llm`` (служебные пути llama-swap лежат рядом с ``/v1``)."""
    root = base_url.rstrip("/")
    return root[:-3] if root.endswith("/v1") else root


def fetch_state(base_url: str, api_key: str | None, timeout: float = 15.0, session=None) -> ServerState:
    """``/running`` и ``/upstream/<id>/slots`` для каждой загруженной модели (без загрузки новых)."""
    import requests

    http = session or requests
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    root = _root(base_url)
    try:
        running = http.get(f"{root}/running", headers=headers, timeout=timeout).json().get("running", [])
    except Exception as exc:  # noqa: BLE001 — сеть: решение откладывается
        return ServerState(error=f"{type(exc).__name__}: {exc}")
    state = ServerState(loaded=[r.get("model") for r in running if r.get("model")])
    for model in state.loaded:
        try:
            slots = http.get(f"{root}/upstream/{model}/slots", headers=headers, timeout=timeout).json()
            state.busy_slots[model] = sum(1 for s in slots if isinstance(s, dict) and s.get("is_processing"))
        except Exception:  # noqa: BLE001 — слоты недоступны: модель считается занятой
            state.busy_slots[model] = 1
    return state


def in_blackout(now: datetime, start_hour: int = 0, end_hour: int = 4) -> bool:
    """Истина, если ``now`` (с часовым поясом) попадает в окно ``[start_hour, end_hour)`` по Москве."""
    hour = now.astimezone(MOSCOW).hour
    if start_hour <= end_hour:
        return start_hour <= hour < end_hour
    return hour >= start_hour or hour < end_hour


def blackout_end(now: datetime, end_hour: int = 4) -> datetime:
    """Ближайший момент окончания «чёрного окна» после ``now``."""
    local = now.astimezone(MOSCOW)
    end = local.replace(hour=end_hour, minute=0, second=0, microsecond=0)
    if end <= local:
        end += timedelta(days=1)
    return end


@dataclass
class ServerGuard:
    """Ожидание окна для блока модели; параметры — из ``run_full.yaml`` (раздел ``server_guard``).

    ``our_models`` — модели, которые блок использует сам (модель блока; у судей при одновременной работе — обе).
    ``grace_models`` — модель нашего предыдущего блока → срок (Москва). Пока срок не вышел и у модели нет занятых
    слотов, первое ``wait_for_window`` блока выгружает её без ожидания простоя: наши запросы к ней закончились, а
    занятые слоты значат, что ею пользуется кто-то ещё, и тогда она чужая до конца блока. Внутри блока
    (``still_ours``) и при ожидании после паузы она всегда чужая: льгота действует только на старт блока.
    """

    base_url: str
    api_key: str | None
    our_models: Iterable[str]
    idle_minutes: float = 5.0
    poll_s: float = 60.0
    blackout: tuple[int, int] | None = (0, 4)
    margin_minutes: float = 0.0
    log: Callable[[str], None] = print
    clock: Callable[[], datetime] = lambda: datetime.now(MOSCOW)
    sleep: Callable[[float], None] = time.sleep
    fetch: Callable[[], ServerState] | None = None
    waited_s: float = 0.0
    grace_models: dict[str, datetime] = field(default_factory=dict)

    def _state(self) -> ServerState:
        return self.fetch() if self.fetch else fetch_state(self.base_url, self.api_key)

    def _ours(self, model: str) -> bool:
        return model in set(self.our_models)

    def near_blackout(self, now: datetime | None = None) -> bool:
        """Ночное окно или до него меньше ``margin_minutes`` минут — новые запросы не отправляются.

        Проверка по часам, без запроса к серверу: раннер вызывает её перед каждой новой отправкой."""
        if not self.blackout:
            return False
        now = now or self.clock()
        return in_blackout(now, *self.blackout) or in_blackout(now + timedelta(minutes=self.margin_minutes),
                                                               *self.blackout)

    def wait_for_window(self, next_model: str | None = None, max_wait_s: float | None = None) -> float:
        """Ждёт, пока можно грузить ``next_model``; возвращает время ожидания в секундах.

        Raises:
            TimeoutError: если окно не наступило за ``max_wait_s``.
        """
        started = self.clock()
        idle_since: datetime | None = None
        announced = ""
        while True:
            now = self.clock()
            waited = (now - started).total_seconds()
            if max_wait_s is not None and waited > max_wait_s:
                raise TimeoutError(f"окно для {next_model} не наступило за {waited:.0f} с")
            if self.near_blackout(now):
                end = blackout_end(now, self.blackout[1])
                msg = f"ночное окно Sumi до {end.strftime('%H:%M')}: ждём"
                if msg != announced:
                    self.log(msg)
                    announced = msg
                self.sleep(min(self.poll_s * 5, max(1.0, (end - now).total_seconds())))
                idle_since = None
                continue
            state = self._state()
            if state.error:
                msg = f"состояние сервера недоступно ({state.error}): ждём"
                if msg != announced:
                    self.log(msg)
                    announced = msg
                self.sleep(self.poll_s)
                continue
            foreign = []
            for m in state.loaded:
                if self._ours(m) or m == next_model:
                    continue
                deadline = self.grace_models.get(m)
                if deadline is not None and now < deadline and not state.busy_slots.get(m, 0):
                    continue                      # наш предыдущий блок, простаивает: выгружать можно сразу
                self.grace_models.pop(m, None)    # занята кем-то ещё или срок вышел — дальше как чужая
                foreign.append(m)
            busy = [m for m in foreign if state.busy_slots.get(m, 0) > 0]
            if not foreign:
                self.grace_models.clear()         # льгота — только на старт блока
                self.waited_s += waited
                return waited
            if busy:
                idle_since = None
                msg = f"занято чужой моделью {', '.join(busy)}: ждём"
                if msg != announced:
                    self.log(msg)
                    announced = msg
                self.sleep(self.poll_s)
                continue
            idle_since = idle_since or now
            idle_for = (now - idle_since).total_seconds() / 60
            if idle_for >= self.idle_minutes:
                self.grace_models.clear()
                self.waited_s += waited
                return waited
            msg = f"чужая модель {', '.join(foreign)} простаивает {idle_for:.0f} из {self.idle_minutes:.0f} мин"
            if msg != announced:
                self.log(msg)
                announced = msg
            self.sleep(self.poll_s)

    def still_ours(self, model: str) -> bool:
        """Внутри блока: загружена ли ещё наша модель (иначе кто-то запросил другую — пауза)."""
        state = self._state()
        if state.error:
            return True  # нет данных — не прерываем блок из-за сбоя служебного запроса
        foreign_busy = [m for m in state.loaded if not self._ours(m) and state.busy_slots.get(m, 0) > 0]
        return not foreign_busy and (not state.loaded or model in state.loaded or
                                     all(self._ours(m) for m in state.loaded))
