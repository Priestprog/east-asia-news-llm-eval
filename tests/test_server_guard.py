"""Ожидание свободного окна на общем сервере моделей (code.eval.server_guard)."""

from datetime import datetime, timedelta

import pytest

from code.eval.server_guard import MOSCOW, ServerGuard, ServerState, blackout_end, in_blackout


class FakeClock:
    def __init__(self, start: datetime) -> None:
        self.now = start

    def __call__(self) -> datetime:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.now += timedelta(seconds=seconds)


def guard(states, start, **kw):
    clock = FakeClock(start)
    seq = iter(states)
    last = {"s": None}

    def fetch():
        try:
            last["s"] = next(seq)
        except StopIteration:
            pass
        return last["s"]

    g = ServerGuard(base_url="http://x/v1", api_key=None, our_models=["ours"], idle_minutes=5, poll_s=60,
                    log=lambda m: None, clock=clock, sleep=clock.sleep, fetch=fetch, **kw)
    return g, clock


def test_blackout_window():
    assert in_blackout(datetime(2026, 11, 22, 0, 30, tzinfo=MOSCOW))
    assert in_blackout(datetime(2026, 11, 22, 3, 59, tzinfo=MOSCOW))
    assert not in_blackout(datetime(2026, 11, 22, 4, 0, tzinfo=MOSCOW))
    assert not in_blackout(datetime(2026, 11, 21, 23, 59, tzinfo=MOSCOW))
    end = blackout_end(datetime(2026, 11, 22, 1, 0, tzinfo=MOSCOW))
    assert (end.hour, end.day) == (4, 22)


def test_blackout_margin_starts_window_early():
    """Запас: за ``margin_minutes`` до полуночи новые запросы уже не отправляются (начатые успеют завершиться)."""
    g, _ = guard([ServerState(loaded=[])], datetime(2026, 11, 22, 23, 46, tzinfo=MOSCOW), margin_minutes=15)
    assert g.near_blackout()
    g2, _ = guard([ServerState(loaded=[])], datetime(2026, 11, 22, 23, 44, tzinfo=MOSCOW), margin_minutes=15)
    assert not g2.near_blackout()
    g3, _ = guard([ServerState(loaded=[])], datetime(2026, 11, 23, 4, 0, tzinfo=MOSCOW), margin_minutes=15)
    assert not g3.near_blackout()
    g4, _ = guard([ServerState(loaded=[])], datetime(2026, 11, 22, 23, 50, tzinfo=MOSCOW))
    assert not g4.near_blackout()                         # без запаса — прежнее окно 00:00–04:00


def test_waits_out_blackout_margin():
    g, clock = guard([ServerState(loaded=[])], datetime(2026, 11, 22, 23, 50, tzinfo=MOSCOW), margin_minutes=15)
    waited = g.wait_for_window("ours")
    assert clock.now.astimezone(MOSCOW).hour >= 4 and clock.now.astimezone(MOSCOW).day == 23
    assert waited >= 4 * 3600


def test_free_server_returns_immediately():
    g, _ = guard([ServerState(loaded=[])], datetime(2026, 11, 22, 10, 0, tzinfo=MOSCOW))
    assert g.wait_for_window("ours") == 0


def test_our_model_loaded_is_fine_even_if_busy():
    g, _ = guard([ServerState(loaded=["ours"], busy_slots={"ours": 4})], datetime(2026, 11, 22, 10, 0, tzinfo=MOSCOW))
    assert g.wait_for_window("ours") == 0


def test_waits_for_busy_foreign_model_then_idle_period():
    busy = ServerState(loaded=["theirs"], busy_slots={"theirs": 2})
    idle = ServerState(loaded=["theirs"], busy_slots={"theirs": 0})
    g, clock = guard([busy, busy, idle, idle, idle, idle, idle, idle, idle], datetime(2026, 11, 22, 10, 0, tzinfo=MOSCOW))
    waited = g.wait_for_window("ours")
    # две минуты занятости + не меньше пяти минут простоя
    assert waited >= 7 * 60


def test_waits_out_blackout():
    g, clock = guard([ServerState(loaded=[])], datetime(2026, 11, 22, 1, 0, tzinfo=MOSCOW))
    waited = g.wait_for_window("ours")
    assert clock.now.astimezone(MOSCOW).hour >= 4
    assert waited >= 3 * 3600


def test_max_wait_raises():
    busy = ServerState(loaded=["theirs"], busy_slots={"theirs": 1})
    g, _ = guard([busy] * 100, datetime(2026, 11, 22, 10, 0, tzinfo=MOSCOW))
    with pytest.raises(TimeoutError):
        g.wait_for_window("ours", max_wait_s=600)


def test_still_ours_detects_foreign_busy_model():
    g, _ = guard([ServerState(loaded=["theirs"], busy_slots={"theirs": 1})], datetime(2026, 11, 22, 10, 0, tzinfo=MOSCOW))
    assert not g.still_ours("ours")
    g2, _ = guard([ServerState(loaded=["ours"], busy_slots={"ours": 3})], datetime(2026, 11, 22, 10, 0, tzinfo=MOSCOW))
    assert g2.still_ours("ours")


# ------------------------------------------------------------------ модель нашего предыдущего блока (grace_models)

START = datetime(2026, 11, 24, 10, 0, tzinfo=MOSCOW)
PREV_IDLE = ServerState(loaded=["prev"], busy_slots={"prev": 0})
PREV_BUSY = ServerState(loaded=["prev"], busy_slots={"prev": 2})


def test_idle_grace_model_is_evicted_at_block_start():
    g, _ = guard([PREV_IDLE], START, grace_models={"prev": START + timedelta(minutes=3)})
    assert g.wait_for_window("ours") == 0
    assert g.grace_models == {}                                   # льгота только на старт блока


def test_busy_grace_model_is_foreign():
    """Наши запросы к прошлой модели закончились; занятые слоты — чужие запросы: ждём простоя как у чужой модели."""
    g, _ = guard([PREV_BUSY] + [PREV_IDLE] * 10, START, grace_models={"prev": START + timedelta(minutes=3)})
    assert g.wait_for_window("ours") >= 5 * 60


def test_expired_grace_model_is_foreign():
    g, _ = guard([PREV_IDLE] * 10, START, grace_models={"prev": START - timedelta(seconds=1)})
    assert g.wait_for_window("ours") >= 5 * 60


def test_grace_model_is_foreign_inside_block_and_after_pause():
    states = [PREV_IDLE, PREV_BUSY] + [PREV_IDLE] * 10
    g, _ = guard(states, START, grace_models={"prev": START + timedelta(minutes=3)})
    assert g.wait_for_window("ours") == 0                          # старт блока: прошлая модель простаивает
    assert not g.still_ours("ours")                                # коллега загрузил её и генерирует — пауза
    assert g.wait_for_window("ours") >= 5 * 60                     # после паузы льготы нет: ждём простоя
