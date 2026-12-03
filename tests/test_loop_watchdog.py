"""Tests for tui_gateway.loop_watchdog — the event-loop stall watchdog."""

import asyncio
import logging
import threading
import time

import pytest

from tui_gateway import loop_watchdog as lw


@pytest.fixture(autouse=True)
def _clean_state():
    lw._last_dump_at.clear()
    lw._watchdogs.clear()
    yield
    for wd in list(lw._watchdogs.values()):
        wd.stop()
    lw._watchdogs.clear()
    lw._last_dump_at.clear()


def _stall_records(caplog):
    return [r for r in caplog.records if "event loop stalled" in r.getMessage()]


def test_blocking_sleep_on_loop_dumps_stack_once(caplog):
    """A blocking sleep on the loop thread > threshold produces exactly one
    WARNING stack dump (rate-limited), naming the loop thread and this frame."""
    caplog.set_level(logging.WARNING, logger="tui_gateway.loop_watchdog")

    async def main():
        wd = lw.start_loop_watchdog(
            stall_threshold_s=0.2, dump_interval_s=60.0,
            heartbeat_s=0.05, check_interval_s=0.05,
        )
        assert wd is not None
        assert wd.thread_id == threading.get_ident()
        time.sleep(0.8)  # the stall: nothing on the loop runs
        await asyncio.sleep(0.3)  # let the heartbeat resume → recovery
        return wd

    wd = asyncio.run(main())

    recs = _stall_records(caplog)
    assert len(recs) == 1, [r.getMessage() for r in caplog.records]
    assert wd.dumps == 1
    msg = recs[0].getMessage()
    assert recs[0].levelno == logging.WARNING
    assert "MainThread" in msg
    assert "detected by loop watchdog" in msg
    assert "time.sleep(0.8)" in msg  # innermost frame is the blocking call
    assert "innermost 25 frames" in msg
    assert any("event loop recovered" in r.getMessage() for r in caplog.records)


def test_no_dump_when_loop_is_healthy(caplog):
    caplog.set_level(logging.WARNING, logger="tui_gateway.loop_watchdog")

    async def main():
        wd = lw.start_loop_watchdog(
            stall_threshold_s=0.3, heartbeat_s=0.05, check_interval_s=0.05,
        )
        await asyncio.sleep(0.7)
        return wd

    wd = asyncio.run(main())
    assert wd.dumps == 0
    assert _stall_records(caplog) == []


def test_second_stall_dumps_again_despite_rate_limit(caplog):
    """The once-per-minute limit is per stall: after recovery a new stall
    dumps immediately."""
    caplog.set_level(logging.WARNING, logger="tui_gateway.loop_watchdog")

    async def main():
        lw.start_loop_watchdog(
            stall_threshold_s=0.2, dump_interval_s=60.0,
            heartbeat_s=0.05, check_interval_s=0.05,
        )
        time.sleep(0.5)
        await asyncio.sleep(0.3)
        time.sleep(0.5)
        await asyncio.sleep(0.3)

    asyncio.run(main())
    assert len(_stall_records(caplog)) == 2


def test_dump_is_rate_limited_within_one_stall(caplog):
    caplog.set_level(logging.WARNING, logger="tui_gateway.loop_watchdog")
    tid = threading.get_ident()
    assert lw.dump_loop_stack(tid, stalled_for_s=11.0, source="t") is True
    assert lw.dump_loop_stack(tid, stalled_for_s=21.0, source="t") is False
    assert len(_stall_records(caplog)) == 1


def test_format_thread_stack_caps_frames():
    def recurse(n):
        if n == 0:
            return lw.format_thread_stack(threading.get_ident(), max_frames=5)
        return recurse(n - 1)

    text = recurse(40)
    assert "outer frame(s) omitted" in text
    assert text.count('File "') == 5


def test_report_stall_defaults_to_main_thread(caplog):
    """The WS slow-write path calls report_stall without a watchdog running;
    it must still dump (the dashboard loop lives on the main thread)."""
    caplog.set_level(logging.WARNING, logger="tui_gateway.loop_watchdog")
    loop = asyncio.new_event_loop()
    try:
        assert lw.report_stall(loop, stalled_for_s=10.0) is True
    finally:
        loop.close()
    recs = _stall_records(caplog)
    assert len(recs) == 1
    assert "detected by ws write timeout" in recs[0].getMessage()
    assert threading.main_thread().name in recs[0].getMessage()


def test_dump_never_raises(monkeypatch):
    monkeypatch.setattr(lw.traceback, "extract_stack", lambda f: 1 / 0)
    assert "could not format stack" in lw.format_thread_stack(threading.get_ident())
    monkeypatch.setattr(lw, "format_thread_stack", lambda *a, **k: 1 / 0)
    assert lw.dump_loop_stack(threading.get_ident(), stalled_for_s=1.0, source="t") is False
    assert lw.report_stall(None, stalled_for_s=1.0) is False


def test_ws_slow_write_triggers_stack_dump(monkeypatch, caplog):
    """WSTransport.write's timeout path asks the watchdog for a dump."""
    import concurrent.futures
    from tui_gateway import ws as ws_mod

    caplog.set_level(logging.WARNING)
    monkeypatch.setattr(ws_mod, "_WS_WRITE_TIMEOUT_S", 0.01)

    class _Fut:
        def result(self, timeout=None):
            raise concurrent.futures.TimeoutError()

    import agent.async_utils as au
    monkeypatch.setattr(au, "safe_schedule_threadsafe", lambda coro, loop: (coro.close(), _Fut())[1])

    loop = asyncio.new_event_loop()
    try:
        class FakeWS:
            async def send_text(self, s):
                pass
        t = ws_mod.WSTransport(FakeWS(), loop, peer="test")
        result = {}
        th = threading.Thread(target=lambda: result.setdefault("ok", t.write({"a": 1})))
        th.start(); th.join(5)
    finally:
        loop.close()
    assert result["ok"] is True
    assert any("ws write slow" in r.getMessage() for r in caplog.records)
    assert len(_stall_records(caplog)) == 1
