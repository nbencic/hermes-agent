"""Dashboard boot work that was moved off the startup path."""

from __future__ import annotations

import logging
import threading

import pytest


def test_desktop_cron_ticker_waits_before_first_tick(monkeypatch):
    import cron.scheduler as scheduler
    from hermes_cli import web_server

    ticks = []
    monkeypatch.setattr(scheduler, "tick", lambda **_k: ticks.append(1))
    stop = threading.Event()
    thread = threading.Thread(
        target=web_server._start_desktop_cron_ticker,
        args=(stop,),
        kwargs={"interval": 3600, "first_tick_delay": 0.3},
        daemon=True,
    )
    thread.start()
    thread.join(0.1)
    assert ticks == []  # still inside the first-tick delay
    thread.join(1.0)
    assert ticks == [1]
    stop.set()
    thread.join(2.0)
    assert not thread.is_alive()


def test_desktop_cron_ticker_stops_during_delay_without_ticking(monkeypatch):
    import cron.scheduler as scheduler
    from hermes_cli import web_server

    ticks = []
    monkeypatch.setattr(scheduler, "tick", lambda **_k: ticks.append(1))
    stop = threading.Event()
    stop.set()
    web_server._start_desktop_cron_ticker(stop, interval=3600, first_tick_delay=30)
    assert ticks == []


def test_boot_timing_line_lists_every_stage(monkeypatch, caplog):
    import hermes_cli.main as main_mod

    t0 = main_mod._MAIN_IMPORT_STARTED
    marks = [("cli", t0 + 0.1), ("server deps", t0 + 0.2), ("plugins", t0 + 0.5), ("server import", t0 + 0.6)]
    monkeypatch.setattr(main_mod._boot_clock, "perf_counter", lambda: t0 + 0.65)
    with caplog.at_level(logging.INFO, logger=main_mod.logger.name):
        main_mod._log_dashboard_boot_timings(marks)
    line = next(r.getMessage() for r in caplog.records if "dashboard boot" in r.getMessage())
    assert line.startswith("dashboard boot: ready 650ms after CLI import")
    for part in ("cli 100ms", "server deps 100ms", "plugins 300ms", "server import 100ms", "bind 50ms"):
        assert part in line


def test_after_ready_starts_background_warmup_and_never_raises(monkeypatch):
    import hermes_cli.main as main_mod

    started = []

    class FakeThread:
        def __init__(self, target, name, daemon):
            started.append((target, name, daemon))

        def start(self):
            pass

    monkeypatch.setattr(main_mod.threading, "Thread", FakeThread)
    monkeypatch.setattr(main_mod, "_log_dashboard_boot_timings", lambda _m: (_ for _ in ()).throw(RuntimeError("x")))
    main_mod._dashboard_after_ready([])
    assert started == [(main_mod._dashboard_background_warmup, "dashboard-warmup", True)]


def test_background_warmup_syncs_skills_then_prewarms(monkeypatch):
    import hermes_cli.main as main_mod

    order = []
    monkeypatch.setattr(main_mod, "_sync_bundled_skills_quietly", lambda: order.append("skills"))
    monkeypatch.setattr(main_mod._boot_clock, "sleep", lambda s: order.append(("sleep", s)))
    main_mod._dashboard_background_warmup()
    assert order == ["skills", ("sleep", main_mod._AGENT_PREWARM_DELAY_S)]


def test_cmd_dashboard_defers_skills_sync_to_on_ready(monkeypatch):
    """cmd_dashboard must not sync skills before the server starts; it hands
    start_server an on_ready hook instead."""
    import sys
    import types

    import hermes_cli.main as main_mod

    monkeypatch.setattr("hermes_cli.profiles.get_active_profile_name", lambda: "default")
    monkeypatch.setenv("HERMES_WEB_DIST", "/nonexistent")
    synced = []
    monkeypatch.setattr(main_mod, "_sync_bundled_skills_quietly", lambda: synced.append(1))
    monkeypatch.setitem(sys.modules, "fastapi", types.SimpleNamespace())
    monkeypatch.setitem(sys.modules, "uvicorn", types.SimpleNamespace())
    monkeypatch.setitem(sys.modules, "hermes_logging", types.SimpleNamespace(setup_logging=lambda **_k: None))
    monkeypatch.setitem(sys.modules, "hermes_cli.plugins", types.SimpleNamespace(discover_plugins=lambda: None))
    monkeypatch.setattr("hermes_cli.mcp_startup.start_background_mcp_discovery", lambda **_k: None)
    seen = {}
    monkeypatch.setitem(
        sys.modules, "hermes_cli.web_server",
        types.SimpleNamespace(start_server=lambda **kw: seen.update(kw)),
    )
    args = types.SimpleNamespace(
        status=False, stop=False, isolated=False, open_profile="", host="127.0.0.1",
        port=0, no_open=True, insecure=False, skip_build=False,
    )
    main_mod.cmd_dashboard(args)
    assert synced == []
    assert callable(seen.get("on_ready"))
