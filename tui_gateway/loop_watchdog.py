"""Event-loop stall watchdog.

The dashboard backend runs FastAPI/uvicorn on the main thread's asyncio
loop while the agent runs on worker threads.  When a coroutine blocks the
loop (a synchronous directory walk, a GIL-heavy loop, a stuck subprocess
read), the websocket layer notices only indirectly: ``WSTransport.write``
times out and logs ``ws write slow (loop stalled >10s)``.  That told us the
loop was wedged for over an hour on 2026-12-02 but never *where*.

This module makes the next stall self-diagnosing:

* :func:`start_loop_watchdog` schedules a one-second heartbeat on the loop
  and starts a daemon thread that checks it.  When the heartbeat is older
  than ``stall_threshold_s`` the thread dumps the loop thread's Python
  stack (innermost ``MAX_FRAMES`` frames) at WARNING, so it lands in
  ``~/.hermes/logs/agent.log``.  The dump is rate-limited to once per
  ``dump_interval_s`` per stall; a recovery line is logged once the loop
  breathes again.
* :func:`report_stall` offers the same rate-limited dump to code that
  detects a stall on its own (the WS slow-write path), so the owning
  frames are recorded even when the watchdog thread is not running.

Everything here is best-effort: the dump path never raises.
"""

from __future__ import annotations

import asyncio
import logging
import sys
import threading
import time
import traceback
from typing import Optional

_log = logging.getLogger(__name__)

MAX_FRAMES = 25
DEFAULT_STALL_THRESHOLD_S = 10.0
DEFAULT_DUMP_INTERVAL_S = 60.0
DEFAULT_HEARTBEAT_S = 1.0

# Rate-limit state shared by the watchdog thread and report_stall().
_dump_lock = threading.Lock()
_last_dump_at: dict[int, float] = {}  # loop thread id -> monotonic time of last dump


def format_thread_stack(thread_id: int, max_frames: int = MAX_FRAMES) -> str:
    """Return the innermost ``max_frames`` frames of ``thread_id``'s stack.

    Mirrors the shape used by the gateway's terminating-signal handler in
    :mod:`tui_gateway.entry` (``sys._current_frames`` + ``traceback``).
    Returns a short placeholder instead of raising when the thread is gone.
    """
    try:
        frame = sys._current_frames().get(thread_id)
    except Exception as exc:  # pragma: no cover - defensive
        return f"  <could not read frames: {type(exc).__name__}: {exc}>\n"
    if frame is None:
        return "  <thread has no live frame>\n"
    try:
        summary = traceback.extract_stack(frame)
        total = len(summary)
        if total > max_frames:
            summary = summary[-max_frames:]
        text = "".join(traceback.format_list(summary))
        if total > max_frames:
            text = f"  ... {total - max_frames} outer frame(s) omitted ...\n" + text
        return text
    except Exception as exc:  # pragma: no cover - defensive
        return f"  <could not format stack: {type(exc).__name__}: {exc}>\n"


def _thread_name(thread_id: int) -> str:
    for th in threading.enumerate():
        if th.ident == thread_id:
            return th.name
    return "unknown"


def dump_loop_stack(
    thread_id: int,
    *,
    stalled_for_s: float,
    source: str,
    interval_s: float = DEFAULT_DUMP_INTERVAL_S,
) -> bool:
    """Log the loop thread's stack at WARNING, at most once per ``interval_s``.

    Returns True when a dump was written, False when rate-limited.  Never
    raises.
    """
    try:
        now = time.monotonic()
        with _dump_lock:
            last = _last_dump_at.get(thread_id)
            if last is not None and now - last < interval_s:
                return False
            _last_dump_at[thread_id] = now
        stack = format_thread_stack(thread_id)
        _log.warning(
            "event loop stalled for %.1fs (detected by %s) — stack of loop "
            "thread %r (id=%d), innermost %d frames:\n%s",
            stalled_for_s, source, _thread_name(thread_id), thread_id,
            MAX_FRAMES, stack,
        )
        return True
    except Exception:
        return False


def _reset_rate_limit(thread_id: int) -> None:
    with _dump_lock:
        _last_dump_at.pop(thread_id, None)


def report_stall(
    loop: Optional[asyncio.AbstractEventLoop],
    *,
    stalled_for_s: float,
    source: str = "ws write timeout",
) -> bool:
    """Dump the stack of the thread running ``loop`` (rate-limited).

    Used by callers that detect a stall themselves, e.g. the WS slow-write
    path.  Falls back to the main thread when the loop's thread is unknown.
    Never raises.
    """
    try:
        thread_id = _loop_thread_id(loop)
        if thread_id is None:
            return False
        return dump_loop_stack(thread_id, stalled_for_s=stalled_for_s, source=source)
    except Exception:
        return False


def _loop_thread_id(loop: Optional[asyncio.AbstractEventLoop]) -> Optional[int]:
    if loop is not None:
        wd = _watchdogs.get(id(loop))
        if wd is not None:
            return wd.thread_id
    # Without a registered watchdog the best guess is the main thread: the
    # dashboard runs its loop there via asyncio.run().
    return threading.main_thread().ident


class LoopWatchdog:
    """Heartbeat-on-loop + checker thread.  See module docstring."""

    def __init__(
        self,
        loop: asyncio.AbstractEventLoop,
        *,
        stall_threshold_s: float = DEFAULT_STALL_THRESHOLD_S,
        dump_interval_s: float = DEFAULT_DUMP_INTERVAL_S,
        heartbeat_s: float = DEFAULT_HEARTBEAT_S,
        check_interval_s: Optional[float] = None,
    ) -> None:
        self.loop = loop
        self.thread_id: int = threading.get_ident()
        self.stall_threshold_s = stall_threshold_s
        self.dump_interval_s = dump_interval_s
        self.heartbeat_s = heartbeat_s
        self.check_interval_s = check_interval_s or min(1.0, heartbeat_s)
        self._last_beat = time.monotonic()
        self._stop = threading.Event()
        self._stalled = False
        self._stall_started_at: float = 0.0
        self.dumps = 0
        self._handle: Optional[asyncio.TimerHandle] = None
        self._thread = threading.Thread(
            target=self._run, name="loop-stall-watchdog", daemon=True,
        )

    # -- loop side ---------------------------------------------------------
    def _beat(self) -> None:
        self._last_beat = time.monotonic()
        if not self._stop.is_set() and not self.loop.is_closed():
            self._handle = self.loop.call_later(self.heartbeat_s, self._beat)

    def start(self) -> "LoopWatchdog":
        """Must be called from the loop's own thread."""
        self.thread_id = threading.get_ident()
        self._last_beat = time.monotonic()
        self._beat()
        self._thread.start()
        return self

    def stop(self) -> None:
        self._stop.set()
        handle, self._handle = self._handle, None
        if handle is not None:
            try:
                handle.cancel()
            except Exception:
                pass

    # -- watchdog thread side ----------------------------------------------
    def _run(self) -> None:
        while not self._stop.wait(self.check_interval_s):
            try:
                self._check()
            except Exception:
                # A broken check must never kill the thread or the server.
                pass

    def _check(self) -> None:
        age = time.monotonic() - self._last_beat
        if age > self.stall_threshold_s:
            if not self._stalled:
                self._stalled = True
                self._stall_started_at = self._last_beat
                # Fresh stall: dump right away, regardless of an older dump.
                _reset_rate_limit(self.thread_id)
            if dump_loop_stack(
                self.thread_id,
                stalled_for_s=age,
                source="loop watchdog",
                interval_s=self.dump_interval_s,
            ):
                self.dumps += 1
        elif self._stalled:
            self._stalled = False
            try:
                _log.warning(
                    "event loop recovered after stalling ~%.1fs",
                    self._last_beat - self._stall_started_at,
                )
            except Exception:
                pass


_watchdogs: dict[int, LoopWatchdog] = {}


def start_loop_watchdog(
    loop: Optional[asyncio.AbstractEventLoop] = None, **kwargs
) -> Optional[LoopWatchdog]:
    """Start a watchdog for ``loop`` (default: the running loop).

    Call from the loop's thread.  Returns None, and logs nothing, if the
    loop cannot be determined; never raises.
    """
    try:
        if loop is None:
            loop = asyncio.get_running_loop()
        existing = _watchdogs.get(id(loop))
        if existing is not None:
            return existing
        wd = LoopWatchdog(loop, **kwargs).start()
        _watchdogs[id(loop)] = wd
        return wd
    except Exception:
        _log.debug("loop watchdog not started", exc_info=True)
        return None


def stop_loop_watchdog(loop: asyncio.AbstractEventLoop) -> None:
    wd = _watchdogs.pop(id(loop), None)
    if wd is not None:
        wd.stop()
