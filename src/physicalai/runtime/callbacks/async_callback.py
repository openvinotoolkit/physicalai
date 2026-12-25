# Copyright (C) 2025-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Background-thread callback wrapper."""

from __future__ import annotations

import contextlib
import dataclasses
import logging
import threading
import time
from collections import deque
from typing import TYPE_CHECKING, Any

from physicalai.capture.frame import Frame
from physicalai.config import export_config

if TYPE_CHECKING:
    from physicalai.runtime.events import InferenceEvent, LifecycleEvent, MetricsEvent, TickEvent

logger = logging.getLogger(__name__)

_CLOSE_TIMEOUT_S = 5.0
_QUEUE_POLL_INTERVAL_S = 0.001


@export_config(class_path="physicalai.runtime.AsyncCallback")
class AsyncCallback:
    """Wraps a callback so all hooks run on a dedicated background thread.

    The control loop takes two short locks and appends to a deque per event. On
    overflow, oldest events are dropped.
    """

    _ACTION_HOOKS = ("on_action_ready", "on_action_sent")

    def __init__(self, inner: Any, max_queue: int = 1024) -> None:  # noqa: D107, ANN401
        if max_queue <= 0:
            msg = f"max_queue must be positive, got {max_queue}"
            raise ValueError(msg)
        dropped = [h for h in self._ACTION_HOOKS if hasattr(inner, h)]
        if dropped:
            msg = (
                f"{type(inner).__name__} defines action hooks {dropped} which "
                "AsyncCallback does not forward (use synchronous attachment instead)"
            )
            raise TypeError(msg)
        self._inner = inner
        self._max_queue = max_queue
        self._queue: deque[tuple[str, Any]] = deque(maxlen=max_queue)
        self._queue_lock = threading.Lock()
        self._close_lock = threading.Lock()
        self._stop = threading.Event()
        self._has_work = threading.Event()
        self._closed = False
        self._worker_exited = False
        self._inner_closed = False
        self._flush_waiters: set[threading.Event] = set()
        self._thread = threading.Thread(target=self._worker, name="AsyncCallbackWorker", daemon=True)
        self._thread.start()

    def on_tick(self, event: TickEvent) -> None:
        """Enqueue tick event, copying borrowed frame buffers to prevent dangling SHM refs.

        Zero-copy SharedCamera frames are views into iceoryx2 shared memory that become
        invalid on the next read_latest() call. Since the background worker may process
        this event after the next tick, borrowed frames are replaced with owned copies
        before enqueuing.
        """
        camera_frames = event.camera_frames
        if any(not f.data.flags.owndata for f in camera_frames.values()):
            copied = {
                name: Frame(data=f.data.copy(), timestamp=f.timestamp, sequence=f.sequence)
                if not f.data.flags.owndata
                else f
                for name, f in camera_frames.items()
            }
            event = dataclasses.replace(event, camera_frames=copied)
        self._enqueue("on_tick", event)

    def on_inference(self, event: InferenceEvent) -> None:
        """Enqueue inference event for background processing."""
        self._enqueue("on_inference", event)

    def on_lifecycle(self, event: LifecycleEvent) -> None:
        """Enqueue lifecycle event for background processing."""
        self._enqueue("on_lifecycle", event)

    def on_metrics(self, event: MetricsEvent) -> None:
        """Enqueue metrics event for background processing."""
        self._enqueue("on_metrics", event)

    def close(self) -> None:
        """Drain queued events, stop the worker, and close the inner callback."""
        with self._close_lock:
            if self._closed:
                return
            self._closed = True
        deadline = time.monotonic() + _CLOSE_TIMEOUT_S
        flushed = False
        try:
            flushed = self._flush_until(deadline)
        finally:
            if not flushed:
                dropped = self._discard_queue()
                logger.warning(
                    "Async callback did not flush within %.1fs; dropped %d queued events",
                    _CLOSE_TIMEOUT_S,
                    dropped,
                )
            with self._close_lock:
                caller_owns_close = not self._inner_closed and (self._worker_exited or flushed)
                if caller_owns_close:
                    self._inner_closed = True
            self._stop.set()
            self._has_work.set()
            self._thread.join(timeout=max(0.0, deadline - time.monotonic()))
            if caller_owns_close:
                close_fn = getattr(self._inner, "close", None)
                if close_fn is not None:
                    close_fn()

    def flush(self) -> None:
        """Wait until all events queued before this call are delivered."""
        if not self._flush_until(time.monotonic() + _CLOSE_TIMEOUT_S):
            logger.warning("Async callback did not flush within %.1fs", _CLOSE_TIMEOUT_S)

    def _flush_until(self, deadline: float) -> bool:
        if not self._thread.is_alive():
            return True
        done = threading.Event()
        registered = False
        while self._thread.is_alive():
            with self._queue_lock:
                if len(self._queue) < self._max_queue:
                    self._queue.append(("_flush", done))
                    self._flush_waiters.add(done)
                    registered = True
                    break
            if time.monotonic() >= deadline:
                return False
            time.sleep(_QUEUE_POLL_INTERVAL_S)
        else:
            return True
        self._has_work.set()
        if not done.wait(timeout=max(0.0, deadline - time.monotonic())):
            if registered:
                with self._queue_lock:
                    self._flush_waiters.discard(done)
                    with contextlib.suppress(ValueError):
                        self._queue.remove(("_flush", done))
            return False
        return True

    def _discard_queue(self) -> int:
        with self._queue_lock:
            dropped = sum(1 for method, _ in self._queue if method != "_flush")
            self._queue.clear()
            waiters = list(self._flush_waiters)
            self._flush_waiters.clear()
        for waiter in waiters:
            waiter.set()
        return dropped

    def _enqueue(self, method: str, event: Any) -> None:  # noqa: ANN401
        with self._close_lock:
            if self._closed:
                return
            with self._queue_lock:
                self._queue.append((method, event))
        self._has_work.set()

    def _pop_queued(self) -> tuple[str, Any] | None:
        with self._queue_lock:
            if not self._queue:
                return None
            return self._queue.popleft()

    def _call_hook(self, method: str, *args: Any) -> None:  # noqa: ANN401
        fn = getattr(self._inner, method, None)
        if fn is None:
            return
        try:
            fn(*args)
        except Exception:
            logger.exception("AsyncCallback inner %r.%s failed", self._inner, method)

    def _finish_worker(self) -> None:
        with self._close_lock:
            self._worker_exited = True
            worker_owns_close = self._closed and not self._inner_closed
            if worker_owns_close:
                self._inner_closed = True
        if worker_owns_close:
            self._call_hook("close")

    def _worker(self) -> None:
        try:
            while not self._stop.is_set():
                self._has_work.wait()
                self._has_work.clear()
                while not self._stop.is_set():
                    item = self._pop_queued()
                    if item is None:
                        break
                    method, event = item
                    if method == "_flush":
                        self._call_hook("flush")
                        with self._queue_lock:
                            self._flush_waiters.discard(event)
                        event.set()
                    else:
                        self._call_hook(method, event)
        finally:
            self._finish_worker()
