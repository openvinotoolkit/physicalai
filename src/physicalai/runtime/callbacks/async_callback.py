# Copyright (C) 2025-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Background-thread callback wrapper."""

from __future__ import annotations

import dataclasses
import logging
import threading
import time
from collections import deque
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

from jsonargparse import Namespace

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
        if isinstance(inner, Mapping | Namespace):
            msg = "AsyncCallback.inner was not instantiated. Check class_path and init_args."
            raise TypeError(msg)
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
        self._thread = threading.Thread(target=self._worker, name="AsyncCallbackWorker", daemon=True)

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
        try:
            self._flush_until(deadline)
        finally:
            self._stop.set()
            self._has_work.set()
            if self._thread.ident is not None:
                self._thread.join(timeout=max(0.0, deadline - time.monotonic()))
            close_fn = getattr(self._inner, "close", None)
            if close_fn is not None:
                close_fn()

    def flush(self) -> None:
        """Wait until all events queued before this call are delivered."""
        self._flush_until(time.monotonic() + _CLOSE_TIMEOUT_S)

    def _flush_until(self, deadline: float) -> None:
        if not self._thread.is_alive():
            return
        done = threading.Event()
        while self._thread.is_alive():
            with self._queue_lock:
                if len(self._queue) < self._max_queue:
                    self._queue.append(("_flush", done))
                    break
            if time.monotonic() >= deadline:
                logger.warning("Async callback did not flush within %.1fs", _CLOSE_TIMEOUT_S)
                return
            time.sleep(_QUEUE_POLL_INTERVAL_S)
        else:
            return
        self._has_work.set()
        if not done.wait(timeout=max(0.0, deadline - time.monotonic())):
            logger.warning("Async callback did not flush within %.1fs", _CLOSE_TIMEOUT_S)

    def _enqueue(self, method: str, event: Any) -> None:  # noqa: ANN401
        with self._close_lock:
            if self._closed:
                return
            # A later callback can fail construction before the runtime owns this worker.
            if self._thread.ident is None:
                self._thread.start()
            with self._queue_lock:
                self._queue.append((method, event))
        self._has_work.set()

    def _worker(self) -> None:
        while not self._stop.is_set():
            self._has_work.wait()
            self._has_work.clear()
            while True:
                with self._queue_lock:
                    if not self._queue:
                        break
                    method, event = self._queue.popleft()
                if method == "_flush":
                    flush_fn = getattr(self._inner, "flush", None)
                    if flush_fn is not None:
                        try:
                            flush_fn()
                        except Exception:
                            logger.exception("AsyncCallback inner %r.flush failed", self._inner)
                    event.set()
                    continue
                fn = getattr(self._inner, method, None)
                if fn is not None:
                    try:
                        fn(event)
                    except Exception:
                        logger.exception("AsyncCallback inner %r.%s failed", self._inner, method)
