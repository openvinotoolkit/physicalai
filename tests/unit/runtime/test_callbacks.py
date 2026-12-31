# Copyright (C) 2025-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
# ruff: noqa: ARG005, D100, D101, D102, E741, F401, I001, PLC2701, PLR2004, PLR6301, S101, SLF001, TC002, TC003

from __future__ import annotations

import json
import logging
import threading
import time
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest

from physicalai.runtime._callback_bus import _CallbackBus
from physicalai.runtime import AsyncCallback, ConsoleCallback, JsonlCallback
from physicalai.runtime.events import InferenceEvent, LifecycleEvent, TickEvent
from tests.unit.runtime.conftest import FakeRobotObservation


class TestCallbackBus:
    def _make_tick_event(self, step: int = 0) -> TickEvent:
        return TickEvent(
            session_id="test",
            step=step,
            timestamp=0.0,
            robot_state=FakeRobotObservation(joint_positions=np.zeros(3)),
            camera_frames={},
            action_sent=np.zeros(3),
            loop_duration_s=0.03,
            sleep_time_s=0.003,
            stale_obs=False,
        )

    def _make_inference_event(self) -> InferenceEvent:
        return InferenceEvent(
            session_id="test",
            timestamp=0.0,
            latency_s=0.1,
            offset=3,
            chunk=np.zeros((10, 3)),
        )

    def _make_lifecycle_event(self, event: str = "start") -> LifecycleEvent:
        return LifecycleEvent(
            session_id="test",
            timestamp=0.0,
            event=event,
            metadata={"fps": 30},
        )

    def test_emit_tick_dispatches_to_callback(self) -> None:
        cb = MagicMock()
        bus = _CallbackBus([cb])
        event = self._make_tick_event()
        bus.emit_tick(event)
        cb.on_tick.assert_called_once_with(event)

    def test_emit_lifecycle_dispatches(self) -> None:
        cb = MagicMock()
        bus = _CallbackBus([cb])
        event = self._make_lifecycle_event()
        bus.emit_lifecycle(event)
        cb.on_lifecycle.assert_called_once_with(event)

    def test_emit_inference_queues_for_drain(self) -> None:
        cb = MagicMock()
        bus = _CallbackBus([cb])
        event = self._make_inference_event()
        bus.emit_inference(event)
        cb.on_inference.assert_not_called()
        bus.emit_tick(self._make_tick_event())
        cb.on_inference.assert_called_once_with(event)

    def test_invoke_on_action_ready_chains(self) -> None:
        cb1 = MagicMock()
        cb1.on_action_ready.return_value = np.ones(3)
        cb2 = MagicMock()
        cb2.on_action_ready.side_effect = lambda *, action, step: action

        bus = _CallbackBus([cb1, cb2])
        original = np.zeros(3)
        result = bus.invoke_on_action_ready(action=original, step=0)

        np.testing.assert_array_equal(result, np.ones(3))
        cb2.on_action_ready.assert_called_once()
        passed = cb2.on_action_ready.call_args[1]["action"]
        np.testing.assert_array_equal(passed, np.ones(3))

    def test_callback_exception_isolated(self) -> None:
        bad_cb = MagicMock()
        bad_cb.on_tick.side_effect = RuntimeError("oops")
        good_cb = MagicMock()
        bus = _CallbackBus([bad_cb, good_cb])
        bus.emit_tick(self._make_tick_event())
        good_cb.on_tick.assert_called_once()

    def test_invoke_on_action_ready_propagates_exception(self) -> None:
        bad_cb = MagicMock()
        bad_cb.on_action_ready.side_effect = RuntimeError("oops")
        good_cb = MagicMock()

        bus = _CallbackBus([bad_cb, good_cb])
        with pytest.raises(RuntimeError, match="oops"):
            bus.invoke_on_action_ready(action=np.zeros(3), step=0)

        good_cb.on_action_ready.assert_not_called()

    def test_close_calls_close_on_callbacks(self) -> None:
        cb = MagicMock()
        bus = _CallbackBus([cb])
        bus.close()
        cb.close.assert_called_once()

    def test_close_is_idempotent(self) -> None:
        cb = MagicMock()
        bus = _CallbackBus([cb])

        bus.close()
        bus.close()

        cb.close.assert_called_once()

    def test_close_attempts_all_callbacks_before_propagating_base_exception(self) -> None:
        interrupted = MagicMock()
        interrupted.close.side_effect = KeyboardInterrupt
        remaining = MagicMock()
        bus = _CallbackBus([interrupted, remaining])

        with pytest.raises(KeyboardInterrupt):
            bus.close()

        remaining.close.assert_called_once()

    def test_concurrent_close_calls_callbacks_once(self) -> None:
        entered = threading.Event()
        release = threading.Event()
        cb = MagicMock()

        def close() -> None:
            entered.set()
            assert release.wait(timeout=5.0)

        cb.close.side_effect = close
        bus = _CallbackBus([cb])
        threads = [threading.Thread(target=bus.close) for _ in range(2)]
        for thread in threads:
            thread.start()
        assert entered.wait(timeout=5.0)
        release.set()
        for thread in threads:
            thread.join(timeout=5.0)

        cb.close.assert_called_once()

    def test_missing_methods_skipped(self) -> None:
        class MinimalCallback:
            pass

        bus = _CallbackBus([MinimalCallback()])
        bus.emit_tick(self._make_tick_event())
        bus.emit_lifecycle(self._make_lifecycle_event())


class TestConsoleCallback:
    def test_throttles_output(self, capsys: pytest.CaptureFixture[str]) -> None:
        cb = ConsoleCallback(throttle_steps=5)
        for i in range(10):
            cb.on_tick(
                TickEvent(
                    session_id="t",
                    step=i,
                    timestamp=0.0,
                    robot_state=FakeRobotObservation(joint_positions=np.zeros(3)),
                    camera_frames={},
                    action_sent=np.zeros(3),
                    loop_duration_s=0.03,
                    sleep_time_s=0.003,
                    stale_obs=False,
                )
            )
        captured = capsys.readouterr()
        lines = [l for l in captured.out.strip().split("\n") if l]
        assert len(lines) == 2


class TestJsonlCallback:
    def test_writes_events(self, tmp_path: Path) -> None:
        path = tmp_path / "test.jsonl"
        cb = JsonlCallback(path)

        cb.on_tick(
            TickEvent(
                session_id="s1",
                step=0,
                timestamp=1.0,
                robot_state=FakeRobotObservation(joint_positions=np.array([0.1, 0.2])),
                camera_frames={},
                action_sent=np.array([0.3, 0.4]),
                loop_duration_s=0.03,
                sleep_time_s=0.003,
                stale_obs=False,
            )
        )
        cb.on_lifecycle(
            LifecycleEvent(
                session_id="s1",
                timestamp=1.0,
                event="start",
                metadata={"fps": 30},
            )
        )
        cb.close()

        lines = path.read_text().strip().split("\n")
        assert len(lines) == 2
        tick_record = json.loads(lines[0])
        assert tick_record["type"] == "tick"
        assert tick_record["step"] == 0
        lifecycle_record = json.loads(lines[1])
        assert lifecycle_record["type"] == "lifecycle"
        assert lifecycle_record["event"] == "start"


class TestAsyncCallback:
    def test_dispatches_events_asynchronously(self) -> None:
        inner = MagicMock(spec=["on_tick", "on_inference", "on_lifecycle", "close"])
        called = threading.Event()
        inner.on_lifecycle.side_effect = lambda e: called.set()
        cb = AsyncCallback(inner, max_queue=64)
        event = LifecycleEvent(session_id="t", timestamp=0.0, event="start", metadata={})
        cb.on_lifecycle(event)
        assert called.wait(timeout=2.0), "on_lifecycle not called within timeout"
        inner.on_lifecycle.assert_called_once_with(event)
        cb.close()

    def test_close_joins_thread(self) -> None:
        inner = MagicMock(spec=["on_tick", "on_inference", "on_lifecycle", "close"])
        cb = AsyncCallback(inner)
        cb.close()
        assert not cb._thread.is_alive()
        inner.close.assert_called_once()

    def test_concurrent_close_closes_inner_once(self) -> None:
        inner = MagicMock(spec=["close"])
        cb = AsyncCallback(inner)
        threads = [threading.Thread(target=cb.close) for _ in range(2)]

        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=5.0)

        inner.close.assert_called_once()

    def _lifecycle(self, tag: object) -> LifecycleEvent:
        return LifecycleEvent(session_id="t", timestamp=0.0, event=str(tag), metadata={})

    @pytest.fixture
    def sync(self):
        class Sync:
            def __init__(self) -> None:
                self.releases: list[threading.Event] = []
                self.threads: list[threading.Thread] = []
                self.workers: list[threading.Thread] = []

            def release_all(self) -> None:
                for event in self.releases:
                    event.set()

        s = Sync()
        yield s
        s.release_all()
        for worker in s.workers:
            worker.join(timeout=5.0)
        for thread in s.threads:
            thread.join(timeout=5.0)

    class _TrackingInner:
        def __init__(self, sync, *, raise_on_close: bool = False, block_first: bool = False) -> None:
            self.entered = threading.Event()
            self.release = threading.Event()
            self._block_first = block_first
            sync.releases.append(self.release)
            self.close_started = threading.Event()
            self.close_done = threading.Event()
            self.delivered: list = []
            self.after_close: list[str] = []
            self.close_count = 0
            self.close_thread: int | None = None
            self.overlap = False
            self._active = 0
            self._lock = threading.Lock()
            self._raise_on_close = raise_on_close

        def _enter(self, method: str) -> None:
            with self._lock:
                self._active += 1
                if self.close_started.is_set():
                    self.after_close.append(method)
                if self.close_count:
                    self.overlap = True

        def _exit(self) -> None:
            with self._lock:
                self._active -= 1

        def on_lifecycle(self, event: LifecycleEvent) -> None:
            self._enter("on_lifecycle")
            try:
                self.delivered.append(event.event)
                if self._block_first and not self.entered.is_set():
                    self.entered.set()
                    assert self.release.wait(timeout=5.0)
            finally:
                self._exit()

        def flush(self) -> None:
            self._enter("flush")
            try:
                pass
            finally:
                self._exit()

        def close(self) -> None:
            with self._lock:
                self.close_started.set()
                if self._active:
                    self.overlap = True
                self.close_count += 1
                self.close_thread = threading.get_ident()
            self.close_done.set()
            if self._raise_on_close:
                msg = "close failed"
                raise RuntimeError(msg)

    def test_close_does_not_deliver_after_inner_close(self, sync, monkeypatch, caplog) -> None:
        monkeypatch.setattr("physicalai.runtime.callbacks.async_callback._CLOSE_TIMEOUT_S", 0.1)
        inner = self._TrackingInner(sync, block_first=True)
        cb = AsyncCallback(inner, max_queue=64)
        sync.workers.append(cb._thread)

        with caplog.at_level(logging.WARNING):
            cb.on_lifecycle(self._lifecycle("blocking"))
            assert inner.entered.wait(timeout=5.0)
            for i in range(10):
                cb.on_lifecycle(self._lifecycle(i))
            close_thread = threading.Thread(target=cb.close)
            sync.threads.append(close_thread)
            close_thread.start()
            close_thread.join(timeout=2.0)
            assert not close_thread.is_alive(), "close() blocked on a hung callback"
            assert not inner.close_started.is_set()
            assert not inner.close_done.is_set()
            inner.release.set()

        assert inner.close_done.wait(timeout=5.0)
        cb._thread.join(timeout=5.0)
        assert inner.close_count == 1
        assert inner.close_thread == cb._thread.ident
        assert not inner.overlap
        assert inner.after_close == []
        assert inner.delivered == ["blocking"]
        assert "dropped 10" in caplog.text

    def test_flush_waiters_released_on_timeout(self, sync, monkeypatch, caplog) -> None:
        monkeypatch.setattr("physicalai.runtime.callbacks.async_callback._CLOSE_TIMEOUT_S", 0.2)
        inner = self._TrackingInner(sync, block_first=True)
        cb = AsyncCallback(inner, max_queue=64)
        sync.workers.append(cb._thread)

        with caplog.at_level(logging.WARNING):
            cb.on_lifecycle(self._lifecycle("blocking"))
            assert inner.entered.wait(timeout=5.0)
            close_thread = threading.Thread(target=cb.close)
            sync.threads.append(close_thread)
            close_thread.start()
            flush_threads = [threading.Thread(target=cb._flush_until, args=(time.monotonic() + 5.0,)) for _ in range(2)]
            sync.threads.extend(flush_threads)
            for thread in flush_threads:
                thread.start()
            close_thread.join(timeout=3.0)
            assert not close_thread.is_alive()
            for thread in flush_threads:
                thread.join(timeout=3.0)
                assert not thread.is_alive(), "flush waiter was not released on shutdown"
            inner.release.set()

        assert inner.close_done.wait(timeout=5.0)
        cb._thread.join(timeout=5.0)
        assert inner.close_count == 1
        assert not inner.overlap
        assert inner.after_close == []
        assert len(caplog.records) == 1, caplog.text
        assert "dropped 0" in caplog.text

    def test_normal_drain_and_caller_owned_close(self, sync, monkeypatch, caplog) -> None:
        monkeypatch.setattr("physicalai.runtime.callbacks.async_callback._CLOSE_TIMEOUT_S", 0.5)
        inner = self._TrackingInner(sync)
        cb = AsyncCallback(inner, max_queue=64)
        sync.workers.append(cb._thread)

        with caplog.at_level(logging.WARNING):
            for i in range(10):
                cb.on_lifecycle(self._lifecycle(i))
            cb.close()

        assert inner.delivered == [str(i) for i in range(10)]
        assert inner.close_count == 1
        assert inner.close_thread == threading.get_ident()
        assert not inner.overlap
        assert inner.after_close == []
        assert caplog.records == []

    def test_inner_close_exception_propagates_on_normal_path(self, sync) -> None:
        inner = self._TrackingInner(sync, raise_on_close=True)
        cb = AsyncCallback(inner, max_queue=64)
        sync.workers.append(cb._thread)

        with pytest.raises(RuntimeError, match="close failed"):
            cb.close()

        assert inner.close_count == 1
        assert inner.close_thread == threading.get_ident()

    def test_concurrent_close_while_callback_blocked(self, sync, monkeypatch) -> None:
        monkeypatch.setattr("physicalai.runtime.callbacks.async_callback._CLOSE_TIMEOUT_S", 0.1)
        inner = self._TrackingInner(sync, block_first=True)
        cb = AsyncCallback(inner, max_queue=64)
        sync.workers.append(cb._thread)

        cb.on_lifecycle(self._lifecycle("blocking"))
        assert inner.entered.wait(timeout=5.0)
        threads = [threading.Thread(target=cb.close) for _ in range(3)]
        sync.threads.extend(threads)
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=2.0)
            assert not thread.is_alive()
        assert not inner.close_started.is_set()
        inner.release.set()

        assert inner.close_done.wait(timeout=5.0)
        cb._thread.join(timeout=5.0)
        assert inner.close_count == 1
        assert not inner.overlap
        assert inner.after_close == []

    def test_worker_exits_before_caller_claims_ownership(self, sync) -> None:
        inner = self._TrackingInner(sync)
        cb = AsyncCallback(inner, max_queue=64)
        sync.workers.append(cb._thread)

        cb._stop.set()
        cb._has_work.set()
        cb._thread.join(timeout=5.0)
        assert not cb._thread.is_alive()
        cb.close()

        assert inner.close_count == 1
        assert inner.close_thread == threading.get_ident()
        assert not inner.overlap
