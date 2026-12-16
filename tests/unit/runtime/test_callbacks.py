# Copyright (C) 2025-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
# ruff: noqa: ARG005, D100, D101, D102, E741, F401, I001, PLC2701, PLR2004, PLR6301, S101, SLF001, TC002, TC003

from __future__ import annotations

import json
import threading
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

    def test_next_run_starts_timing_afresh(
        self,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        clock = _Clock()
        monkeypatch.setattr("physicalai.runtime.callbacks.console.time", clock)
        cb = ConsoleCallback(throttle_steps=10)

        cb.on_lifecycle(_lifecycle("start"))
        for step in range(31):
            clock.now = step * 0.1
            cb.on_tick(_tick(step))
        capsys.readouterr()

        cb.on_lifecycle(_lifecycle("start"))
        for step in range(11):
            clock.now = 100.0 + step * 0.1
            cb.on_tick(_tick(step))

        assert _report_lines(capsys.readouterr().out) == [
            "[   0.0s] step=0 hz=0 loop=30.0ms",
            "[   1.0s] step=10 hz=10 loop=30.0ms",
        ]

    def test_tick_from_a_new_session_starts_timing_afresh_without_a_start_event(
        self,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        clock = _Clock()
        monkeypatch.setattr("physicalai.runtime.callbacks.console.time", clock)
        cb = ConsoleCallback(throttle_steps=10)

        for step in range(31):
            clock.now = step * 0.1
            cb.on_tick(_tick(step, session_id="run1"))
        capsys.readouterr()

        # The second run's start event and first ticks never arrive, e.g. dropped by a full AsyncCallback queue.
        for step in range(5, 21):
            clock.now = 100.0 + step * 0.1
            cb.on_tick(_tick(step, session_id="run2"))

        assert _report_lines(capsys.readouterr().out) == [
            "[   0.5s] step=10 hz=10 loop=30.0ms",
            "[   1.5s] step=20 hz=10 loop=30.0ms",
        ]

    @pytest.mark.parametrize(
        ("event", "reset"),
        [
            ("start", True),
            ("stop_requested", False),
            ("connection_lost", False),
            ("obs_error", False),
            ("send_error", False),
            ("shutdown", False),
        ],
    )
    def test_resets_only_on_start(
        self,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
        event: str,
        *,
        reset: bool,
    ) -> None:
        clock = _Clock()
        monkeypatch.setattr("physicalai.runtime.callbacks.console.time", clock)
        cb = ConsoleCallback(throttle_steps=10)
        cb.on_tick(_tick(0))
        capsys.readouterr()

        clock.now = 5.0
        cb.on_lifecycle(_lifecycle(event))
        cb.on_tick(_tick(0))

        assert _report_lines(capsys.readouterr().out)[0].startswith("[   0.0s]" if reset else "[   5.0s]")


class _Clock:
    """Stand-in for the ``time`` module with a settable ``monotonic()``."""

    def __init__(self) -> None:
        self.now = 0.0

    def monotonic(self) -> float:
        return self.now


def _tick(step: int, session_id: str = "t") -> TickEvent:
    return TickEvent(
        session_id=session_id,
        step=step,
        timestamp=0.0,
        robot_state=FakeRobotObservation(joint_positions=np.zeros(3)),
        camera_frames={},
        action_sent=np.zeros(3),
        loop_duration_s=0.03,
        sleep_time_s=0.003,
        stale_obs=False,
    )


def _lifecycle(event: str) -> LifecycleEvent:
    return LifecycleEvent(session_id="t", timestamp=0.0, event=event, metadata={})


def _report_lines(out: str) -> list[str]:
    return [line for line in out.splitlines() if " step=" in line]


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
