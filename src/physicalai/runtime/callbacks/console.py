# Copyright (C) 2025-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Periodic one-line console summary callback."""

from __future__ import annotations

import time
from typing import TYPE_CHECKING

from physicalai.config import export_config

if TYPE_CHECKING:
    from physicalai.runtime.events import LifecycleEvent, TickEvent


@export_config(class_path="physicalai.runtime.ConsoleCallback")
class ConsoleCallback:
    """Periodic one-line summary to stdout, throttled by step count.

    Prints every ``throttle_steps`` steps (default 30), i.e. roughly once
    per second at a 30 fps control loop; scale ``throttle_steps`` with the
    runtime's ``fps`` for a different cadence.

    The elapsed time and rate are reset at the start of every ``run()`` so a
    new session is not measured from the previous one. A tick from a new
    session also resets them, in case its ``start`` event was dropped (for
    example by a full :class:`AsyncCallback` queue).
    """

    def __init__(self, throttle_steps: int = 30) -> None:  # noqa: D107
        self._throttle_steps = throttle_steps
        self._start_time: float | None = None
        self._last_report_time: float | None = None
        self._last_report_step: int = 0
        self._session_id: str | None = None

    def on_tick(self, event: TickEvent) -> None:  # noqa: D102
        now = time.monotonic()
        if self._start_time is None or event.session_id != self._session_id:
            self._session_id = event.session_id
            self._start_time = now
            self._last_report_time = now
            # The first tick seen, which is not step 0 when earlier ticks were dropped.
            self._last_report_step = event.step
        if event.step > 0 and event.step % self._throttle_steps != 0:
            return
        last_report_time = self._last_report_time or now
        dt = now - last_report_time
        elapsed = now - self._start_time
        actual_hz = (event.step - self._last_report_step) / dt if dt > 0 else 0.0
        self._last_report_time = now
        self._last_report_step = event.step
        print(  # noqa: T201
            f"[{elapsed:6.1f}s] step={event.step} "
            f"hz={actual_hz:.0f} "
            f"loop={event.loop_duration_s * 1000:.1f}ms"
            f"{' STALE' if event.stale_obs else ''}",
        )

    def on_lifecycle(self, event: LifecycleEvent) -> None:
        """Print the event, and start timing afresh when a new session starts."""
        print(f"[lifecycle] {event.event}: {event.metadata}")  # noqa: T201
        if event.event == "start":
            self._start_time = None
