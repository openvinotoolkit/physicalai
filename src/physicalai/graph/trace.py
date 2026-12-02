# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Bounded per-thread recording and Chrome Trace Event JSON export."""

from __future__ import annotations

import json
from dataclasses import dataclass
from os import getpid
from threading import Lock, get_native_id
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path

_MAX_EVENTS_PER_THREAD = 50_000
_NS_PER_US = 1_000


@dataclass(frozen=True, slots=True)
class _Step:
    """Record a completed step's scheduled start, actual start, and finish."""

    node: str
    timestamp_ns: int
    scheduled_ns: int
    finished_ns: int


@dataclass(frozen=True, slots=True)
class _MissingInput:
    """Record when a due tick was skipped because an input was not ready."""

    node: str
    timestamp_ns: int
    scheduled_ns: int


@dataclass(frozen=True, slots=True)
class _MissedTicks:
    """Record a group of missed ticks at their first scheduled deadline."""

    node: str
    timestamp_ns: int
    count: int


_Event = _Step | _MissingInput | _MissedTicks


class ThreadTrace:
    """Collect scheduler events from one thread during a run.

    The schedule thread is the sole writer. When the buffer fills, it
    keeps the recorded events and counts subsequent events as dropped.
    """

    def __init__(self, name: str) -> None:
        """Start recording on the current thread."""
        self.name = name
        self.thread_id = get_native_id()
        self.events: list[_Event] = []
        self.dropped_events = 0

    def _record(self, event: _Event) -> None:
        if len(self.events) >= _MAX_EVENTS_PER_THREAD:
            self.dropped_events += 1
        else:
            self.events.append(event)

    def record_step(self, node: str, scheduled_ns: int, started_ns: int, finished_ns: int) -> None:
        """Record the time spent inside a completed step."""
        self._record(_Step(node, started_ns, scheduled_ns, finished_ns))

    def record_missing_input(self, node: str, scheduled_ns: int, observed_ns: int) -> None:
        """Record a tick skipped because required inputs were missing."""
        self._record(_MissingInput(node, observed_ns, scheduled_ns))

    def record_missed_ticks(self, node: str, first_due_ns: int, count: int) -> None:
        """Mark a batch of missed periods at the first missed deadline."""
        self._record(_MissedTicks(node, first_due_ns, count))


class RunTrace:
    """Group thread traces for one executor run on a shared time axis.

    Each schedule thread registers its own buffer. After the schedules
    finish, the executor can export the buffers together as Perfetto-compatible
    JSON with timestamps relative to the run's monotonic clock origin.
    """

    def __init__(self, origin_ns: int) -> None:
        """Use a common monotonic clock origin for all threads."""
        self._origin = origin_ns
        self._pid = getpid()
        self._threads: list[ThreadTrace] = []
        self._lock = Lock()

    def register_thread(self, name: str) -> ThreadTrace:
        """Register a buffer from the thread that will write it.

        Returns:
            The schedule thread's trace buffer.
        """
        thread_trace = ThreadTrace(name)
        with self._lock:
            self._threads.append(thread_trace)
        return thread_trace

    def export(self, path: Path) -> Path:
        """Write the completed run to a Perfetto-compatible JSON file.

        Returns:
            The written path.
        """
        events = [
            event for thread_trace in self._threads for event in _perfetto_events(thread_trace, self._pid, self._origin)
        ]
        with path.open("w", encoding="utf-8") as file:
            json.dump({"traceEvents": events}, file, separators=(",", ":"))
        return path


def _perfetto_events(thread_trace: ThreadTrace, pid: int, origin_ns: int) -> Iterator[dict[str, object]]:
    thread = {"pid": pid, "tid": thread_trace.thread_id}
    yield {**thread, "name": "thread_name", "ph": "M", "args": {"name": thread_trace.name}}

    for event in thread_trace.events:
        timed = {**thread, "ts": (event.timestamp_ns - origin_ns) / _NS_PER_US}
        if isinstance(event, _Step):
            yield {
                **timed,
                "name": event.node,
                "cat": "graph.step",
                "ph": "X",
                "dur": (event.finished_ns - event.timestamp_ns) / _NS_PER_US,
                "args": {
                    "scheduled_us": (event.scheduled_ns - origin_ns) / _NS_PER_US,
                    "lateness_us": (event.timestamp_ns - event.scheduled_ns) / _NS_PER_US,
                },
            }
        elif isinstance(event, _MissingInput):
            yield {
                **timed,
                "name": f"{event.node}: missing input",
                "cat": "graph.skip",
                "ph": "i",
                "s": "t",
                "args": {"scheduled_us": (event.scheduled_ns - origin_ns) / _NS_PER_US},
            }
        else:
            yield {
                **timed,
                "name": f"{event.node}: missed ticks",
                "cat": "graph.skip",
                "ph": "i",
                "s": "t",
                "args": {"count": event.count},
            }

    if thread_trace.dropped_events:
        yield {
            **thread,
            "name": "Trace buffer full",
            "cat": "graph.trace",
            "ph": "i",
            "s": "t",
            "ts": (thread_trace.events[-1].timestamp_ns - origin_ns) / _NS_PER_US,
            "args": {"dropped_events": thread_trace.dropped_events},
        }
