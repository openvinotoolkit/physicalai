# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Bounded per-thread recording and Chrome Trace Event JSON export."""

from __future__ import annotations

import json
from os import getpid
from threading import Lock, get_native_id
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pathlib import Path

_MAX_EVENTS_PER_LANE = 50_000
_NS_PER_US = 1_000


class TraceLane:
    """A trace buffer written only by its schedule thread."""

    def __init__(self, name: str, origin_ns: int) -> None:
        """Record events against the run's common clock origin."""
        self._pid = getpid()
        self._tid = get_native_id()
        self._name = name
        self._origin = origin_ns
        self._events: list[dict[str, object]] = []
        self._dropped = 0

    def _us(self, timestamp_ns: int) -> float:
        return (timestamp_ns - self._origin) / _NS_PER_US

    def _record(
        self,
        name: str,
        category: str,
        at_ns: int,
        args: dict[str, object],
        *,
        duration_ns: int | None = None,
    ) -> None:
        if len(self._events) >= _MAX_EVENTS_PER_LANE:
            self._dropped += 1
            return
        event: dict[str, object] = {
            "name": name,
            "cat": category,
            "pid": self._pid,
            "tid": self._tid,
            "ts": self._us(at_ns),
            "args": args,
        }
        if duration_ns is None:
            event.update(ph="i", s="t")
        else:
            event.update(ph="X", dur=duration_ns / _NS_PER_US)
        self._events.append(event)

    def step(self, node: str, scheduled_ns: int, started_ns: int, finished_ns: int) -> None:
        """Record the time spent inside a completed step."""
        self._record(
            node,
            "graph.step",
            started_ns,
            {"scheduled_us": self._us(scheduled_ns), "lateness_us": (started_ns - scheduled_ns) / _NS_PER_US},
            duration_ns=finished_ns - started_ns,
        )

    def missing_input(self, node: str, scheduled_ns: int, at_ns: int) -> None:
        """Record a tick skipped because required inputs were missing."""
        self._record(f"{node}: missing input", "graph.skip", at_ns, {"scheduled_us": self._us(scheduled_ns)})

    def missed(self, node: str, first_due_ns: int, count: int) -> None:
        """Mark a batch of missed periods at the first missed deadline."""
        self._record(f"{node}: missed ticks", "graph.skip", first_due_ns, {"count": count})

    def events(self) -> list[dict[str, object]]:
        """Collect this lane's metadata and timeline after the run.

        Returns:
            Trace Event records for this lane.
        """
        events: list[dict[str, object]] = [
            {"name": "thread_name", "ph": "M", "pid": self._pid, "tid": self._tid, "args": {"name": self._name}},
            *self._events,
        ]
        if self._dropped:
            events.append({
                "name": "Trace buffer full",
                "cat": "graph.trace",
                "ph": "i",
                "s": "t",
                "pid": self._pid,
                "tid": self._tid,
                "ts": self._events[-1]["ts"],
                "args": {"dropped_events": self._dropped},
            })
        return events


class Trace:
    """A run's trace, exported after all its schedules finish."""

    def __init__(self, origin_ns: int) -> None:
        """Use a common monotonic clock origin for all lanes."""
        self._origin = origin_ns
        self._lanes: list[TraceLane] = []
        self._lock = Lock()

    def add_lane(self, name: str) -> TraceLane:
        """Register a buffer from the thread that will write it.

        Returns:
            The schedule thread's trace buffer.
        """
        lane = TraceLane(name, self._origin)
        with self._lock:
            self._lanes.append(lane)
        return lane

    def export(self, path: Path) -> Path:
        """Write the completed run to a Perfetto-compatible JSON file.

        Returns:
            The written path.
        """
        events = [event for lane in self._lanes for event in lane.events()]
        with path.open("w", encoding="utf-8") as file:
            json.dump({"traceEvents": events}, file, separators=(",", ":"))
        return path
