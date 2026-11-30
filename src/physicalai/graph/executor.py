# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Run a compiled graph synchronously with latest-value delivery."""

from __future__ import annotations

from collections.abc import Mapping
from contextlib import ExitStack
from dataclasses import dataclass
from math import isfinite
from time import monotonic_ns, sleep
from typing import TYPE_CHECKING, Self

from physicalai.graph.compiler import NANOSECONDS_PER_SECOND, ExecutionPlan, NodePlan

if TYPE_CHECKING:
    from types import TracebackType


@dataclass
class NodeStats:
    """Per-run counts for a node.

    Overruns count calls whose step() alone takes longer than one period.
    Missed periods count scheduled ticks inside the run window that were
    not attempted. A tick skipped for missing inputs is counted separately.
    """

    steps: int = 0
    missing_input_skips: int = 0
    missed_periods: int = 0
    overruns: int = 0
    max_start_lateness_ns: int = 0


class GraphExecutor:
    """Run one scheduling loop on the calling thread."""

    def __init__(self, plan: ExecutionPlan) -> None:
        """Store the plan without starting any nodes."""
        self._plan = plan
        self._cleanup: ExitStack | None = None
        self.stats: dict[str, NodeStats] = {}

    def __enter__(self) -> Self:
        """Set up nodes in plan order.

        Returns:
            Self: The active executor instance.

        Raises:
            RuntimeError: If the executor is already active.
        """
        if self._cleanup is not None:
            msg = "GraphExecutor is already active"
            raise RuntimeError(msg)

        with ExitStack() as cleanup:
            for entry in self._plan.nodes:
                entry.node.setup()
                cleanup.callback(entry.node.stop)
            self._cleanup = cleanup.pop_all()

        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        """Stop successfully set-up nodes in reverse order."""
        cleanup, self._cleanup = self._cleanup, None
        if cleanup is not None:
            cleanup.__exit__(exc_type, exc, traceback)

    def run(self, duration_s: float) -> None:
        """Start due steps until the run cutoff, without replaying missed ticks.

        Each call starts with empty input buffers and fresh deadlines and
        stats. A step that is already running is not interrupted at the cutoff.

        Raises:
            RuntimeError: If the executor is not active.
            ValueError: If the duration is invalid.
        """
        if self._cleanup is None:
            msg = "Use GraphExecutor as a context manager before running it"
            raise RuntimeError(msg)

        duration_ns = duration_s * float(NANOSECONDS_PER_SECOND)
        if not isfinite(duration_ns) or duration_ns < 0:
            msg = "duration_s must be finite, non-negative, and representable in nanoseconds"
            raise ValueError(msg)

        entries = self._plan.nodes
        self.stats = {entry.node.name: NodeStats() for entry in entries}
        if not entries:
            return

        inputs: dict[str, dict[str, object]] = {entry.node.name: {} for entry in entries}
        start = monotonic_ns()
        end = start + round(duration_ns)
        next_due = {entry.node.name: start for entry in entries}

        while (now := monotonic_ns()) < end:
            wake_at = min(next_due.values())
            if now < wake_at:
                sleep((min(wake_at, end) - now) / NANOSECONDS_PER_SECOND)
                continue

            for entry in entries:
                name = entry.node.name
                scheduled = next_due[name]
                now = monotonic_ns()
                if now >= end:
                    break
                if now < scheduled:
                    continue

                next_deadline = self._run_tick(entry, scheduled, end, inputs)
                if next_deadline is None:
                    break
                next_due[name] = next_deadline

        # A long step can prevent us from reaching other due nodes at all.
        for entry in entries:
            name = entry.node.name
            scheduled = next_due[name]
            if scheduled < end:
                self.stats[name].missed_periods += (end - 1 - scheduled) // entry.period_ns + 1

    def _run_tick(
        self,
        entry: NodePlan,
        scheduled: int,
        end: int,
        inputs: dict[str, dict[str, object]],
    ) -> int | None:
        """Attempt one tick for a due node.

        Returns:
            The next deadline, or None if the cutoff prevented the attempt.
        """
        name = entry.node.name
        stats = self.stats[name]
        values = inputs[name]
        if not all(edge.destination.name in values for edge in entry.incoming):
            stats.missing_input_skips += 1
        else:
            started = monotonic_ns()
            if started >= end:
                return None

            stats.max_start_lateness_ns = max(stats.max_start_lateness_ns, started - scheduled)
            outputs = entry.node.step(**values)
            step_finished = monotonic_ns()
            stats.steps += 1
            if step_finished - started > entry.period_ns:
                stats.overruns += 1
            self._route(entry, outputs, inputs)

        # Skip ticks at or before completion, but not outside the run window.
        finished = min(monotonic_ns(), end - 1)
        missed = (finished - scheduled) // entry.period_ns
        stats.missed_periods += missed
        return scheduled + (missed + 1) * entry.period_ns

    @staticmethod
    def _route(
        entry: NodePlan,
        outputs: Mapping[str, object] | None,
        inputs: dict[str, dict[str, object]],
    ) -> None:
        """Validate emitted values, then store them by reference at each input.

        Raises:
            TypeError: If the outputs are not a mapping or if the emitted values do not match the expected types.
            ValueError: If an unknown output is emitted.
        """
        if outputs is None:
            return
        if not isinstance(outputs, Mapping):
            msg = f"{entry.node.name}.step() must return a mapping or None"
            raise TypeError(msg)

        # Validate all emitted values before delivering any of them.
        for name, value in outputs.items():
            try:
                port = entry.node.output(name)
            except KeyError as exc:
                msg = f"{entry.node.name}: unknown output {name!r}"
                raise ValueError(msg) from exc

            if not isinstance(value, port.data_type):
                msg = f"{entry.node.name}.{name}: expected {port.data_type.__name__}, got {type(value).__name__}"
                raise TypeError(msg)

        for edge in entry.outgoing:
            if edge.source.name in outputs:
                destination = edge.destination
                inputs[destination.node.name][destination.name] = outputs[edge.source.name]
