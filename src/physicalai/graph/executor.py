# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Run a compiled graph on its assigned threads with latest-value delivery."""

from __future__ import annotations

from collections.abc import Mapping
from concurrent.futures import Future, wait
from contextlib import ExitStack
from dataclasses import dataclass, field
from math import isfinite
from pathlib import Path
from queue import Queue
from threading import Event, Lock, Thread, current_thread
from time import monotonic_ns
from typing import TYPE_CHECKING, Self

from physicalai.graph.compiler import NANOSECONDS_PER_SECOND, GroupPlan

from .trace import RunTrace

if TYPE_CHECKING:
    from types import TracebackType

    from physicalai.graph.compiler import ExecutionPlan, NodePlan, ThreadPlan
    from physicalai.graph.types import PortAddress

    from .trace import ThreadTrace


@dataclass
class NodeStats:
    """Scheduling statistics for one node in a run.

    Read these from ``GraphExecutor.stats`` by node name after a run.
    Missed ticks are distinct from ticks skipped because inputs were missing.
    An overrun is a step that takes longer than the node's target period.
    """

    steps: int = 0
    missing_input_skips: int = 0
    missed_periods: int = 0
    overruns: int = 0
    max_start_lateness_ns: int = 0


class _Mailbox:
    """One latest-value slot; an empty slot is distinct from a None payload."""

    def __init__(self) -> None:
        self._lock = Lock()
        self._present = False
        self._value: object = None

    def publish(self, value: object) -> None:
        """Replace the current value without copying it."""
        with self._lock:
            self._value = value
            self._present = True

    def read_into(self, values: dict[str, object], name: str) -> None:
        """Read the current value without consuming it."""
        with self._lock:
            if self._present:
                values[name] = self._value


@dataclass(frozen=True)
class _RunWindow:
    """Timing, cancellation, mailboxes, and optional tracing for one run."""

    start: int
    end: int
    mailboxes: Mapping[PortAddress, _Mailbox]
    trace: RunTrace | None = None
    cancelled: Event = field(default_factory=Event)


@dataclass(frozen=True)
class _RunRequest:
    """One run request and its eventual result from a dedicated thread."""

    window: _RunWindow
    result: Future[dict[str, NodeStats]] = field(default_factory=Future)


@dataclass
class _ThreadState:
    """Coordination for a dedicated thread from setup through shutdown."""

    requests: Queue[_RunRequest | None] = field(default_factory=Queue)
    ready: Future[None] = field(default_factory=Future)
    stopped: Future[None] = field(default_factory=Future)


class GraphExecutor:
    """Run a compiled graph with one schedule per assigned thread.

    The context manager initializes nodes on entry and stops them and
    joins dedicated threads on exit. Each ``run()`` starts with empty
    input buffers and fresh stats, but does not reset node state between
    runs in the same context. The executor skips missed ticks rather than
    replaying them, and lets node or group ticks in progress finish at the cutoff.

    Examples:
        Run a compiled graph and export the latest run's timing trace::

            with GraphExecutor(graph.compile()) as executor:
                executor.run(duration_s=2.0, trace=True)

            print(executor.stats["printer"].steps)
            executor.export_trace("graph-trace.json")
    """

    def __init__(self, plan: ExecutionPlan) -> None:
        """Store the plan without starting threads or running node hooks."""
        self._plan = plan
        self._caller = next((thread for thread in plan.threads if thread.name is None), None)
        self._threads: list[tuple[Thread, _ThreadState]] = []
        self._cleanup: ExitStack | None = None
        self._owner: Thread | None = None
        self._running = False
        self._trace: RunTrace | None = None
        self.stats: dict[str, NodeStats] = {}

    def __enter__(self) -> Self:
        """Set up the graph for one or more runs.

        Returns:
            Self: The active executor instance.
        """
        self.setup()
        return self

    def setup(self) -> None:
        """Start dedicated threads and initialize nodes on their assigned threads.

        No node steps before all setup hooks succeed. If setup fails, stop
        successfully initialized nodes and join the dedicated threads before raising.

        Raises:
            RuntimeError: If the executor is already active or setting up.
        """
        if self._owner is not None:
            msg = "GraphExecutor is already active"
            raise RuntimeError(msg)

        self._owner = current_thread()
        try:
            with ExitStack() as cleanup:
                cleanup.callback(self._stop_threads)
                self._start_threads()
                if self._caller is not None:
                    self._setup_nodes(self._caller.nodes, cleanup)
                for _, state in self._threads:
                    state.ready.result()
                self._cleanup = cleanup.pop_all()
        finally:
            if self._cleanup is None:
                self._owner = None

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        """Shut down the graph and join the dedicated threads."""
        self.shutdown()

    def shutdown(self) -> None:
        """Stop nodes on their assigned threads and join all dedicated threads.

        Do nothing if the executor is already shut down.

        Raises:
            RuntimeError: If a run is active or an OnCaller plan is driven from another thread.
        """
        if self._cleanup is None:
            return
        self._check_caller_thread()
        if self._running:
            msg = "Cannot shut down GraphExecutor during a run"
            raise RuntimeError(msg)

        cleanup, self._cleanup = self._cleanup, None
        try:
            cleanup.close()
        finally:
            self._owner = None

    def _check_caller_thread(self) -> None:
        """Enforce thread affinity for caller nodes.

        Raises:
            RuntimeError: A caller-thread plan is being driven from the wrong thread.
        """
        if self._caller is not None and current_thread() is not self._owner:
            msg = "GraphExecutor setup, run, and shutdown must use the same thread for OnCaller nodes"
            raise RuntimeError(msg)

    @staticmethod
    def _setup_nodes(entries: tuple[NodePlan, ...], cleanup: ExitStack) -> None:
        """Set up nodes and register reverse-order cleanup on this thread."""
        for entry in entries:
            entry.node.setup()
            cleanup.callback(entry.node.stop)

    def _start_threads(self) -> None:
        """Start each dedicated thread and retain its coordination state."""
        for plan in self._plan.threads:
            if plan.name is not None:
                state = _ThreadState()
                thread = Thread(target=self._thread_main, name=plan.name, args=(plan, state))
                thread.start()
                self._threads.append((thread, state))

    def _stop_threads(self) -> None:
        """Ask every dedicated thread to exit, join them, and surface cleanup failures."""
        threads, self._threads = self._threads, []
        for _, state in threads:
            state.requests.put_nowait(None)
        for thread, _ in threads:
            thread.join()
        for _, state in threads:
            state.stopped.result()

    def _thread_main(self, plan: ThreadPlan, state: _ThreadState) -> None:
        """Own this thread's node lifecycle and service one schedule per run request."""
        try:
            with ExitStack() as cleanup:
                self._setup_nodes(plan.nodes, cleanup)
                state.ready.set_result(None)
                while (request := state.requests.get()) is not None:
                    self._run_request(plan.schedule, request)
        except BaseException as exc:  # noqa: BLE001  # Report even SystemExit to the waiting caller.
            if state.ready.done():
                state.stopped.set_exception(exc)
                return
            state.ready.set_exception(exc)
        state.stopped.set_result(None)

    def _run_request(self, entries: tuple[NodePlan | GroupPlan, ...], request: _RunRequest) -> None:
        """Run a dedicated-thread schedule and report its result to the caller."""
        try:
            stats = self._run_schedule(entries, request.window, thread_name=current_thread().name)
        except BaseException as exc:  # noqa: BLE001  # Always resolve the pending run result.
            request.window.cancelled.set()
            request.result.set_exception(exc)
        else:
            request.result.set_result(stats)

    def run(self, duration_s: float, *, trace: bool = False) -> None:
        """Start due steps until the run cutoff, without replaying missed ticks.

        Each call starts with empty input buffers and fresh deadlines and
        stats. Set up the graph first. A step that is already running is not
        interrupted at the cutoff.

        Args:
            duration_s: Seconds during which steps may start.
            trace: Record this run for export to Perfetto. Each run replaces
                the previous trace, even when tracing is disabled.

        Raises:
            RuntimeError: If setup is missing, a run is active, or an OnCaller
                plan is driven from another thread.
            ValueError: If the duration is invalid.
        """
        if self._cleanup is None or self._running:
            msg = "GraphExecutor.run() requires setup and no other active run"
            raise RuntimeError(msg)
        self._check_caller_thread()

        duration_ns = duration_s * float(NANOSECONDS_PER_SECOND)
        if not isfinite(duration_ns) or duration_ns < 0:
            msg = "duration_s must be finite, non-negative, and representable in nanoseconds"
            raise ValueError(msg)

        self.stats = {}
        mailboxes = {edge.destination.address: _Mailbox() for edge in self._plan.cross_thread_edges}
        start = monotonic_ns()
        self._trace = RunTrace(start) if trace else None
        window = _RunWindow(start, start + round(duration_ns), mailboxes, trace=self._trace)
        self._running = True
        try:
            self.stats = self._run_threads(window)
        finally:
            self._running = False

    def export_trace(self, path: str | Path) -> Path:
        """Save the most recent run's trace as JSON that Perfetto can open.

        A traced run that fails still retains the events recorded before the error.

        Returns:
            The path to the saved trace.

        Raises:
            RuntimeError: If a run is active or the latest run was not traced.
        """
        if self._running or self._trace is None:
            msg = "GraphExecutor.export_trace() requires a finished run with trace=True"
            raise RuntimeError(msg)
        return self._trace.export(Path(path))

    def _run_threads(self, window: _RunWindow) -> dict[str, NodeStats]:
        """Run every thread plan against the same window and collect its stats.

        Returns:
            The combined stats, after all schedules finish.
        """
        pending: list[Future[dict[str, NodeStats]]] = []
        caller_entries = self._caller.schedule if self._caller is not None else ()
        try:
            for _, state in self._threads:
                request = _RunRequest(window)
                state.requests.put_nowait(request)
                pending.append(request.result)
            stats = self._run_schedule(caller_entries, window, thread_name="caller")
            wait(pending)
        except BaseException:
            window.cancelled.set()
            wait(pending)
            raise

        for result in pending:
            stats.update(result.result())
        return stats

    def _run_schedule(
        self,
        entries: tuple[NodePlan | GroupPlan, ...],
        window: _RunWindow,
        *,
        thread_name: str,
    ) -> dict[str, NodeStats]:
        """Run one thread's schedule within the shared run window.

        Returns:
            The stats for this thread's nodes.
        """
        stats = {plan.node.name: NodeStats() for entry in entries for plan in entry.nodes}
        if not entries:
            return stats

        thread_trace = window.trace.register_thread(thread_name) if window.trace is not None else None
        inputs: dict[str, dict[str, object]] = {name: {} for name in stats}
        next_due = [window.start] * len(entries)
        end = window.end

        while not window.cancelled.is_set() and (now := monotonic_ns()) < end:
            wake_at = min(next_due)
            if now < wake_at:
                window.cancelled.wait((min(wake_at, end) - now) / NANOSECONDS_PER_SECOND)
                continue

            for index, entry in enumerate(entries):
                scheduled = next_due[index]
                now = monotonic_ns()
                if now >= end or window.cancelled.is_set():
                    break
                if now < scheduled:
                    continue

                next_deadline = self._run_tick(entry, scheduled, window, inputs, stats, thread_trace)
                if next_deadline is None:
                    break
                next_due[index] = next_deadline

        # A long step can prevent us from reaching other due nodes at all.
        for entry, scheduled in zip(entries, next_due, strict=True):
            if scheduled < end:
                missed = (end - 1 - scheduled) // entry.period_ns + 1
                self._record_missed(entry, scheduled, missed, stats, thread_trace)
        return stats

    def _run_tick(
        self,
        entry: NodePlan | GroupPlan,
        scheduled: int,
        window: _RunWindow,
        inputs: dict[str, dict[str, object]],
        stats: dict[str, NodeStats],
        thread_trace: ThreadTrace | None,
    ) -> int | None:
        """Attempt one tick for a due node or group.

        Returns:
            The next deadline, or None if cancellation or the cutoff prevented the attempt.
        """
        if isinstance(entry, GroupPlan):
            started = monotonic_ns()
            self._run_group(entry, scheduled, window, inputs, stats, thread_trace)
        else:
            started = scheduled
            values = inputs[entry.node.name]
            for edge in entry.incoming:
                destination = edge.destination
                if (mailbox := window.mailboxes.get(destination.address)) is not None:
                    mailbox.read_into(values, destination.name)
            if monotonic_ns() >= window.end or window.cancelled.is_set():
                return None
            self._step(entry, scheduled, window, inputs, stats[entry.node.name], thread_trace)

        finished = monotonic_ns()
        missed = (min(finished, window.end - 1) - scheduled) // entry.period_ns
        if missed:
            self._record_missed(entry, scheduled + entry.period_ns, missed, stats, thread_trace)
        if isinstance(entry, GroupPlan) and finished - started > entry.period_ns:
            # Resume after the overrun without waiting for the old schedule's next slot.
            return finished
        return scheduled + (missed + 1) * entry.period_ns

    def _run_group(
        self,
        group: GroupPlan,
        scheduled: int,
        window: _RunWindow,
        inputs: dict[str, dict[str, object]],
        stats: dict[str, NodeStats],
        thread_trace: ThreadTrace | None,
    ) -> None:
        """Snapshot external inputs and complete the group's ordered steps."""
        snapshot: dict[str, dict[str, object]] = {entry.node.name: {} for entry in group.nodes}
        for edge in group.external_inputs:
            destination = edge.destination
            values = snapshot[destination.node.name]
            if (mailbox := window.mailboxes.get(destination.address)) is not None:
                mailbox.read_into(values, destination.name)
            elif destination.name in inputs[destination.node.name]:
                values[destination.name] = inputs[destination.node.name][destination.name]
            if destination.name not in values:
                for name in snapshot:
                    stats[name].missing_input_skips += 1
                    if thread_trace is not None:
                        thread_trace.record_missing_input(name, scheduled, monotonic_ns())
                return

        # Replacing member inputs drops values produced inside the previous tick.
        inputs.update(snapshot)
        for entry in group.nodes:
            self._step(entry, scheduled, window, inputs, stats[entry.node.name], thread_trace)

    def _step(
        self,
        entry: NodePlan,
        scheduled: int,
        window: _RunWindow,
        inputs: dict[str, dict[str, object]],
        stats: NodeStats,
        thread_trace: ThreadTrace | None,
    ) -> None:
        """Call a node if its inputs are available, then route its outputs."""
        name = entry.node.name
        values = inputs[name]
        started = monotonic_ns()
        if not all(edge.destination.name in values for edge in entry.incoming):
            stats.missing_input_skips += 1
            if thread_trace is not None:
                thread_trace.record_missing_input(name, scheduled, started)
            return

        stats.max_start_lateness_ns = max(stats.max_start_lateness_ns, started - scheduled)
        outputs = entry.node(**values)
        step_finished = monotonic_ns()
        if thread_trace is not None:
            thread_trace.record_step(name, scheduled, started, step_finished)
        stats.steps += 1
        if step_finished - started > entry.period_ns:
            stats.overruns += 1
        self._route(entry, outputs, inputs, window.mailboxes)

    @staticmethod
    def _record_missed(
        entry: NodePlan | GroupPlan,
        first_due: int,
        missed: int,
        stats: dict[str, NodeStats],
        thread_trace: ThreadTrace | None,
    ) -> None:
        """Attribute missed periods to every member of the scheduling unit."""
        for node in entry.nodes:
            name = node.node.name
            stats[name].missed_periods += missed
            if thread_trace is not None:
                thread_trace.record_missed_ticks(name, first_due, missed)

    @staticmethod
    def _route(
        entry: NodePlan,
        outputs: Mapping[str, object] | None,
        inputs: dict[str, dict[str, object]],
        mailboxes: Mapping[PortAddress, _Mailbox],
    ) -> None:
        """Validate emitted values, then store them by reference at each input.

        Raises:
            TypeError: If the outputs are not a mapping or if the emitted values do not match the expected types.
            ValueError: If an unknown output is emitted.
        """
        if outputs is None:
            return
        if not isinstance(outputs, Mapping):
            msg = f"{entry.node.name}() must return a mapping or None"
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
                value = outputs[edge.source.name]
                if (mailbox := mailboxes.get(destination.address)) is not None:
                    mailbox.publish(value)
                else:
                    inputs[destination.node.name][destination.name] = value
