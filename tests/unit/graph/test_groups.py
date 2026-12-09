# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Tests for shared graph deadlines and same-tick delivery."""

from collections.abc import Callable
from unittest.mock import Mock

import pytest

from physicalai.graph import Graph, GraphExecutor, Node, OnCaller, OnThread


class Source(Node):
    outputs = {"value": int}

    def __init__(self, name: str, produce: Callable[[], dict[str, int] | None]) -> None:
        super().__init__(name)
        self.produce = produce

    def __call__(self) -> dict[str, int] | None:
        return self.produce()


class Sink(Node):
    inputs = {"value": int}

    def __init__(self, name: str) -> None:
        super().__init__(name)
        self.received: list[int] = []

    def __call__(self, value: int) -> None:
        self.received.append(value)


def test_group_finishes_after_cutoff_and_does_not_reuse_a_previous_output(monkeypatch: pytest.MonkeyPatch) -> None:
    now = 0

    def produce() -> dict[str, int] | None:
        nonlocal now
        now += 11_000_000  # 11 ms of work in a 10 ms period.
        return None if now == 22_000_000 else {"value": now}

    monkeypatch.setattr("physicalai.graph.executor.monotonic_ns", lambda: now)
    graph = Graph()
    control = graph.add_group("control", rate_hz=100)
    source = graph.add_node(Source("source", produce), group=control)
    sink = graph.add_node(Sink("sink"), group=control)
    graph.connect(source.output("value"), sink.input("value"))

    with GraphExecutor(graph.compile()) as executor:
        executor.run(duration_s=0.030)

    assert sink.received == [11_000_000, 33_000_000]
    assert executor.stats["source"].steps == 3
    assert executor.stats["sink"].missing_input_skips == 1
    assert executor.stats["source"].missed_periods == executor.stats["sink"].missed_periods == 2


def test_group_reads_external_input_before_running_any_members() -> None:
    graph = Graph()
    producer = graph.add_group("producer", rate_hz=100)
    control = graph.add_group("control", rate_hz=50)
    source = graph.add_node(Source("source", lambda: None), group=producer)
    produce = Mock(return_value={"value": 7})
    graph.add_node(Source("play", produce), group=control)
    sink = graph.add_node(Sink("sink"), group=control)
    graph.connect(source.output("value"), sink.input("value"))

    with GraphExecutor(graph.compile()) as executor:
        executor.run(duration_s=0.050)

    produce.assert_not_called()
    assert executor.stats["sink"].missing_input_skips > 0


def test_compile_rejects_members_of_one_group_on_different_threads() -> None:
    graph = Graph()
    control = graph.add_group("control", rate_hz=30)
    source = graph.add_node(Source("source", lambda: {"value": 1}), group=control)
    sink = graph.add_node(Sink("sink"), group=control)
    graph.connect(source.output("value"), sink.input("value"))

    with pytest.raises(ValueError, match="same thread"):
        graph.compile(placement=[OnCaller(("source",)), OnThread("worker", ("sink",))])


def test_compile_rejects_dependencies_that_leave_and_reenter_a_group() -> None:
    class Relay(Node):
        inputs = {"value": int}
        outputs = {"value": int}

        def __call__(self, value: int) -> dict[str, int]:
            return {"value": value}

    graph = Graph()
    control = graph.add_group("control", rate_hz=30)
    source = graph.add_node(Source("source", lambda: {"value": 1}), group=control)
    relay = graph.add_node(Relay("relay"), rate_hz=30)
    sink = graph.add_node(Sink("sink"), group=control)
    graph.connect(source.output("value"), relay.input("value"))
    graph.connect(relay.output("value"), sink.input("value"))

    with pytest.raises(ValueError, match="cycle between scheduling units"):
        graph.compile()
