# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Tests for callable graph nodes, wiring, and delivery."""

import pytest

from physicalai.graph import Graph, GraphExecutor, Node, OnCaller, OnThread


class Source(Node):
    outputs = {"value": int}

    def __call__(self) -> dict[str, int]:
        return {"value": 3}


class Sink(Node):
    inputs = {"value": int}

    def setup(self) -> None:
        self.received: int | None = None
        self.stopped = False

    def __call__(self, *, value: int) -> None:
        self.received = value

    def stop(self) -> None:
        self.stopped = True


class WrongInputName(Node):
    inputs = {"value": int}

    def __call__(self, other: int) -> None:
        pass


class PositionalOnlyInput(Node):
    inputs = {"value": int}

    def __call__(self, value: int, /) -> None:
        pass


class UnwiredRequiredParameter(Node):
    inputs = {"value": int}

    def __call__(self, *, extra: int, **inputs: int) -> None:
        pass


def test_node_can_be_called_directly() -> None:
    assert Source("source")() == {"value": 3}


@pytest.mark.parametrize("ports", ["inputs", "outputs"])
def test_default_port_mapping_is_read_only(ports: str) -> None:
    with pytest.raises(TypeError):
        getattr(Node, ports)["value"] = int


def test_constructor_declared_ports_override_defaults_and_route_values() -> None:
    class Double(Node):
        inputs = {"old_input": float}
        outputs = {"old_output": float}

        def __call__(self, number: int) -> dict[str, int]:
            return {"doubled": number * 2}

    graph = Graph()
    source = graph.add_node(Source("source"), rate_hz=100)
    double = graph.add_node(Double("double", inputs={"number": int}, outputs={"doubled": int}), rate_hz=100)
    sink = graph.add_node(Sink("sink"), rate_hz=100)
    graph.connect(source.output("value"), double.input("number"))
    graph.connect(double.output("doubled"), sink.input("value"))

    with GraphExecutor(graph.compile()) as executor:
        executor.run(duration_s=0.1)

    assert sink.received == 6
    assert {port.name for port in Double("with_defaults").ports} == {"old_input", "old_output"}


def test_empty_constructor_mappings_remove_default_ports() -> None:
    assert Sink("sink", inputs={}).ports == ()
    assert Source("source", outputs={}).ports == ()


@pytest.mark.parametrize("sink_type", [WrongInputName, PositionalOnlyInput, UnwiredRequiredParameter])
def test_compile_rejects_input_that_cannot_be_passed_by_name(sink_type: type[Node]) -> None:
    graph = Graph()
    source = graph.add_node(Source("source"), rate_hz=100)
    sink = graph.add_node(sink_type("sink"), rate_hz=100)
    graph.connect(source.output("value"), sink.input("value"))

    with pytest.raises(ValueError, match="cannot be called with these input names as keyword arguments"):
        graph.compile()


def test_connect_rejects_a_second_producer_for_the_same_input() -> None:
    graph = Graph()
    first = graph.add_node(Source("first"), rate_hz=100)
    second = graph.add_node(Source("second"), rate_hz=100)
    sink = graph.add_node(Sink("sink"), rate_hz=100)
    edge = graph.connect(first.output("value"), sink.input("value"))

    with pytest.raises(ValueError, match="Input already has a producer"):
        graph.connect(second.output("value"), sink.input("value"))

    assert graph.edges == (edge,)


@pytest.mark.parametrize("placement", [None, (OnThread("worker", ("source",)), OnCaller(("sink",)))])
def test_executor_delivers_value_and_stops_sink(placement: tuple[OnThread, OnCaller] | None) -> None:
    graph = Graph()
    source = graph.add_node(Source("source"), rate_hz=100)
    sink = graph.add_node(Sink("sink"), rate_hz=100)
    graph.connect(source.output("value"), sink.input("value"))

    with GraphExecutor(graph.compile(placement=placement)) as executor:
        executor.run(duration_s=0.1)
        assert sink.received == 3
        assert not sink.stopped

    assert sink.stopped
