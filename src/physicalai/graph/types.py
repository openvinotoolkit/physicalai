# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Graph types and related abstractions."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, ClassVar, Literal

if TYPE_CHECKING:
    from collections.abc import Mapping

PortAddress = tuple[str, str]


@dataclass(frozen=True, eq=False)
class Group:
    """A set of nodes that share a rate and run as one tick."""

    name: str
    rate_hz: float


@dataclass(frozen=True)
class OnThread:
    """Place registered nodes on one named, dedicated thread.

    Use this in ``Graph.compile(placement=...)``. Names in ``nodes`` refer
    to registered nodes and do not determine their execution order.

    Examples:
        Put the capture and inference nodes on the same worker::

            OnThread("worker", nodes=("capture", "inference"))
    """

    name: str
    nodes: tuple[str, ...]


@dataclass(frozen=True)
class OnCaller:
    """Place registered nodes on the thread driving the executor.

    Use this in ``Graph.compile(placement=...)`` to keep selected nodes on
    the caller while assigning other nodes to dedicated threads. Set up,
    run, and shut down the executor from that same calling thread.

    Examples:
        Keep the display node on the calling thread::

            OnCaller(nodes=("display",))
    """

    nodes: tuple[str, ...]


@dataclass(frozen=True)
class Port:
    """A named, typed input or output of a node.

    Nodes create their ports from their ``inputs`` and ``outputs`` mappings.
    Use ``Node.input()`` and ``Node.output()`` to look up declared ports
    rather than constructing them yourself. A port's ``address`` pairs
    the node name with the port name.

    Examples:
        Look up the ``value`` output of a registered counter::

            port = counter.output("value")
            assert port.address == ("counter", "value")
    """

    node: Node
    name: str
    direction: Literal["input", "output"]
    data_type: type

    @property
    def address(self) -> PortAddress:
        """The node and port names."""
        return (self.node.name, self.name)


@dataclass(frozen=True)
class Edge:
    """A directed connection from an output port to an input port.

    Use ``Graph.connect()`` to create and register an edge. The two ports
    must declare the same type. Each input has one producer, but an output
    may feed multiple inputs. An edge delivers the latest value, not a
    queue of values.

    Examples:
        Connect two registered nodes and inspect the destination::

            edge = graph.connect(counter.output("value"), printer.input("value"))
            assert edge.destination.address == ("printer", "value")
    """

    source: Port
    destination: Port


class Node(ABC):
    """A unit of work scheduled at a rate set by the graph.

    Subclasses declare port names and types in the class-level ``inputs``
    and ``outputs`` mappings or pass them to the constructor. The executor
    calls the node with its input values as keyword arguments. Implement
    ``__call__()`` to return a mapping keyed by output port name or ``None``
    to publish nothing. The executor runs the optional ``setup()`` and ``stop()``
    hooks on the node's assigned thread.
    Calling the node directly does not run those hooks or route its outputs.

    Examples:
        >>> class Double(Node):
        ...     inputs = {"value": int}
        ...     outputs = {"result": int}
        ...
        ...     def __call__(self, value: int) -> dict[str, int]:
        ...         return {"result": value * 2}
        >>> Double("double")(value=3)
        {'result': 6}
    """

    inputs: ClassVar[Mapping[str, type]] = MappingProxyType({})
    outputs: ClassVar[Mapping[str, type]] = MappingProxyType({})

    def __init__(
        self,
        name: str,
        *,
        inputs: Mapping[str, type] | None = None,
        outputs: Mapping[str, type] | None = None,
    ) -> None:
        """Create the node's ports from constructor declarations or class defaults.

        Args:
            name: Name of the node within its graph.
            inputs: Input types for this instance. An empty mapping declares no inputs.
            outputs: Output types for this instance. An empty mapping declares no outputs.
        """
        self._name = name

        input_types = self.inputs if inputs is None else inputs
        output_types = self.outputs if outputs is None else outputs
        self._inputs = {port: Port(self, port, "input", data_type) for port, data_type in input_types.items()}
        self._outputs = {port: Port(self, port, "output", data_type) for port, data_type in output_types.items()}

    @property
    def name(self) -> str:
        """The name of the node."""
        return self._name

    @property
    def ports(self) -> tuple[Port, ...]:
        """The declared input and output ports."""
        return (*self._inputs.values(), *self._outputs.values())

    def input(self, name: str) -> Port:
        """Look up an input port by name.

        Returns:
            The input port.
        """
        return self._inputs[name]

    def output(self, name: str) -> Port:
        """Look up an output port by name.

        Returns:
            The output port.
        """
        return self._outputs[name]

    def setup(self) -> None:  # noqa: B027  # Optional
        """Initialize resources before execution, if needed."""

    @abstractmethod
    def __call__(self, *args: Any, **kwargs: Any) -> Mapping[str, object] | None:  # noqa: ANN401
        """Run one step and return emitted values keyed by output port name."""

    def stop(self) -> None:  # noqa: B027  # Optional
        """Release resources after execution, if needed."""
