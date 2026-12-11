# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Build and compile graphs with named nodes and ports."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, TypeVar

from physicalai.graph.compiler import ExecutionPlan, compile_graph
from physicalai.graph.types import Edge, Group, Node, Port, PortAddress

if TYPE_CHECKING:
    from collections.abc import Sequence

    from physicalai.graph.types import OnCaller, OnThread

# Type variable for nodes, to preserve the specific node type.
NodeT = TypeVar("NodeT", bound=Node)


class Graph:
    """Build a graph by registering nodes and wiring their named ports.

    Register each node with a unique name and a target rate in hertz.
    Wiring can be incomplete while you build the graph. ``compile()``
    validates that every input is connected and that the graph has no cycles,
    then creates a plan without starting threads or running node hooks.

    Examples:
        Given a counter with a ``value`` output and a printer with a matching
        input, build and compile a graph::

            graph = Graph()
            graph.add_node(counter, rate_hz=10)
            graph.add_node(printer, rate_hz=2)
            graph.connect(counter.output("value"), printer.input("value"))
            plan = graph.compile()
    """

    def __init__(self) -> None:
        """Create an empty graph."""
        self._nodes: dict[str, Node] = {}
        self._edges: dict[PortAddress, Edge] = {}
        self._rates_hz: dict[str, float] = {}
        self._groups: dict[str, Group] = {}
        self._membership: dict[str, Group] = {}

    @property
    def nodes(self) -> tuple[Node, ...]:
        """Nodes in registration order."""
        return tuple(self._nodes.values())

    @property
    def edges(self) -> tuple[Edge, ...]:
        """The registered edges."""
        return tuple(self._edges.values())

    def add_group(self, name: str, *, rate_hz: float) -> Group:
        """Create a group whose members share one scheduled tick.

        Returns:
            The group to pass to :meth:`add_node`.

        Raises:
            ValueError: The name is empty or already registered.
        """
        if not isinstance(name, str) or not name.strip() or name in self._groups:
            msg = f"Invalid or duplicate group name: {name!r}"
            raise ValueError(msg)
        group = Group(name, rate_hz)
        self._groups[name] = group
        return group

    def add_node(self, node: NodeT, *, rate_hz: float | None = None, group: Group | None = None) -> NodeT:
        """Register a node with its own rate or as part of a group.

        Returns:
            The registered node.

        Raises:
            TypeError: The argument is not a node.
            ValueError: The node name or schedule assignment is invalid.
        """
        if not isinstance(node, Node):
            msg = "Graph only accepts Node instances"
            raise TypeError(msg)

        # Check for duplicate node names.
        if node.name in self._nodes:
            msg = f"Duplicate node name: {node.name!r}"
            raise ValueError(msg)

        if (rate_hz is None) == (group is None):
            msg = "Specify exactly one of rate_hz or group"
            raise ValueError(msg)
        if group is not None:
            if self._groups.get(group.name) is not group:
                msg = f"Unknown group: {group.name!r}"
                raise ValueError(msg)
            self._membership[node.name] = group
            self._rates_hz[node.name] = group.rate_hz
        elif rate_hz is not None:
            self._rates_hz[node.name] = rate_hz
        self._nodes[node.name] = node
        return node

    def connect(self, source: Port, destination: Port) -> Edge:
        """Connect a registered output port to a registered input port.

        Returns:
            The registered edge.

        Raises:
            ValueError: The endpoints are invalid or the input already has a producer.
        """
        # Validate that the source and destination ports belong to registered nodes.
        label = f"{source.address} -> {destination.address}"

        # Require that the source and destination ports are correctly oriented.
        if source.direction != "output" or destination.direction != "input":
            msg = f"Expected output -> input: {label}"
            raise ValueError(msg)

        # Sanity check that the ports belong to the nodes and are declared.
        for port in (source, destination):
            node = self._nodes.get(port.node.name)
            if node is not port.node or node is None or not any(declared is port for declared in node.ports):
                msg = f"Unknown endpoint {port.address}: {label}"
                raise ValueError(msg)

        # Check data type compatibility between the source and destination ports.
        if source.data_type is not destination.data_type:
            msg = f"Data type mismatch: {label}"
            raise ValueError(msg)

        # Ensure that the destination port does not already have an incoming edge.
        if destination.address in self._edges:
            msg = f"Input already has a producer: {label}"
            raise ValueError(msg)

        edge = Edge(source, destination)
        self._edges[destination.address] = edge
        return edge

    def compile(
        self,
        *,
        placement: Sequence[OnThread | OnCaller] | None = None,
    ) -> ExecutionPlan:
        """Compile the graph without starting threads or running node hooks.

        Args:
            placement: Thread assignments for the graph's nodes. If None, all
                nodes run on the calling thread. Explicit placement must assign
                each node exactly once.

        Returns:
            The execution plan for the requested placement.
        """
        return compile_graph(self.nodes, self.edges, self._rates_hz, placement=placement, membership=self._membership)

    def __str__(self) -> str:
        """Summarize the registered nodes and connections.

        Returns:
            A string summarizing the graph's nodes and edges.
        """
        nodes, edges = self.nodes, self.edges
        names = ", ".join(node.name for node in nodes) or "(none)"
        lines = [
            f"Graph ({len(nodes)} nodes, {len(edges)} edges)",
            f"  Nodes: {names}",
        ]
        for edge in edges:
            source, destination = edge.source, edge.destination
            lines.append(
                f"  {source.node.name}.{source.name} -> "
                f"{destination.node.name}.{destination.name} "
                f"[{source.data_type.__name__}]"
            )
        return "\n".join(lines)

    def export_svg(self, path: str | Path) -> Path:
        """Save the current graph as an SVG and return its path.

        Returns:
            The path to the saved SVG file.

        Raises:
            RuntimeError: If Graphviz is not installed.
        """
        # raise error if graphviz not installed
        try:
            import graphviz  # noqa: PLC0415
        except ImportError as e:
            msg = "Graphviz is required to export SVG"
            raise RuntimeError(msg) from e

        diagram = graphviz.Digraph("graph")
        diagram.attr(rankdir="LR")
        diagram.attr("node", shape="box")

        node_ids = {}
        for index, node in enumerate(self.nodes):
            node_id = f"n{index}"
            node_ids[node.name] = node_id
            diagram.node(node_id, label=graphviz.escape(node.name))

        for edge in self.edges:
            source, destination = edge.source, edge.destination
            diagram.edge(
                node_ids[source.node.name],
                node_ids[destination.node.name],
                label=graphviz.escape(f"{source.name} → {destination.name}"),
            )

        destination_path = Path(path)
        svg = diagram.pipe(format="svg", encoding="utf-8")
        destination_path.write_text(svg, encoding="utf-8")
        return destination_path
