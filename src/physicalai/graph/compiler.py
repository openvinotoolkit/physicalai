# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Compile validated graph wiring into ordered thread plans."""

from __future__ import annotations

from dataclasses import dataclass
from graphlib import CycleError, TopologicalSorter
from heapq import heapify, heappop, heappush
from inspect import signature
from math import isfinite
from typing import TYPE_CHECKING

from physicalai.graph.types import OnCaller, OnThread

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from physicalai.graph.types import Edge, Group, Node

NANOSECONDS_PER_SECOND = 1_000_000_000


@dataclass(frozen=True)
class NodePlan:
    """A node's scheduling and routing information in the compiled graph.

    ``period_ns`` is the target interval between steps, not a guarantee of
    elapsed time. ``incoming`` and ``outgoing`` are the edges the executor
    reads from and writes to, respectively.
    """

    node: Node
    period_ns: int
    incoming: tuple[Edge, ...]
    outgoing: tuple[Edge, ...]

    @property
    def nodes(self) -> tuple[NodePlan, ...]:
        """The one node in this scheduling unit.

        Returns:
            A tuple containing this plan.
        """
        return (self,)


@dataclass(frozen=True)
class GroupPlan:
    """One scheduled tick and the ordered nodes that run within it."""

    nodes: tuple[NodePlan, ...]
    period_ns: int
    external_inputs: tuple[Edge, ...]


@dataclass(frozen=True)
class ThreadPlan:
    """The schedule for one thread in the compiled graph.

    ``name`` is ``None`` for the calling thread or the name of a dedicated thread.
    """

    name: str | None
    schedule: tuple[NodePlan | GroupPlan, ...]

    @property
    def nodes(self) -> tuple[NodePlan, ...]:
        """The nodes in setup order.

        Returns:
            The individual nodes, including members of each group.
        """
        return tuple(node for entry in self.schedule for node in entry.nodes)


@dataclass(frozen=True)
class ExecutionPlan:
    """The compiled schedule and routing for a graph.

    ``Graph.compile()`` builds this plan for ``GraphExecutor``. ``threads``
    holds one schedule per assigned thread, and ``cross_thread_edges`` lists
    the edges that need a thread-safe latest-value handoff.
    """

    threads: tuple[ThreadPlan, ...]
    cross_thread_edges: tuple[Edge, ...]


def compile_graph(
    nodes: tuple[Node, ...],
    edges: tuple[Edge, ...],
    rates_hz: Mapping[str, float],
    *,
    placement: Sequence[OnThread | OnCaller] | None = None,
    membership: Mapping[str, Group] | None = None,
) -> ExecutionPlan:
    """Compile nodes and edges already validated by the graph builder.

    Returns:
        An execution plan with producer-before-consumer order within each thread.

    Raises:
        ValueError: A rate, node signature, or placement is invalid, an input is
            unwired, or the graph has a cycle.
    """
    index = {node.name: i for i, node in enumerate(nodes)}
    incoming: list[list[Edge]] = [[] for _ in nodes]
    outgoing: list[list[Edge]] = [[] for _ in nodes]

    for edge in edges:
        outgoing[index[edge.source.node.name]].append(edge)
        incoming[index[edge.destination.node.name]].append(edge)

    plans: list[NodePlan] = []
    for i, node in enumerate(nodes):
        rate = rates_hz.get(node.name)
        if isinstance(rate, bool) or not isinstance(rate, (int, float)) or not 0 < rate <= NANOSECONDS_PER_SECOND:
            msg = f"{node.name}: invalid rate_hz {rate!r}"
            raise ValueError(msg)

        period = NANOSECONDS_PER_SECOND / rate
        if not isfinite(period):
            msg = f"{node.name}: rate_hz {rate!r} gives an unrepresentable period"
            raise ValueError(msg)

        _validate_inputs(node, incoming[i])

        plans.append(
            NodePlan(
                node=node,
                period_ns=round(period),
                incoming=tuple(incoming[i]),
                outgoing=tuple(outgoing[i]),
            )
        )

    remaining = [len(plan.incoming) for plan in plans]
    ready = [i for i, count in enumerate(remaining) if count == 0]
    heapify(ready)

    ordered: list[NodePlan] = []
    while ready:
        plan = plans[heappop(ready)]
        ordered.append(plan)

        for edge in plan.outgoing:
            destination = index[edge.destination.node.name]
            remaining[destination] -= 1
            if remaining[destination] == 0:
                heappush(ready, destination)

    if len(ordered) != len(plans):
        blocked = [node.name for node, count in zip(nodes, remaining, strict=True) if count]
        msg = f"Graph contains a cycle; blocked nodes: {', '.join(blocked)}"
        raise ValueError(msg)

    schedule: Sequence[NodePlan | GroupPlan] = _group_schedule(ordered, membership) if membership else ordered
    return _partition_threads(schedule, edges, placement)


def _group_schedule(ordered: list[NodePlan], membership: Mapping[str, Group]) -> list[NodePlan | GroupPlan]:
    """Collapse each group into one scheduling unit and order the units.

    Returns:
        Scheduling units with producers before consumers.

    Raises:
        ValueError: An edge path leaves and then reenters a group.
    """
    units: dict[str, str | Group] = {plan.node.name: membership.get(plan.node.name, plan.node.name) for plan in ordered}
    members: dict[str | Group, list[NodePlan]] = {}
    for plan in ordered:
        members.setdefault(units[plan.node.name], []).append(plan)

    schedule: dict[str | Group, NodePlan | GroupPlan] = {}
    dependencies: TopologicalSorter[str | Group] = TopologicalSorter()
    for unit, plans in members.items():
        external_inputs = tuple(
            edge for plan in plans for edge in plan.incoming if units[edge.source.node.name] != unit
        )
        dependencies.add(unit, *(units[edge.source.node.name] for edge in external_inputs))
        schedule[unit] = (
            plans[0] if isinstance(unit, str) else GroupPlan(tuple(plans), plans[0].period_ns, external_inputs)
        )
    try:
        return [schedule[unit] for unit in dependencies.static_order()]
    except CycleError as exc:
        msg = "Graph contains a cycle between scheduling units"
        raise ValueError(msg) from exc


def _partition_threads(
    schedule: Sequence[NodePlan | GroupPlan],
    edges: tuple[Edge, ...],
    placement: Sequence[OnThread | OnCaller] | None,
) -> ExecutionPlan:
    """Assign sorted node plans to threads and identify cross-thread edges.

    Returns:
        The partitioned execution plan.

    Raises:
        ValueError: A thread declaration is invalid or a node is unknown,
            assigned more than once, or left unassigned.
    """
    if placement is None:
        return ExecutionPlan(
            threads=(ThreadPlan(name=None, schedule=tuple(schedule)),),
            cross_thread_edges=(),
        )

    node_names = {plan.node.name for entry in schedule for plan in entry.nodes}
    assignments: dict[str, str | None] = {}
    groups: dict[str | None, list[NodePlan | GroupPlan]] = {}

    for declaration in placement:
        name = _thread_name(declaration)
        if name in groups:
            msg = "Only one OnCaller is allowed" if name is None else f"Duplicate thread name: {name!r}"
            raise ValueError(msg)
        if not declaration.nodes:
            msg = f"Thread {name!r} has no assigned nodes" if name is not None else "OnCaller has no assigned nodes"
            raise ValueError(msg)

        groups[name] = []
        for node_name in declaration.nodes:
            if node_name not in node_names:
                msg = f"Unknown node in placement: {node_name!r}"
                raise ValueError(msg)
            if node_name in assignments:
                msg = f"Node assigned more than once: {node_name!r}"
                raise ValueError(msg)
            assignments[node_name] = name

    if missing := node_names - assignments.keys():
        msg = f"Nodes missing from placement: {sorted(missing)}"
        raise ValueError(msg)

    for entry in schedule:
        if isinstance(entry, GroupPlan):
            threads = {assignments[plan.node.name] for plan in entry.nodes}
            if len(threads) != 1:
                msg = "Nodes in a group must be assigned to the same thread"
                raise ValueError(msg)
            name = threads.pop()
        else:
            name = assignments[entry.node.name]
        groups[name].append(entry)

    return ExecutionPlan(
        threads=tuple(ThreadPlan(name=name, schedule=tuple(entries)) for name, entries in groups.items()),
        cross_thread_edges=tuple(
            edge for edge in edges if assignments[edge.source.node.name] != assignments[edge.destination.node.name]
        ),
    )


def _thread_name(declaration: OnThread | OnCaller) -> str | None:
    """Resolve the thread identifier used in the plan.

    Returns:
        The dedicated thread name, or None for the calling thread.

    Raises:
        TypeError: The declaration is not OnCaller or OnThread.
        ValueError: A dedicated thread has no valid name.
    """
    if isinstance(declaration, OnCaller):
        return None
    if not isinstance(declaration, OnThread):
        msg = "Placement entries must be OnThread or OnCaller declarations"
        raise TypeError(msg)
    if not isinstance(declaration.name, str) or not declaration.name.strip():
        msg = "OnThread requires a nonempty thread name"
        raise ValueError(msg)
    return declaration.name


def _validate_inputs(node: Node, incoming: list[Edge]) -> None:
    """Check that every input is wired and can be passed by keyword.

    Raises:
        ValueError: An input is unwired or the node's call signature does not match.
    """
    input_names = {port.name for port in node.ports if port.direction == "input"}
    wired_names = {edge.destination.name for edge in incoming}
    if missing := input_names - wired_names:
        msg = f"{node.name}: unwired inputs {sorted(missing)}"
        raise ValueError(msg)

    call_signature = signature(node)
    try:
        call_signature.bind(**dict.fromkeys(input_names))
    except TypeError as exc:
        msg = (
            f"{node.name}{call_signature} cannot be called with these input names "
            f"as keyword arguments: {sorted(input_names)}"
        )
        raise ValueError(msg) from exc
