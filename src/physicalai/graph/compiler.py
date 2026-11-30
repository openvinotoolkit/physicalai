# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Compile validated graph wiring into an ordered execution plan."""

from collections.abc import Mapping
from dataclasses import dataclass
from heapq import heapify, heappop, heappush
from inspect import Parameter, signature
from math import isfinite

from physicalai.graph.types import Edge, Node

NANOSECONDS_PER_SECOND = 1_000_000_000


@dataclass(frozen=True)
class NodePlan:
    """A node's target period and routes in the compiled graph."""

    node: Node
    period_ns: int
    incoming: tuple[Edge, ...]
    outgoing: tuple[Edge, ...]


@dataclass(frozen=True)
class ExecutionPlan:
    """Node plans in producer-before-consumer order."""

    nodes: tuple[NodePlan, ...]


def compile_graph(
    nodes: tuple[Node, ...],
    edges: tuple[Edge, ...],
    rates_hz: Mapping[str, float],
) -> ExecutionPlan:
    """Compile nodes and edges already validated by the graph builder.

    Returns:
        ExecutionPlan: The compiled execution plan with nodes in producer-before-consumer order.

    Raises:
        ValueError: A rate is invalid, an input is unwired, a step
            signature does not match its inputs, or the graph has a cycle.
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

    # Count producers not yet placed.
    remaining = [len(plan.incoming) for plan in plans]
    ready = [i for i, count in enumerate(remaining) if count == 0]
    # Use a heap to always select the next ready node with the smallest index.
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

    return ExecutionPlan(nodes=tuple(ordered))


def _validate_inputs(node: Node, incoming: list[Edge]) -> None:
    """Check that every input is wired and can be passed by keyword.

    Raises:
        ValueError: An input is unwired or the step signature does not match.
    """
    input_names = {port.name for port in node.ports if port.direction == "input"}
    wired_names = {edge.destination.name for edge in incoming}
    if missing := input_names - wired_names:
        msg = f"{node.name}: unwired inputs {sorted(missing)}"
        raise ValueError(msg)

    step_signature = signature(node.step)
    params = step_signature.parameters
    keyword_kinds = (Parameter.POSITIONAL_OR_KEYWORD, Parameter.KEYWORD_ONLY)
    if set(params) != input_names or any(param.kind not in keyword_kinds for param in params.values()):
        msg = (
            f"{node.name}.step{step_signature} must accept exactly "
            f"these input names as keyword arguments: {sorted(input_names)}"
        )
        raise ValueError(msg)
