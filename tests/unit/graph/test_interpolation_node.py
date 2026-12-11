# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Tests for interpolating targets in a faster command group."""

from unittest.mock import Mock

import numpy as np
import pytest

from physicalai.graph import Graph, GraphExecutor, nodes
from physicalai.inference import InferenceModel
from physicalai.robot import Robot, RobotObservation
from physicalai.runtime import LinearInterpolator


def test_retained_target_advances_the_segment_once_per_tick() -> None:
    """An equal-valued new publication starts a segment; a retained publication does not."""
    node = nodes.ActionInterpolationNode("interpolate", LinearInterpolator(multiplier=4))
    node.setup()
    first = np.array([0.0])
    second = np.array([4.0])
    np.testing.assert_array_equal(node(first)["action"], [0.0])
    assert node(first) == {}

    commands = [node(second)["action"].item() for _ in range(4)]
    np.testing.assert_array_equal(commands, [1.0, 2.0, 3.0, 4.0])
    assert node(second) == {}
    np.testing.assert_array_equal(node(second.copy())["action"], [4.0])


def test_faster_target_replans_from_the_last_emitted_command() -> None:
    """When a new target arrives early, continue from the last command, not the old target."""
    node = nodes.ActionInterpolationNode("interpolate", LinearInterpolator(multiplier=4))
    node(np.array([0.0]))
    np.testing.assert_array_equal(node(np.array([4.0]))["action"], [1.0])

    np.testing.assert_array_equal(node(np.array([9.0]))["action"], [3.0])


def test_graph_interpolates_execution_targets_before_sending_commands(monkeypatch: pytest.MonkeyPatch) -> None:
    """Run two graph sessions and discard an unfinished segment at the boundary."""
    now = 0

    def wait_for_tick(_event: object, timeout: float) -> None:
        nonlocal now
        now += round(timeout * 1_000_000_000)

    monkeypatch.setattr("physicalai.graph.executor.monotonic_ns", lambda: now)
    monkeypatch.setattr("physicalai.graph.executor.Event.wait", wait_for_tick)

    model = Mock(spec=InferenceModel, input_features=[], observation_history=None)
    model.predict_action_chunk.side_effect = [np.array([[0.0], [4.0], [8.0]]), np.array([[20.0], [24.0]])]
    robot = Mock(spec=Robot)
    robot.is_connected.return_value = False
    robot.get_observation.return_value = Mock(spec=RobotObservation, state=np.zeros(1), images=None)
    graph = Graph()
    policy_group = graph.add_group("policy", rate_hz=10)
    command_group = graph.add_group("command", rate_hz=40)
    resource = nodes.RobotResource(robot)
    observe = graph.add_node(nodes.RobotObservationNode("observe", resource), group=policy_group)
    policy = graph.add_node(nodes.SyncExecutionNode("execute", model), group=policy_group)
    interpolation = graph.add_node(
        nodes.ActionInterpolationNode("interpolate", LinearInterpolator(multiplier=4)), group=command_group
    )
    send = graph.add_node(nodes.RobotActionNode("send", resource), group=command_group)
    graph.connect(observe.output("observation"), policy.input("observation"))
    graph.connect(policy.output("action"), interpolation.input("action"))
    graph.connect(interpolation.output("action"), send.input("action"))

    executor = GraphExecutor(graph.compile())
    with executor:
        executor.run(duration_s=0.23)

    commands = [call.args[0].item() for call in robot.send_action.call_args_list]
    np.testing.assert_array_equal(commands, [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0])

    policy.reset()
    robot.send_action.reset_mock()
    with executor:
        executor.run(duration_s=0.07)

    robot.send_action.assert_called_once()
    np.testing.assert_array_equal(robot.send_action.call_args.args[0], [20.0])
