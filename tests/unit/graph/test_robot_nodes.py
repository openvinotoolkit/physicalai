# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Tests for robot I/O in the graph."""

from unittest.mock import Mock

import numpy as np
import pytest

from physicalai.graph import Graph, GraphExecutor, OnThread, nodes
from physicalai.robot import Robot, RobotObservation


def test_robot_nodes_share_one_connection_and_forward_observations_and_actions() -> None:
    observation = Mock(spec=RobotObservation)
    action = np.array([0.25], dtype=np.float32)
    driver = Mock(spec=Robot)
    driver.is_connected.return_value = False
    driver.get_observation.return_value = observation
    robot = nodes.RobotResource(driver)
    observe = nodes.RobotObservationNode("observe", robot)
    send = nodes.RobotActionNode("send", robot)

    send.setup()
    observe.setup()
    assert observe()["observation"] is observation
    send(action)
    send.stop()
    driver.disconnect.assert_not_called()
    observe.stop()

    driver.connect.assert_called_once_with()
    driver.disconnect.assert_called_once_with()
    assert driver.send_action.call_args.args[0] is action


def test_robot_resource_rejects_nodes_on_different_threads() -> None:
    driver = Mock(spec=Robot)
    driver.is_connected.return_value = False
    robot = nodes.RobotResource(driver)
    graph = Graph()
    graph.add_node(nodes.RobotObservationNode("one", robot), rate_hz=10)
    graph.add_node(nodes.RobotObservationNode("two", robot), rate_hz=10)
    plan = graph.compile(placement=[OnThread("first", ("one",)), OnThread("second", ("two",))])

    with pytest.raises(RuntimeError, match="must run on the same thread"):
        GraphExecutor(plan).setup()

    driver.connect.assert_called_once_with()
    driver.disconnect.assert_called_once_with()


def test_robot_resource_cleans_up_a_failed_connection() -> None:
    driver = Mock(spec=Robot)
    driver.is_connected.return_value = False
    driver.connect.side_effect = ConnectionError("robot failed to connect")
    resource = nodes.RobotResource(driver)

    with pytest.raises(ConnectionError, match="robot failed to connect"):
        resource.acquire()

    driver.disconnect.assert_called_once_with()
