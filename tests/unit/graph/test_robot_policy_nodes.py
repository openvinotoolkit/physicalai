# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Tests for shared robot I/O and policy inference in the graph."""

from unittest.mock import ANY, Mock, call

import numpy as np
import pytest

from physicalai.capture import Camera, Frame
from physicalai.graph import Graph, GraphExecutor, OnThread
from physicalai.graph.nodes import CameraNode, PolicyNode, RobotActionNode, RobotObservationNode, RobotResource
from physicalai.inference import InferenceModel
from physicalai.robot import Robot, RobotObservation
from physicalai.runtime import PolicySource


def test_robot_nodes_share_one_connection_and_forward_observations_and_actions() -> None:
    observation = Mock(spec=RobotObservation)
    action = np.array([0.25], dtype=np.float32)
    driver = Mock(spec=Robot)
    driver.is_connected.return_value = False
    driver.get_observation.return_value = observation
    robot = RobotResource(driver)
    observe = RobotObservationNode("observe", robot)
    send = RobotActionNode("send", robot)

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
    robot = RobotResource(driver)
    graph = Graph()
    graph.add_node(RobotObservationNode("one", robot), rate_hz=10)
    graph.add_node(RobotObservationNode("two", robot), rate_hz=10)
    plan = graph.compile(placement=[OnThread("first", ("one",)), OnThread("second", ("two",))])

    with pytest.raises(RuntimeError, match="must run on the same thread"):
        GraphExecutor(plan).setup()

    driver.connect.assert_called_once_with()
    driver.disconnect.assert_called_once_with()


def test_robot_resource_cleans_up_a_failed_connection() -> None:
    driver = Mock(spec=Robot)
    driver.is_connected.return_value = False
    driver.connect.side_effect = ConnectionError("robot failed to connect")
    resource = RobotResource(driver)

    with pytest.raises(ConnectionError, match="robot failed to connect"):
        resource.acquire()

    driver.disconnect.assert_called_once_with()


def test_policy_node_delegates_lifecycle_and_steps_to_the_source() -> None:
    observation = Mock(spec=RobotObservation)
    frame = Frame(data=np.zeros((1, 2, 3), dtype=np.uint8), timestamp=1.0, sequence=7)
    action = np.array([0.25], dtype=np.float32)
    source = Mock(spec=PolicySource)
    source.update.return_value = action
    node = PolicyNode("policy", source)

    node.setup()
    try:
        assert node(observation, frame)["action"] is action
        assert node(observation=observation, frame=frame)["action"] is action
    finally:
        node.stop()

    assert source.mock_calls == [
        call.connect(bus=ANY, session_id="policy"),
        call.update(observation, {"camera": frame}, 0),
        call.update(observation, {"camera": frame}, 1),
        call.disconnect(),
    ]


@pytest.mark.parametrize("camera_names", [(), ("frame",), ("front", "wrist camera", "class", "self")])
def test_graph_routes_configured_camera_frames_and_sends_the_policy_action(camera_names: tuple[str, ...]) -> None:
    observation = Mock(spec=RobotObservation)
    robot = Mock(spec=Robot)
    robot.is_connected.return_value = False
    robot.get_observation.return_value = observation
    source = Mock(spec=PolicySource)
    action = np.zeros(1, dtype=np.float32)
    source.update.return_value = action

    graph = Graph()
    resource = RobotResource(robot)
    observe = graph.add_node(RobotObservationNode("observe", resource), rate_hz=50)
    send = graph.add_node(RobotActionNode("send", resource), rate_hz=50)
    policy = graph.add_node(PolicyNode("policy", source, camera_names=camera_names), rate_hz=50)
    graph.connect(observe.output("observation"), policy.input("observation"))
    graph.connect(policy.output("action"), send.input("action"))

    expected_frames: dict[str, Frame] = {}
    for sequence, name in enumerate(camera_names):
        frame = Frame(data=np.zeros((1, 2, 3), dtype=np.uint8), timestamp=1.0, sequence=sequence)
        camera = Mock(spec=Camera, is_connected=False)
        camera.read_latest.return_value = frame
        capture = graph.add_node(CameraNode(name, camera), rate_hz=50)
        port = policy.input(name)
        assert port.name == name
        graph.connect(capture.output("frame"), port)
        expected_frames[name] = frame

    placement = [OnThread("io", ("observe", "send", *camera_names)), OnThread("policy", ("policy",))]
    with GraphExecutor(graph.compile(placement=placement)) as executor:
        executor.run(duration_s=0.2)

    assert source.update.call_args_list[0] == call(observation, expected_frames, 0)
    assert robot.send_action.call_args.args[0] is action
    robot.connect.assert_called_once_with()
    robot.disconnect.assert_called_once_with()


@pytest.mark.parametrize("camera_names", [("front", "front"), ("observation",), ("",)])
def test_policy_node_rejects_invalid_camera_names(camera_names: tuple[str, ...]) -> None:
    with pytest.raises(ValueError, match="camera port name"):
        PolicyNode("policy", Mock(spec=PolicySource), camera_names=camera_names)


def test_policy_node_uses_the_source_to_prepare_inputs_and_play_a_chunk() -> None:
    observation = Mock(spec=RobotObservation, state=np.array([1.0, 2.0]), images=None)
    frame = Frame(data=np.zeros((1, 2, 3), dtype=np.uint8), timestamp=1.0, sequence=7)
    model = Mock(spec=InferenceModel)
    model.predict_action_chunk.return_value = np.array([[0.25], [0.5]], dtype=np.float32)
    node = PolicyNode("policy", PolicySource(model))

    node.setup()
    try:
        np.testing.assert_array_equal(node(observation=observation, frame=frame)["action"], [0.25])
        np.testing.assert_array_equal(node(observation=observation, frame=frame)["action"], [0.5])
    finally:
        node.stop()

    model.predict_action_chunk.assert_called_once()
    inputs = model.predict_action_chunk.call_args.args[0]
    np.testing.assert_array_equal(inputs["state"], [[1.0, 2.0]])
    assert inputs["state"].dtype == np.float32
    np.testing.assert_array_equal(inputs["images"], frame.data[np.newaxis])
