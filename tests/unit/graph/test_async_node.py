# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Tests for background graph inference and action alignment."""

from threading import Event, current_thread
from time import monotonic, sleep
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from physicalai.graph import Graph, GraphExecutor, nodes
from physicalai.inference import InferenceModel
from physicalai.inference.constants import RTC_INPUTS, STATE, TASK
from physicalai.inference.manifest import ObservationHistorySpec
from physicalai.robot import Robot, RobotObservation
from physicalai.runtime import ChunkedActionQueue
from physicalai.runtime.execution.base import ExecutionModeError


def _wait_for_idle(node: nodes.AsyncExecutionNode) -> None:
    deadline = monotonic() + 5
    while node._execution._busy:
        assert monotonic() < deadline
        sleep(0.001)


def test_async_keeps_sending_actions_then_holds_and_drops_an_expired_result() -> None:
    entered, release = Event(), Event()
    worker_threads = []
    captured = []
    state = np.array([0], dtype=np.float32)
    observation = Mock(spec=RobotObservation, state=state, images=None)
    model = Mock(spec=InferenceModel, input_features=[], observation_history=ObservationHistorySpec(n_obs_steps=2))
    chunks = iter((np.arange(6).reshape(-1, 1), np.array([[10], [11]]), np.array([[20]])))

    def predict(inputs: dict) -> np.ndarray:
        worker_threads.append(current_thread())
        chunk = next(chunks)
        if len(chunk) == 2:
            entered.set()
            assert release.wait(timeout=5)
        captured.append(inputs)
        return chunk

    model.reset.side_effect = lambda: worker_threads.append(current_thread())
    model.predict_action_chunk.side_effect = predict
    node = nodes.AsyncExecutionNode("async", model, task="pick")
    node.setup()
    try:
        _wait_for_idle(node)
        assert node(observation) == {}
        _wait_for_idle(node)
        for value in range(6):
            state.fill(value + 1)
            np.testing.assert_array_equal(node(observation)["action"], [value])
        assert entered.wait(timeout=5)
        state.fill(7)
        node.set_task("place")
        np.testing.assert_array_equal(node(observation)["action"], [5])
        release.set()
        _wait_for_idle(node)

        # Both rows from the second request have been covered by actual pops.
        # The repeated action during the underrun doesn't advance the cursor.
        np.testing.assert_array_equal(node(observation)["action"], [5])
        _wait_for_idle(node)
        np.testing.assert_array_equal(node(observation)["action"], [20])
    finally:
        release.set()
        node.stop()

    assert len(set(worker_threads)) == 1
    assert worker_threads[0] is not current_thread()
    assert not worker_threads[0].is_alive()
    assert captured[1][TASK] == ["pick"]
    assert captured[2][TASK] == ["place"]
    np.testing.assert_array_equal([row.item() for row in captured[1][STATE]], [4, 5])


@pytest.mark.parametrize("reset_model", [True, False])
def test_async_reset_discards_in_flight_inference(reset_model: bool) -> None:
    entered, release = Event(), Event()
    model = Mock(spec=InferenceModel, input_features=[], observation_history=None)

    def predict(_inputs: dict) -> np.ndarray:
        if model.predict_action_chunk.call_count == 1:
            entered.set()
            assert release.wait(timeout=5)
            return np.array([[1]])
        assert model.reset.call_count == 1 + reset_model
        return np.array([[2]])

    model.predict_action_chunk.side_effect = predict
    node = nodes.AsyncExecutionNode("async", model)
    observation = Mock(spec=RobotObservation, state=np.zeros(1), images=None)
    node.setup()
    try:
        _wait_for_idle(node)
        assert node(observation) == {}
        assert entered.wait(timeout=5)
        node.reset(reset_model=reset_model)
        assert node(observation) == {}
        assert model.reset.call_count == 1
        release.set()
        _wait_for_idle(node)
        assert node(observation) == {}
        _wait_for_idle(node)
        np.testing.assert_array_equal(node(observation)["action"], [2])
    finally:
        release.set()
        node.stop()


@pytest.mark.parametrize(("threshold", "pops_before_refill"), [(0.0, 8), (0.75, 3), (1.0, 1)])
def test_async_refills_at_configured_threshold(threshold: float, pops_before_refill: int) -> None:
    model = Mock(spec=InferenceModel, input_features=[], observation_history=None)
    model.predict_action_chunk.return_value = np.ones((8, 1), dtype=np.float32)
    queue = ChunkedActionQueue()
    node = nodes.AsyncExecutionNode("async", model, action_queue=queue, request_threshold=threshold)
    observation = Mock(spec=RobotObservation, state=np.zeros(1), images=None)
    node.setup()
    try:
        _wait_for_idle(node)
        assert node(observation) == {}
        _wait_for_idle(node)
        for _ in range(pops_before_refill):
            np.testing.assert_array_equal(node(observation)["action"], [1])
            assert not node._execution._busy
        assert queue.total_pops == pops_before_refill
        node(observation)
        _wait_for_idle(node)
    finally:
        node.stop()
    assert model.predict_action_chunk.call_count == 2


@pytest.mark.parametrize("threshold", [-0.1, 1.1, float("nan")])
def test_async_rejects_out_of_range_threshold(threshold: float) -> None:
    with pytest.raises(ValueError, match="request_threshold"):
        nodes.AsyncExecutionNode("async", Mock(spec=InferenceModel), request_threshold=threshold)


def test_async_rejects_rtc_exports() -> None:
    """Reject an RTC export before resetting the model at setup."""
    model = Mock(spec=InferenceModel, input_features=[SimpleNamespace(name=name) for name in RTC_INPUTS])
    node = nodes.AsyncExecutionNode("async", model)
    with pytest.raises(ExecutionModeError):
        node.setup()
    model.reset.assert_not_called()


def test_async_stops_the_worker_if_queue_setup_fails() -> None:
    """Clean up even if the graph never registers the node's stop hook."""
    model = Mock(spec=InferenceModel, input_features=[], observation_history=None)
    queue = Mock(spec=ChunkedActionQueue)
    queue.reset.side_effect = RuntimeError("queue reset failed")
    node = nodes.AsyncExecutionNode("async", model, action_queue=queue)
    try:
        with pytest.raises(RuntimeError, match="queue reset failed"):
            node.setup()
        assert not node._execution.alive
    finally:
        node.stop()


def test_background_node_connects_directly_to_robot_action() -> None:
    robot = Mock(spec=Robot)
    robot.is_connected.return_value = False
    robot.get_observation.return_value = Mock(spec=RobotObservation, state=np.zeros(1), images=None)
    model = Mock(spec=InferenceModel, input_features=[], observation_history=None)
    model.predict_action_chunk.return_value = np.ones((4, 1), dtype=np.float32)
    graph = Graph()
    control = graph.add_group("control", rate_hz=100)
    policy = nodes.AsyncExecutionNode("policy", model)
    resource = nodes.RobotResource(robot)
    observe = graph.add_node(nodes.RobotObservationNode("observe", resource), group=control)
    graph.add_node(policy, group=control)
    send = graph.add_node(nodes.RobotActionNode("send", resource), group=control)
    graph.connect(observe.output("observation"), policy.input("observation"))
    graph.connect(policy.output("action"), send.input("action"))

    with GraphExecutor(graph.compile()) as executor:
        executor.run(duration_s=0.1)

    assert executor.stats["send"].missing_input_skips >= 1
    assert robot.send_action.call_count >= 1
    np.testing.assert_array_equal(robot.send_action.call_args.args[0], [1])


def test_async_reports_prediction_failure_on_the_control_thread() -> None:
    model = Mock(spec=InferenceModel, input_features=[], observation_history=None)
    model.predict_action_chunk.side_effect = RuntimeError("prediction failed")
    node = nodes.AsyncExecutionNode("async", model)
    observation = Mock(spec=RobotObservation, state=np.zeros(1), images=None)
    node.setup()
    try:
        _wait_for_idle(node)
        assert node(observation) == {}
        worker = node._execution._thread
        assert worker is not None
        worker.join(timeout=5)
        assert not worker.is_alive()
        with pytest.raises(RuntimeError, match="prediction failed") as exc:
            node(observation)
        assert exc.value.__cause__ is model.predict_action_chunk.side_effect
    finally:
        node.stop()
