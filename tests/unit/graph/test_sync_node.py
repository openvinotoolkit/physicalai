# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Tests for the synchronous execution node."""

from threading import Thread, current_thread
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from physicalai.capture import Camera, Frame
from physicalai.graph import Graph, GraphExecutor, nodes
from physicalai.inference import InferenceModel
from physicalai.inference.constants import IMAGES, RTC_INPUTS, STATE, TASK
from physicalai.inference.manifest import ObservationHistorySpec
from physicalai.robot import Robot, RobotObservation
from physicalai.runtime import ChunkedActionQueue, LerpSmoother
from physicalai.runtime.execution.base import ExecutionModeError


def test_sync_graph_consumes_each_chunk_and_uses_the_latest_task_on_refill() -> None:
    caller = current_thread()
    buffer = np.array([[0.25], [0.5]], dtype=np.float32)
    frame = Frame(data=np.ones((1, 2, 3), dtype=np.uint8), timestamp=1.0, sequence=0)
    robot = Mock(spec=Robot)
    robot.is_connected.return_value = False
    robot.get_observation.return_value = Mock(spec=RobotObservation, state=np.array([1.0, 2.0]), images=None)
    camera = Mock(spec=Camera, is_connected=False)
    camera.read_latest.return_value = frame

    model = Mock(spec=InferenceModel, input_features=[], observation_history=None)
    tasks: list[list[str]] = []

    def reset() -> None:
        assert current_thread() is caller

    def predict(inputs: dict) -> np.ndarray:
        assert current_thread() is caller
        np.testing.assert_array_equal(inputs[STATE], [[1.0, 2.0]])
        assert inputs[STATE].dtype == np.float32
        np.testing.assert_array_equal(inputs[IMAGES], frame.data[None, ...])
        tasks.append(inputs[TASK])
        return buffer

    model.reset.side_effect = reset
    model.predict_action_chunk.side_effect = predict
    sync = nodes.SyncExecutionNode("sync", model, camera_names=("self",), task="pick")

    def send_action(_action: np.ndarray) -> None:
        if robot.send_action.call_count == 1:
            sync.set_task("place")

    robot.send_action.side_effect = send_action
    graph = Graph()
    control = graph.add_group("control", rate_hz=100)
    resource = nodes.RobotResource(robot)
    observe = graph.add_node(nodes.RobotObservationNode("observe", resource), group=control)
    capture = graph.add_node(nodes.CameraNode("capture", camera), group=control)
    graph.add_node(sync, group=control)
    send = graph.add_node(nodes.RobotActionNode("send", resource), group=control)
    graph.connect(observe.output("observation"), sync.input("observation"))
    graph.connect(capture.output("frame"), sync.input("self"))
    graph.connect(sync.output("action"), send.input("action"))

    with GraphExecutor(graph.compile()) as executor:
        executor.run(duration_s=0.1)

    model.reset.assert_called_once_with()
    model.close.assert_not_called()
    buffer.fill(0)
    actions = [call.args[0] for call in robot.send_action.call_args_list]
    assert len(actions) >= 3
    np.testing.assert_array_equal(actions, [[(0.25, 0.5)[index % 2]] for index in range(len(actions))])
    assert len(tasks) == (len(actions) + 1) // 2
    assert tasks[0] == ["pick"]
    assert all(task == ["place"] for task in tasks[1:])


def test_sync_setup_discards_buffered_actions_and_preserves_task_changes() -> None:
    model = Mock(spec=InferenceModel, input_features=[], observation_history=None)
    model.predict_action_chunk.side_effect = [np.array([[1.0], [2.0]]), np.array([[3.0]])]
    sync = nodes.SyncExecutionNode("sync", model, task="pick")
    observation = Mock(spec=RobotObservation, state=np.array([1.0]), images=None)

    sync.setup()
    np.testing.assert_array_equal(sync(observation)["action"], [1.0])
    sync.set_task(None)
    sync.setup()
    np.testing.assert_array_equal(sync(observation)["action"], [3.0])

    assert model.reset.call_count == 2
    assert TASK not in model.predict_action_chunk.call_args.args[0]


@pytest.mark.parametrize("chunk", [np.empty((0, 2)), np.empty((2, 0)), np.empty(2), np.empty((1, 2, 3))])
def test_sync_rejects_malformed_chunks(chunk: np.ndarray) -> None:
    model = Mock(spec=InferenceModel, input_features=[], observation_history=None)
    model.predict_action_chunk.return_value = chunk
    sync = nodes.SyncExecutionNode("sync", model)
    observation = Mock(spec=RobotObservation, state=np.array([1.0]), images=None)
    sync.setup()

    with pytest.raises(ValueError, match="nonempty"):
        sync(observation)


@pytest.mark.parametrize("live_reset", [False, True])
def test_sync_records_history_between_predictions_and_clears_it_on_reset(live_reset: bool) -> None:
    model = Mock(
        spec=InferenceModel, input_features=[], observation_history=ObservationHistorySpec(n_obs_steps=3, stride=2)
    )
    model.predict_action_chunk.return_value = np.ones((4, 1), dtype=np.float32)
    sync = nodes.SyncExecutionNode("sync", model, camera_names=("wrist",), task="pick", request_threshold=0.0)
    state = np.zeros(1, dtype=np.float32)
    pixels = np.zeros((1, 2, 3), dtype=np.uint8)
    observation = Mock(spec=RobotObservation, state=state, images=None)
    camera_frame = Frame(data=pixels, timestamp=0.0, sequence=0)
    sync.setup()

    for value in range(5):
        state.fill(value)
        pixels.fill(value)
        sync(observation, wrist=camera_frame)

    assert model.predict_action_chunk.call_count == 2
    if live_reset:
        requester = Thread(target=sync.reset)
        requester.start()
        requester.join()
        model.reset.assert_called_once_with()
    else:
        sync.setup()
    state.fill(9)
    pixels.fill(9)
    sync(observation, wrist=camera_frame)

    assert model.predict_action_chunk.call_count == 3
    assert model.reset.call_count == 2
    for call, expected in zip(
        model.predict_action_chunk.call_args_list, ([0, 0, 0], [0, 2, 4], [9, 9, 9]), strict=True
    ):
        inputs = call.args[0]
        assert inputs[TASK] == ["pick"]
        np.testing.assert_array_equal([step.item() for step in inputs[STATE]], expected)
        np.testing.assert_array_equal([step[0, 0, 0, 0] for step in inputs[IMAGES]], expected)


def test_sync_drains_the_chunk_before_refilling_by_default() -> None:
    """Use the strategy's full-chunk default in the graph."""
    model = Mock(spec=InferenceModel, input_features=[], observation_history=None)
    model.predict_action_chunk.side_effect = [np.arange(4)[:, None], np.arange(4, 8)[:, None]]
    sync = nodes.SyncExecutionNode("sync", model)
    observation = Mock(spec=RobotObservation, state=np.zeros(1), images=None)
    sync.setup()

    actions = [sync(observation)["action"].item() for _ in range(5)]

    np.testing.assert_array_equal(actions, [0, 1, 2, 3, 4])
    assert model.predict_action_chunk.call_count == 2


def test_sync_blends_a_refill_using_the_supplied_queue() -> None:
    """Blend the remaining tail before sending the next action."""
    model = Mock(spec=InferenceModel, input_features=[], observation_history=None)
    model.predict_action_chunk.side_effect = [np.arange(6)[:, None], np.full((6, 1), 11)]
    queue = ChunkedActionQueue(smoother=LerpSmoother(duration_frames=2))
    node = nodes.SyncExecutionNode("sync", model, action_queue=queue, request_threshold=0.5)
    observation = Mock(spec=RobotObservation, state=np.zeros(1), images=None)

    node.setup()
    actions = [node(observation)["action"].item() for _ in range(7)]

    np.testing.assert_array_equal(actions, [0, 1, 2, 3, 4, 8, 11])


def test_sync_publishes_fresh_arrays_even_if_the_queue_reuses_its_buffer() -> None:
    """Keep publication identity and contents independent of the queue's storage."""

    class ReusingQueue(ChunkedActionQueue):
        def __init__(self) -> None:
            super().__init__()
            self.buffer = np.empty(1, dtype=np.float32)

        def pop(self) -> np.ndarray | None:
            action = super().pop()
            if action is None:
                return None
            np.copyto(self.buffer, action)
            return self.buffer

    model = Mock(spec=InferenceModel, input_features=[], observation_history=None)
    model.predict_action_chunk.return_value = np.array([[1.0], [2.0]], dtype=np.float32)
    node = nodes.SyncExecutionNode("sync", model, action_queue=ReusingQueue())
    observation = Mock(spec=RobotObservation, state=np.zeros(1), images=None)
    node.setup()

    first = node(observation)["action"]
    second = node(observation)["action"]

    assert first is not second
    np.testing.assert_array_equal(first, [1.0])
    np.testing.assert_array_equal(second, [2.0])


@pytest.mark.parametrize("restart", [False, True])
def test_sync_reset_can_preserve_model_state(restart: bool) -> None:
    """Drop old actions while keeping model state across a reset, including across setups."""
    model = Mock(spec=InferenceModel, input_features=[], observation_history=None)
    model.predict_action_chunk.side_effect = [np.array([[1], [2]]), np.array([[3]])]
    node = nodes.SyncExecutionNode("sync", model)
    observation = Mock(spec=RobotObservation, state=np.zeros(1), images=None)
    node.setup()
    np.testing.assert_array_equal(node(observation)["action"], [1])

    if restart:
        node.stop()
    node.reset(reset_model=False)
    if restart:
        node.setup()

    np.testing.assert_array_equal(node(observation)["action"], [3])
    model.reset.assert_called_once_with()


def test_sync_rejects_rtc_exports() -> None:
    """Reject an RTC export before resetting the model at setup."""
    model = Mock(spec=InferenceModel, input_features=[SimpleNamespace(name=name) for name in RTC_INPUTS])
    node = nodes.SyncExecutionNode("sync", model)
    with pytest.raises(ExecutionModeError, match="exported with real-time chunking"):
        node.setup()

    model.reset.assert_not_called()


@pytest.mark.parametrize("camera_names", [("front", "front"), ("observation",), ("",)])
def test_sync_rejects_invalid_camera_names(camera_names: tuple[str, ...]) -> None:
    model = Mock(spec=InferenceModel)
    with pytest.raises(ValueError, match="camera port name"):
        nodes.SyncExecutionNode("sync", model, camera_names=camera_names)
