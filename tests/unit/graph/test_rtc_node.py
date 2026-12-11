# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Tests for RTC execution through a graph node."""

from threading import Event, current_thread
from time import monotonic, sleep
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from physicalai.graph.nodes import RTCExecutionNode
from physicalai.inference import InferenceModel
from physicalai.inference.constants import ACTION, PREV_CHUNK_LEFT_OVER, RTC_EXECUTION_HORIZON, RTC_INPUTS, STATE
from physicalai.robot import RobotObservation
from physicalai.runtime import RTCActionQueue
from physicalai.runtime.execution.base import ExecutionModeError


def test_rtc_node_rejects_non_rtc_exports_at_setup() -> None:
    """Reject a non-RTC export before resetting the model at setup."""
    model = Mock(spec=InferenceModel, input_features=[SimpleNamespace(name=STATE)])
    node = RTCExecutionNode("rtc", model, rate_hz=30)
    with pytest.raises(ExecutionModeError, match="exported without real-time chunking"):
        node.setup()
    model.reset.assert_not_called()


def test_rtc_stops_the_worker_if_queue_setup_fails() -> None:
    """Clean up even if the graph never registers the node's stop hook."""
    inputs = [SimpleNamespace(name=name, shape=(4, 1)) for name in RTC_INPUTS]
    model = Mock(spec=InferenceModel, input_features=inputs, observation_history=None)
    queue = Mock(spec=RTCActionQueue)
    queue.reset.side_effect = RuntimeError("queue reset failed")
    node = RTCExecutionNode("rtc", model, rate_hz=30, horizon=2, action_queue=queue)
    try:
        with pytest.raises(RuntimeError, match="queue reset failed"):
            node.setup()
        assert node._execution._thread is None
    finally:
        node.stop()


def test_rtc_node_guides_from_the_request_cursor_and_trims_consumed_actions() -> None:
    inputs = [SimpleNamespace(name=name, shape=(6, 2)) for name in RTC_INPUTS]
    model = Mock(spec=InferenceModel, input_features=inputs, observation_history=None)
    observation = Mock(spec=RobotObservation, state=np.zeros(3), images=None)
    first_chunk = np.repeat(np.arange(6, dtype=np.float32)[:, None], 2, axis=1)
    refill_entered, release_refill = Event(), Event()

    def predict(payload: dict) -> dict:
        if model.call_count == 1:
            np.testing.assert_array_equal(payload[PREV_CHUNK_LEFT_OVER], np.zeros((1, 6, 2)))
            return {ACTION: first_chunk}
        refill_entered.set()
        assert release_refill.wait(timeout=5)
        return {ACTION: first_chunk + 100}

    model.side_effect = predict
    queue = RTCActionQueue()
    node = RTCExecutionNode("rtc", model, rate_hz=1, horizon=2, action_queue=queue)
    node.setup()
    try:
        assert node(observation) == {}
        deadline = monotonic() + 5
        while node._execution.inference_count < 1:
            assert monotonic() < deadline
            sleep(0.001)
        for value in range(5):
            np.testing.assert_array_equal(node(observation)["action"], [value, value])
        assert queue.total_pops == 5
        assert refill_entered.wait(timeout=5)
        refill = model.call_args.args[0]
        np.testing.assert_array_equal(refill[PREV_CHUNK_LEFT_OVER][0, :2], first_chunk[4:])
        assert refill[RTC_EXECUTION_HORIZON] == 2
        release_refill.set()
        deadline = monotonic() + 5
        while node._execution.inference_count < 2:
            assert monotonic() < deadline
            sleep(0.001)
        np.testing.assert_array_equal(node(observation)["action"], [101, 101])
    finally:
        release_refill.set()
        node.stop()
    model.reset.assert_called_once_with()


def test_rtc_node_reset_discards_inflight_actions_without_blocking_the_tick() -> None:
    inputs = [SimpleNamespace(name=name, shape=(4, 1)) for name in RTC_INPUTS]
    model = Mock(spec=InferenceModel, input_features=inputs, observation_history=None)
    observation = Mock(spec=RobotObservation, state=np.zeros(1), images=None)
    entered, release = Event(), Event()
    reset_threads = []
    model.reset.side_effect = lambda: reset_threads.append(current_thread())

    def predict(_payload: dict) -> dict:
        if model.call_count == 1:
            entered.set()
            assert release.wait(timeout=5)
            return {ACTION: np.ones((4, 1))}
        assert model.reset.call_count == 2
        return {ACTION: np.full((4, 1), 2)}

    model.side_effect = predict
    node = RTCExecutionNode("rtc", model, rate_hz=30, horizon=2)
    node.setup()
    try:
        assert node(observation) == {}
        assert entered.wait(timeout=5)
        node.reset()
        assert node(observation) == {}
        assert model.reset.call_count == 1
        release.set()
        deadline = monotonic() + 5
        while node._execution.inference_count < 1:
            assert monotonic() < deadline
            sleep(0.001)
        np.testing.assert_array_equal(node(observation)["action"], [2])
    finally:
        release.set()
        node.stop()
    assert len(set(reset_threads)) == 1
    assert reset_threads[0] is not current_thread()
