# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Tests for camera lifecycle and frame delivery in the graph."""

from unittest.mock import Mock, call

import numpy as np
import pytest

from physicalai.capture import Camera, CaptureError, Frame
from physicalai.graph import Graph, GraphExecutor
from physicalai.graph.nodes import CameraNode


def test_camera_node_publishes_the_same_cached_frame_each_time() -> None:
    frame = Frame(data=np.zeros((1, 1, 3), dtype=np.uint8), timestamp=1.0, sequence=7)
    camera = Mock(spec=Camera, is_connected=False)
    camera.read_latest.return_value = frame
    node = CameraNode("camera", camera)

    node.setup()
    try:
        assert node()["frame"] is frame
        assert node()["frame"] is frame
        assert frame.data.flags.writeable
    finally:
        node.stop()

    assert camera.mock_calls == [call.connect(), call.read_latest(), call.read_latest(), call.disconnect()]


def test_camera_node_leaves_an_existing_connection_alone() -> None:
    camera = Mock(spec=Camera, is_connected=True)
    node = CameraNode("camera", camera)

    with pytest.raises(RuntimeError, match="requires a disconnected camera"):
        node.setup()

    camera.connect.assert_not_called()
    camera.disconnect.assert_not_called()


def test_camera_node_disconnects_when_setup_fails() -> None:
    camera = Mock(spec=Camera, is_connected=False)
    camera.connect.side_effect = CaptureError("camera failed to connect")

    with pytest.raises(CaptureError, match="camera failed to connect"):
        CameraNode("camera", camera).setup()

    camera.disconnect.assert_called_once_with()


def test_camera_node_surfaces_read_errors_and_disconnects_after_link_loss() -> None:
    camera = Mock(spec=Camera, is_connected=False)

    def lose_connection() -> None:
        camera.is_connected = False
        raise CaptureError("camera link lost")

    camera.read_latest.side_effect = lose_connection
    graph = Graph()
    graph.add_node(CameraNode("camera", camera), rate_hz=50)

    with pytest.raises(CaptureError, match="camera link lost"), GraphExecutor(graph.compile()) as executor:
        camera.is_connected = True
        executor.run(duration_s=1.0)

    camera.disconnect.assert_called_once_with()
