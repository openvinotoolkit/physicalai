# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Construction round-trips for the RealSense driver."""

import json
import sys
from unittest.mock import MagicMock

import pytest

from physicalai.capture import Camera
from physicalai.config import Config


def test_round_trip(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "pyrealsense2", MagicMock())
    monkeypatch.delitem(sys.modules, "physicalai_realsense_plugin._camera", raising=False)
    from physicalai_realsense_plugin import RealSenseCamera

    camera = RealSenseCamera(serial_number="SN123", width=640, height=480, fps=30)
    assert Config.is_exportable(camera)
    assert isinstance(camera, Camera)
    wire = json.loads(json.dumps(Config.from_instance(camera).to_dict()))
    restored = Config.from_dict(wire).instantiate(expected_type=Camera)
    assert type(restored) is type(camera)
    assert Config.from_instance(restored) == wire
    assert not restored.is_connected
    assert wire["class_path"] == "physicalai.capture.RealSenseCamera"
    assert wire["init_args"] == {"serial_number": "SN123", "width": 640, "height": 480, "fps": 30}


@pytest.mark.parametrize("enable_depth", [False, True])
def test_depth_opt_in_round_trip(monkeypatch: pytest.MonkeyPatch, enable_depth: bool) -> None:
    monkeypatch.setitem(sys.modules, "pyrealsense2", MagicMock())
    monkeypatch.delitem(sys.modules, "physicalai_realsense_plugin._camera", raising=False)
    from physicalai_realsense_plugin import RealSenseCamera

    camera = RealSenseCamera(serial_number="SN123", enable_depth=enable_depth, depth_width=848, depth_height=480)
    wire = json.loads(json.dumps(Config.from_instance(camera).to_dict()))
    restored = Config.from_dict(wire).instantiate(expected_type=Camera)
    assert type(restored) is type(camera)
    assert Config.from_instance(restored) == wire
    assert not restored.is_connected
    assert wire["init_args"]["enable_depth"] is enable_depth
    assert wire["init_args"]["depth_width"] == 848
    assert wire["init_args"]["depth_height"] == 480
