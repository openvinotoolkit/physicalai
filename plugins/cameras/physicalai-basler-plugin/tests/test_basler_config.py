# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Construction round-trips for the Basler driver."""

import json
import sys
from unittest.mock import MagicMock

import pytest

from physicalai.capture import Camera
from physicalai.config import Config


def test_round_trip(monkeypatch: pytest.MonkeyPatch) -> None:
    for sdk in ("pypylon", "pypylon.pylon", "pypylon.genicam", "cv2"):
        monkeypatch.setitem(sys.modules, sdk, MagicMock())
    monkeypatch.delitem(sys.modules, "physicalai_basler_plugin._camera", raising=False)
    from physicalai_basler_plugin import BaslerCamera

    camera = BaslerCamera(serial_number="BAS-1", fps=15, width=800, height=600)
    assert Config.is_exportable(camera)
    assert isinstance(camera, Camera)
    wire = json.loads(json.dumps(Config.from_instance(camera).to_dict()))
    restored = Config.from_dict(wire).instantiate(expected_type=Camera)
    assert type(restored) is type(camera)
    assert Config.from_instance(restored) == wire
    assert not restored.is_connected
    assert wire["class_path"] == "physicalai.capture.BaslerCamera"
    assert wire["init_args"]["serial_number"] == "BAS-1"
    assert wire["init_args"]["fps"] == 15
    assert wire["init_args"]["width"] == 800
    assert wire["init_args"]["height"] == 600
