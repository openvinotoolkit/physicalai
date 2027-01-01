# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Construction and identity round-trips for the UVC driver."""

from __future__ import annotations

import json
import sys
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

from physicalai.capture import Camera, ColorMode
from physicalai.config import Config
from physicalai_uvc_plugin import UVCCamera


def _assert_construction_round_trip(camera: Camera) -> dict[str, Any]:
    assert Config.is_exportable(camera)
    config = Config.from_instance(camera)
    wire = json.loads(json.dumps(config.to_dict()))
    restored = Config.from_dict(wire).instantiate(expected_type=Camera)
    assert type(restored) is type(camera)
    assert Config.from_instance(restored) == wire
    assert not restored.is_connected
    return wire


class TestUVCCameraConfig:
    def test_v4l2_backend_round_trip(self) -> None:
        camera = UVCCamera(device=0, width=640, height=480, fps=30, backend="v4l2")
        wire = _assert_construction_round_trip(camera)
        assert wire["class_path"] == "physicalai.capture.UVCCamera"
        assert wire["init_args"]["device"] == 0
        assert wire["init_args"]["backend"] == "v4l2"
        assert wire["init_args"]["width"] == 640

    @pytest.mark.parametrize(
        ("found", "expected"),
        [
            ("/dev/video5", "/dev/video5"),  # replugged: the stored index 3 is stale
            (None, "/dev/video3"),  # no match: fall back to the stored index
        ],
    )
    def test_v4l2_backend_accepts_hardware_payload(self, found: str | None, expected: str) -> None:
        from physicalai.capture.errors import CaptureError
        from physicalai_uvc_plugin import v4l2

        camera = UVCCamera(device={"index": 3, "bus": "usb-1"}, backend="v4l2")
        lookup = patch.object(
            v4l2,
            "find_v4l2_device",
            return_value=found,
            side_effect=None if found else CaptureError("no match"),
        )
        with (
            lookup,
            patch("physicalai_uvc_plugin._camera.fix_zero_frame_intervals"),
            patch.object(camera._inner, "connect"),
        ):
            camera.connect()

        assert camera._inner.device_id == expected

    @pytest.mark.parametrize("backend", ["omnicamera", "v4l2"])
    def test_frame_intervals_are_repaired_before_the_device_opens(self, backend: str) -> None:
        events: list[str] = []
        camera = UVCCamera(device=0, backend=backend)
        with (
            patch(
                "physicalai_uvc_plugin._camera.fix_zero_frame_intervals",
                side_effect=lambda: events.append("repair"),
            ),
            patch.object(camera._inner, "connect", side_effect=lambda **_kw: events.append("connect")),
        ):
            camera.connect()

        assert events == ["repair", "connect"]

    def test_color_mode_enum_round_trips_as_string(self) -> None:
        camera = UVCCamera(device=1, color_mode=ColorMode.BGR, backend="v4l2")
        wire = _assert_construction_round_trip(camera)
        assert wire["init_args"]["color_mode"] == "BGR"

    def test_from_instance_instantiate_without_json_detour(self) -> None:
        camera = UVCCamera(device=1, color_mode=ColorMode.BGR, backend="v4l2")
        config = Config.from_instance(camera)
        assert config.init_args["color_mode"] == "BGR"
        assert not isinstance(config.init_args["color_mode"], ColorMode)
        restored = config.instantiate(expected_type=Camera)
        assert type(restored) is UVCCamera
        assert restored.color_mode is ColorMode.BGR
        assert not restored.is_connected
        schema_free = config.instantiate()
        assert type(schema_free) is UVCCamera
        assert schema_free.color_mode is ColorMode.BGR


@pytest.mark.parametrize(
    "device",
    [
        pytest.param({"uuid": "0x21230000c456366"}, id="macos-hex-uuid"),
        pytest.param({"serial": "200901010001"}, id="numeric-serial"),
        pytest.param({"index": 2}, id="int-index"),
        pytest.param({"uuid": "6C707041-05AC-0010-0005-000000000001"}, id="plain-uuid"),
    ],
)
def test_identity_dict_is_kept_as_given(monkeypatch: pytest.MonkeyPatch, device: dict[str, str | int]) -> None:
    # Native identity matching uses exact values, including their string/int types.
    monkeypatch.setitem(sys.modules, "pynokhwa", MagicMock())
    monkeypatch.delitem(sys.modules, "physicalai_uvc_plugin._omnicamera", raising=False)
    from physicalai_uvc_plugin._omnicamera import OmniCamera

    camera = Config("physicalai.capture.UVCCamera", {"device": device}).instantiate(expected_type=Camera)
    assert isinstance(camera, UVCCamera)
    assert camera._device == device
    assert isinstance(camera._inner, OmniCamera)
    assert camera._inner._device_id_raw == device
