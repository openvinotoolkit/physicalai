# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
# ruff:file-ignore[undocumented-public-module, undocumented-public-class, undocumented-public-method, undocumented-public-init, assert, magic-value-comparison]

"""Construction round-trips for camera ``@export_config`` wiring."""

from __future__ import annotations

import json
from typing import Any

import pytest

from physicalai.capture.camera import Camera, ColorMode
from physicalai.config import Config


def _assert_construction_round_trip(camera: object) -> dict[str, Any]:
    assert Config.is_exportable(camera)
    assert isinstance(camera, Camera)
    config = Config.from_instance(camera)
    wire: dict[str, Any] = json.loads(json.dumps(config.to_dict()))
    restored = Config.from_dict(wire).instantiate(expected_type=Camera)
    assert type(restored) is type(camera)
    assert Config.from_instance(restored) == wire
    assert not restored.is_connected  # type: ignore[union-attr]
    return wire


# ---------------------------------------------------------------------------
# SharedCamera (construction recipe only — no publisher / SHM state)
# ---------------------------------------------------------------------------


class TestSharedCameraConfig:
    def test_spawn_recipe_round_trip(self) -> None:
        from physicalai.capture import SharedCamera

        camera = SharedCamera(
            camera={
                "class_path": "physicalai.capture.UVCCamera",
                "init_args": {"device": "/dev/video0", "width": 640, "height": 480, "fps": 30, "backend": "v4l2"},
            },
            color_mode=ColorMode.BGR,
            zero_copy=True,
            validate_on_connect=True,
            idle_timeout=1.5,
        )
        wire = _assert_construction_round_trip(camera)
        assert wire["class_path"] == "physicalai.capture.SharedCamera"
        assert wire["init_args"]["color_mode"] == "BGR"
        assert wire["init_args"]["zero_copy"] is True
        assert wire["init_args"]["validate_on_connect"] is True
        assert wire["init_args"]["idle_timeout"] == 1.5
        # service_name was derived, not caller-supplied — omitted from recipe.
        assert "service_name" not in wire["init_args"]
        nested = wire["init_args"]["camera"]
        assert isinstance(nested, dict)
        assert nested["class_path"] == "physicalai.capture.UVCCamera"
        assert nested["init_args"]["device"] == "/dev/video0"
        assert "_publisher" not in wire["init_args"]
        assert "_connected" not in wire["init_args"]
        assert "_node" not in wire["init_args"]

    @pytest.mark.parametrize(
        "defining",
        [
            "physicalai.capture.cameras.uvc._camera.UVCCamera",
            "physicalai_uvc_plugin.UVCCamera",
            "physicalai_uvc_plugin._camera.UVCCamera",
        ],
    )
    def test_defining_module_camera_path_round_trips_as_given(self, defining: str) -> None:
        from physicalai.capture import SharedCamera

        camera = SharedCamera(
            camera={
                "class_path": defining,
                "init_args": {"device": 0, "backend": "v4l2"},
            },
        )
        wire = _assert_construction_round_trip(camera)
        nested = wire["init_args"]["camera"]
        assert isinstance(nested, dict)
        # Stored as written; the terminal class name still derives one service name.
        assert nested["class_path"] == defining
        assert camera._service_name == "physicalai/camera/UVCCamera/0/frame"

    def test_attach_only_round_trip(self) -> None:
        from physicalai.capture import SharedCamera

        camera = SharedCamera(camera=None, service_name="physicalai/camera/UVCCamera/0/frame")
        wire = _assert_construction_round_trip(camera)
        assert wire["class_path"] == "physicalai.capture.SharedCamera"
        assert wire["init_args"]["camera"] is None
        assert wire["init_args"]["service_name"] == "physicalai/camera/UVCCamera/0/frame"

    def test_nested_recipe_is_not_instantiated(self) -> None:
        from physicalai.capture import SharedCamera

        config = Config(
            "physicalai.capture.SharedCamera",
            {
                "camera": {
                    "class_path": "physicalai.capture.UVCCamera",
                    "init_args": {"device": 0, "backend": "v4l2"},
                },
                "service_name": "physicalai/camera/UVCCamera/0/frame",
            },
        )
        restored = config.instantiate()
        assert isinstance(restored, SharedCamera)
        # The declared config arg stays a mapping — no UVCCamera is built here.
        assert restored._camera == config.init_args["camera"]
