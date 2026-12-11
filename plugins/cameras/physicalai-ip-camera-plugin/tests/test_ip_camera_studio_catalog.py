# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Tests for the IP camera Studio catalog integration."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

import physicalai_studio_plugin

if not hasattr(physicalai_studio_plugin, "CameraCatalogDefinition"):
    pytest.skip("requires physicalai-studio-plugin camera catalog API", allow_module_level=True)


class _FakeRegistry:
    def __init__(self) -> None:
        self.definitions: list[object] = []

    def register_camera(self, definition: object) -> None:
        self.definitions.append(definition)


def test_registers_stable_ip_camera_definition() -> None:
    from physicalai_ip_camera_plugin.studio_catalog import register_physicalai_studio_plugin

    registry = _FakeRegistry()
    register_physicalai_studio_plugin(registry)

    assert len(registry.definitions) == 1
    definition = registry.definitions[0]
    assert definition.type == "ipcam"
    assert definition.display_name == "IP Camera"


def test_payload_exposes_endpoint_and_stream_profile_controls() -> None:
    from physicalai_ip_camera_plugin.studio_catalog import IPCameraPayload

    payload = IPCameraPayload(url="rtsp://camera.example.test/stream")
    assert payload.model_dump() == {
        "url": "rtsp://camera.example.test/stream",
        "width": None,
        "height": None,
        "fps": 25,
    }

    schema = IPCameraPayload.model_json_schema()
    controls = schema["x-physicalai-ui"]
    assert controls == [{"kind": "field", "name": "url", "fingerprint_key": "url"}]
    assert schema["properties"]["url"]["title"] == "Stream URL"
    assert schema["x-physicalai-form-defaults"] == {"width": 640, "height": 480, "fps": 30, "url": ""}


def test_builder_returns_plain_runtime_ip_camera() -> None:
    from physicalai.capture import IPCamera
    from physicalai_ip_camera_plugin.studio_catalog import IPCameraPayload, build_ip_camera

    camera = build_ip_camera(
        SimpleNamespace(
            payload=IPCameraPayload(url="rtsp://camera.example.test/stream", width=1280, height=720, fps=15)
        )
    )

    assert isinstance(camera, IPCamera)
    assert camera._url == "rtsp://camera.example.test/stream"  # noqa: SLF001
    assert (camera._requested_width, camera._requested_height, camera._fps) == (1280, 720, 15)  # noqa: SLF001
