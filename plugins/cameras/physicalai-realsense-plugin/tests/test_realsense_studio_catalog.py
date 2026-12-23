# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Tests for the RealSense Studio camera catalog integration."""

from __future__ import annotations

import pytest

import physicalai_studio_plugin

if not hasattr(physicalai_studio_plugin, "CameraCatalogDefinition"):
    pytest.skip("requires physicalai-studio-plugin camera catalog API", allow_module_level=True)


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


class _FakeRegistry:
    def __init__(self) -> None:
        self.definitions: list[object] = []

    def register_camera(self, definition: object) -> None:
        self.definitions.append(definition)


class _CatalogCamera:
    def __init__(self, payload: object, fingerprint: dict[str, object]) -> None:
        self.payload = payload
        self.fingerprint = fingerprint


def test_registers_realsense_camera_definition() -> None:
    from physicalai_realsense_plugin.studio_catalog import register_physicalai_studio_plugin

    registry = _FakeRegistry()
    register_physicalai_studio_plugin(registry)

    assert len(registry.definitions) == 1
    definition = registry.definitions[0]
    assert definition.type == "realsense"
    assert definition.display_name == "RealSense"


def test_payload_has_rgb_defaults_and_camera_controls() -> None:
    from physicalai_realsense_plugin.studio_catalog import RealSenseCameraPayload

    payload = RealSenseCameraPayload()
    assert (payload.width, payload.height, payload.fps) == (640, 480, 30)

    schema = RealSenseCameraPayload.model_json_schema()
    controls = schema["x-physicalai-ui"]
    assert controls[0]["kind"] == "camera_device"
    assert controls[1] == {
        "kind": "stream_profile",
        "bind": {"width": "width", "height": "height", "fps": "fps"},
    }


@pytest.mark.anyio
async def test_probe_uses_serial_discovery_and_profiles(monkeypatch: pytest.MonkeyPatch) -> None:
    from physicalai.capture.discovery import DeviceInfo
    from physicalai_realsense_plugin.studio_catalog import RealSenseCameraProbe, RealSenseCameraPayload

    monkeypatch.setattr(
        "physicalai.capture.RealSenseCamera.discover",
        lambda: [
            DeviceInfo(
                device_id="SN-001",
                index=0,
                name="Intel RealSense D455",
                driver="realsense",
                hardware_payload={"serial": "SN-001"},
            ),
        ],
    )
    monkeypatch.setattr(
        "physicalai.capture.RealSenseCamera.query_formats",
        lambda serial: [(640, 480, 30), (1280, 720, 15)] if serial == "SN-001" else [],
    )

    probe = RealSenseCameraProbe()
    devices = await probe.discover()
    assert devices[0].fingerprint == {"serial": "SN-001"}
    assert devices[0].hardware_name == "Intel RealSense D455"

    formats = await probe.query_formats({"serial": "SN-001"})
    assert [(item.width, item.height, item.fps) for item in formats] == [(640, 480, 30), (1280, 720, 15)]
    assert await probe.is_online({"serial": "SN-001"}, RealSenseCameraPayload())


def test_builder_returns_runtime_realsense_camera() -> None:
    from physicalai.capture import RealSenseCamera
    from physicalai_realsense_plugin.studio_catalog import RealSenseCameraPayload, build_realsense_camera

    camera = build_realsense_camera(
        _CatalogCamera(RealSenseCameraPayload(width=1280, height=720, fps=15), {"serial": "SN-001"})
    )

    assert isinstance(camera, RealSenseCamera)
    assert camera.device_id == "realsense:SN-001"
    assert (camera._width, camera._height, camera._fps) == (1280, 720, 15)  # noqa: SLF001


def test_builder_rejects_fingerprint_without_serial() -> None:
    from physicalai_realsense_plugin.studio_catalog import RealSenseCameraPayload, build_realsense_camera

    with pytest.raises(ValueError, match="serial"):
        build_realsense_camera(_CatalogCamera(RealSenseCameraPayload(), {}))


@pytest.mark.parametrize(("output_type", "enable_depth"), [("color", False), ("depth", True), ("both", True)])
def test_builder_preserves_depth_in_exported_recipe(output_type: str, enable_depth: bool) -> None:
    """Keep the depth setting when rebuilding cameras from existing Studio payloads."""
    from physicalai_realsense_plugin.studio_catalog import RealSenseCameraPayload, build_realsense_camera

    from physicalai.config import Config

    payload = RealSenseCameraPayload.model_validate({"output_type": output_type})
    camera = build_realsense_camera(_CatalogCamera(payload, {"serial": "SN-001"}))

    assert Config.from_instance(camera).to_dict()["init_args"]["enable_depth"] is enable_depth
