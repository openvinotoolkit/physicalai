# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0


"""Studio catalog entry for the Runtime-provided RealSense camera adapter."""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING, Any, Literal, Protocol, override

from physicalai_studio_plugin import (
    CameraCatalogDefinition,
    CameraDeviceInfo,
    CameraFormat,
    CameraProbe,
    camera_field_ui,
    camera_payload_ui,
)
from pydantic import BaseModel, ConfigDict, Field

if TYPE_CHECKING:
    from physicalai_studio_plugin import CatalogCamera

    from physicalai.capture import Camera
    from physicalai.capture.discovery import DeviceInfo


class _CameraCatalogRegistry(Protocol):
    """Subset of the combined Studio registry used by this plugin."""

    def register_camera(self, definition: CameraCatalogDefinition[Any]) -> None:
        """Register a camera definition."""


class RealSenseCameraPayload(BaseModel):
    """RGB stream configuration for a RealSense camera.

    Hardware identity belongs to Studio's outer camera record. The selected
    device's serial number is therefore stored in its fingerprint, not here.
    """

    width: int = Field(
        default=640,
        ge=424,
        le=1920,
        description="RGB frame width in pixels.",
        json_schema_extra=camera_field_ui({"stream_profile_field": "width"}),
    )
    height: int = Field(
        default=480,
        ge=240,
        le=1080,
        description="RGB frame height in pixels.",
        json_schema_extra=camera_field_ui({"stream_profile_field": "height"}),
    )
    fps: int = Field(
        default=30,
        ge=6,
        le=90,
        description="RGB frames per second.",
        json_schema_extra=camera_field_ui({"stream_profile_field": "fps"}),
    )

    # Retain the legacy Studio payload fields when persisted cameras are migrated.
    depth_range_min: float = Field(0.3, ge=0.1, le=5.0, description="Minimum depth detection range in meters")
    depth_range_max: float = Field(3.0, ge=1.0, le=10.0, description="Maximum depth detection range in meters")
    output_type: Literal["color", "depth", "both"] = Field("color", description="Type of output frames")

    model_config = ConfigDict(
        json_schema_extra=camera_payload_ui(
            [
                {"kind": "camera_device"},
                {
                    "kind": "stream_profile",
                    "bind": {"width": "width", "height": "height", "fps": "fps"},
                },
            ],
        ),
    )


def _serial_from_fingerprint(fingerprint: dict[str, object]) -> str:
    """Extract the required, stable RealSense serial number from a fingerprint.

    Returns:
        The selected camera serial number.

    Raises:
        ValueError: The fingerprint does not contain a non-empty serial number.
    """
    serial = fingerprint.get("serial")
    if not isinstance(serial, str) or not serial:
        msg = "RealSense camera fingerprint must include a non-empty 'serial' value"
        raise ValueError(msg)
    return serial


def _camera_device_info(device: DeviceInfo) -> CameraDeviceInfo:
    """Translate Runtime discovery metadata to the catalog's vendor-neutral shape.

    Returns:
        The device information used by Studio camera catalog endpoints.

    Raises:
        ValueError: Runtime discovery returned no serial number for the device.
    """
    serial = device.hardware_payload.get("serial") if device.hardware_payload else device.device_id
    if not isinstance(serial, str) or not serial:
        msg = "Runtime returned a RealSense device without a serial number"
        raise ValueError(msg)
    return CameraDeviceInfo(
        fingerprint={"serial": serial},
        hardware_name=device.name or device.model or f"RealSense {serial}",
    )


class RealSenseCameraProbe(CameraProbe[RealSenseCameraPayload]):
    """Discover RealSense devices and their RGB profiles without opening a stream."""

    @override
    async def discover(self, *, only_usable: bool = True) -> list[CameraDeviceInfo]:
        """Return currently attached RealSense cameras, keyed by serial number."""
        from ._camera import (
            RealSenseCamera,  # ruff: ignore[import-outside-top-level] - native SDK is not needed for registration.
        )

        _ = only_usable  # Runtime's RealSense enumeration does not distinguish cameras in use.
        devices = await asyncio.to_thread(RealSenseCamera.discover)
        results: list[CameraDeviceInfo] = []
        for device in devices:
            try:
                results.append(_camera_device_info(device))
            except ValueError:
                continue
        return results

    @override
    async def query_formats(
        self,
        fingerprint: dict[str, object],
        payload: RealSenseCameraPayload | None = None,
    ) -> list[CameraFormat]:
        """Return RGB width, height, and FPS combinations for the selected camera."""
        from ._camera import (
            RealSenseCamera,  # ruff: ignore[import-outside-top-level] - native SDK is not needed for registration.
        )

        _ = payload
        serial = _serial_from_fingerprint(fingerprint)
        profiles = await asyncio.to_thread(RealSenseCamera.query_formats, serial)
        return [CameraFormat(width=width, height=height, fps=fps) for width, height, fps in profiles]

    @override
    async def is_online(self, fingerprint: dict[str, object], payload: RealSenseCameraPayload) -> bool:
        """Return whether the serial number in the selected fingerprint is attached."""
        _ = payload
        serial = _serial_from_fingerprint(fingerprint)
        return any(device.fingerprint.get("serial") == serial for device in await self.discover())


def build_realsense_camera(camera: CatalogCamera[RealSenseCameraPayload]) -> Camera:
    """Build the plain Runtime camera; Studio adds shared transport separately.

    Returns:
        An unconnected Runtime camera for Studio to wrap in ``SharedCamera``.
    """
    from ._camera import RealSenseCamera  # ruff: ignore[import-outside-top-level] - keep the capture backend lazy.

    payload = camera.payload
    if not isinstance(payload, RealSenseCameraPayload):
        payload = RealSenseCameraPayload.model_validate(payload)
    serial = _serial_from_fingerprint(camera.fingerprint)
    return RealSenseCamera(
        serial_number=serial,
        width=payload.width,
        height=payload.height,
        fps=payload.fps,
        enable_depth=payload.output_type in {"depth", "both"},
    )


_REALSENSE_DEFINITION = CameraCatalogDefinition(
    type="realsense",
    display_name="Realsense",
    camera_payload=RealSenseCameraPayload,
    camera_builder=build_realsense_camera,
    probe=RealSenseCameraProbe(),
)


def register_physicalai_studio_plugin(registry: _CameraCatalogRegistry) -> None:
    """Register the RealSense camera type with Physical AI Studio."""
    registry.register_camera(_REALSENSE_DEFINITION)
