# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""USB camera catalog; importing it does not access a camera or load its SDK."""

from __future__ import annotations

import asyncio
import json
from itertools import starmap
from typing import TYPE_CHECKING, Any

from physicalai_studio_plugin import (
    CameraCatalogDefinition,
    CameraDeviceInfo,
    CameraFormat,
    CameraProbe,
    camera_payload_ui,
)
from pydantic import BaseModel, ConfigDict, Field
from typing_extensions import override

from .frame_interval import fix_zero_frame_intervals

if TYPE_CHECKING:
    from physicalai_studio_plugin import CatalogCamera, CatalogRegistry

    from physicalai.capture import Camera


class USBCameraPayload(BaseModel):
    """Configuration for a USB camera stream."""

    width: int = Field(..., ge=160, le=4096, description="Frame width in pixels")
    height: int = Field(..., ge=120, le=2160, description="Frame height in pixels")
    fps: int = Field(..., ge=1, le=120, description="Frames per second")
    exposure: int | None = Field(None, ge=-13, le=-1, description="Manual exposure value (-13 to -1)")
    gain: int | None = Field(None, ge=0, le=255, description="Camera gain (0-255)")

    model_config = ConfigDict(
        json_schema_extra=camera_payload_ui([
            {"kind": "camera_device"},
            {"kind": "stream_profile", "bind": {"width": "width", "height": "height", "fps": "fps"}},
        ])
    )


class UVCCameraProbe(CameraProbe[USBCameraPayload]):
    """Adapt Runtime's discovery and profiles without starting a capture stream."""

    def __init__(self) -> None:
        """Initialize the per-probe non-empty format cache."""
        self._format_cache: dict[str, list[CameraFormat]] = {}

    @override
    async def discover(self, *, only_usable: bool = True) -> list[CameraDeviceInfo]:
        """Repair invalid Linux frame intervals, then discover USB devices off-loop.

        Returns:
            Device records with stable Runtime fingerprints.
        """

        def discover() -> list[CameraDeviceInfo]:
            from ._camera import UVCCamera  # noqa: PLC0415 - keep the capture backend lazy.

            fix_zero_frame_intervals()
            return [
                CameraDeviceInfo(fingerprint=device.hardware_payload, hardware_name=device.name)
                for device in UVCCamera.discover(only_usable=only_usable)
                if device.hardware_payload
            ]

        return await asyncio.to_thread(discover)

    @override
    async def query_formats(
        self, fingerprint: dict[str, Any], payload: USBCameraPayload | None = None
    ) -> list[CameraFormat]:
        """Query available formats using the stable discovered fingerprint.

        Returns:
            Available width, height and frame-rate combinations.
        """
        _ = payload
        cache_key = json.dumps(fingerprint, sort_keys=True)
        if (cached := self._format_cache.get(cache_key)) is not None:
            return list(cached)

        from ._camera import UVCCamera  # noqa: PLC0415 - keep the capture backend lazy.

        profiles = await asyncio.to_thread(UVCCamera.query_formats, fingerprint)
        formats = list(starmap(CameraFormat, profiles))
        if formats:
            self._format_cache[cache_key] = formats
        return list(formats)

    @override
    async def is_online(self, fingerprint: dict[str, Any], payload: USBCameraPayload) -> bool:
        """Check whether the saved identity resolves to an attached device.

        Returns:
            Whether the driver's ambiguity-safe resolver matches an attached device.
        """
        _ = payload
        from ._camera import UVCCamera  # noqa: PLC0415 - keep the capture backend lazy.

        return await asyncio.to_thread(UVCCamera.is_online, fingerprint)


def build_camera(camera: CatalogCamera[USBCameraPayload]) -> Camera:
    """Build an unconnected UVC camera; Studio owns its shared publisher.

    Returns:
        A configurable Runtime UVC camera, without opening hardware.
    """
    from ._camera import UVCCamera  # noqa: PLC0415 - keep the capture backend lazy.

    payload = camera.payload
    return UVCCamera(device=camera.fingerprint, width=payload.width, height=payload.height, fps=payload.fps)


def register_physicalai_studio_plugin(registry: CatalogRegistry) -> None:
    """Register the existing persisted `usb_camera` type."""
    registry.register_camera(
        CameraCatalogDefinition(
            type="usb_camera",
            display_name="USB Camera",
            camera_payload=USBCameraPayload,
            camera_builder=build_camera,
            probe=UVCCameraProbe(),
        )
    )
