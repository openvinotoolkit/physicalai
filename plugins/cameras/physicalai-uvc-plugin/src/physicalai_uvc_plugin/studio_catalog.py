# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""USB camera catalog; importing it does not access a camera or load its SDK."""

from __future__ import annotations

import asyncio
import json
from functools import cache
from itertools import starmap
from typing import TYPE_CHECKING, Any, override

from physicalai_studio_plugin import (
    CameraCatalogDefinition,
    CameraDeviceInfo,
    CameraFormat,
    CameraProbe,
    camera_payload_ui,
)
from pydantic import BaseModel, ConfigDict, Field

from .frame_interval import fix_zero_frame_intervals

if TYPE_CHECKING:
    from physicalai_studio_plugin import CatalogCamera, CatalogRegistry

    from physicalai.capture import Camera


class USBCameraPayload(BaseModel):
    """Configuration for WebcamCaptureNokhwa."""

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


@cache
def _query_formats(fingerprint: str) -> list[CameraFormat]:
    from ._camera import UVCCamera  # ruff: ignore[import-outside-top-level] - load the native backend only on demand.

    # Repeated native format queries can block an active camera on macOS.
    return list(starmap(CameraFormat, UVCCamera.query_formats(json.loads(fingerprint))))


class UVCCameraProbe(CameraProbe[USBCameraPayload]):
    """Adapt Runtime's discovery and profiles without starting a capture stream."""

    @override
    async def discover(self, *, only_usable: bool = True) -> list[CameraDeviceInfo]:
        """Repair invalid Linux frame intervals, then discover USB devices off-loop.

        Returns:
            Device records with stable Runtime fingerprints.
        """

        def discover() -> list[CameraDeviceInfo]:
            from ._camera import UVCCamera  # ruff: ignore[import-outside-top-level] - native capture SDK remains lazy.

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
        """Query cached formats using the stable discovered fingerprint.

        Returns:
            Available width, height and frame-rate combinations.
        """
        _ = payload
        key = json.dumps(fingerprint, sort_keys=True, separators=(",", ":"))
        return await asyncio.to_thread(_query_formats, key)

    @override
    async def is_online(self, fingerprint: dict[str, Any], payload: USBCameraPayload) -> bool:
        """Check identity without hiding a device that is already in use.

        Returns:
            Whether discovery contains the selected fingerprint.
        """
        _ = payload
        return any(device.fingerprint == fingerprint for device in await self.discover(only_usable=False))


def build_camera(camera: CatalogCamera[USBCameraPayload]) -> Camera:
    """Build an unconnected UVC camera; Studio owns its shared publisher.

    Returns:
        A configurable Runtime UVC camera, without opening hardware.
    """
    from ._camera import UVCCamera  # ruff: ignore[import-outside-top-level] - native capture SDK remains lazy.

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
