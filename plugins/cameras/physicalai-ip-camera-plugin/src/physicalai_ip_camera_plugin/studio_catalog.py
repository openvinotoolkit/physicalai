# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Studio catalog entry for Runtime-provided IP cameras."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Protocol

from physicalai_studio_plugin import (
    CameraCatalogDefinition,
    CatalogCamera,
    camera_payload_ui,
)
from pydantic import BaseModel, ConfigDict, Field

if TYPE_CHECKING:
    from ._camera import IPCamera


class _CameraCatalogRegistry(Protocol):
    """Subset of the combined Studio registry used by this plugin."""

    def register_camera(self, definition: CameraCatalogDefinition[Any]) -> None:
        """Register a camera definition."""


class IPCameraPayload(BaseModel):
    """Endpoint and requested stream profile for an IP camera."""

    url: str = Field(
        min_length=1,
        title="Stream URL",
        description="RTSP, HTTP, or HTTPS endpoint for the camera stream.",
    )
    width: int | None = Field(
        default=None,
        ge=160,
        le=4096,
        description="Requested frame width in pixels.",
    )
    height: int | None = Field(
        default=None,
        ge=120,
        le=2160,
        description="Requested frame height in pixels.",
    )
    fps: int = Field(
        default=25,
        ge=1,
        le=60,
        description="Requested frame rate in frames per second.",
    )

    model_config = ConfigDict(
        json_schema_extra=camera_payload_ui(
            [{"kind": "field", "name": "url", "fingerprint_key": "url"}],
            form_defaults={"width": 640, "height": 480, "fps": 30, "url": ""},
        ),
    )


def build_ip_camera(camera: CatalogCamera[IPCameraPayload]) -> IPCamera:
    """Build the plain Runtime camera; Studio adds shared transport separately.

    Returns:
        An unshared Runtime :class:`IPCamera` for Studio to own and wrap.
    """
    from ._camera import IPCamera  # ruff: ignore[import-outside-top-level] - keep the capture backend lazy.

    payload = camera.payload
    if not isinstance(payload, IPCameraPayload):
        payload = IPCameraPayload.model_validate(payload)
    return IPCamera(url=payload.url, width=payload.width, height=payload.height, fps=payload.fps)


_IP_CAMERA_DEFINITION = CameraCatalogDefinition(
    type="ipcam",
    display_name="IP Camera",
    camera_payload=IPCameraPayload,
    camera_builder=build_ip_camera,
)


def register_physicalai_studio_plugin(registry: _CameraCatalogRegistry) -> None:
    """Register the IP camera type with Physical AI Studio."""
    registry.register_camera(_IP_CAMERA_DEFINITION)
