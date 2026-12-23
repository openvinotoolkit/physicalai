# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Device discovery types and utilities."""

from __future__ import annotations

import contextlib
from typing import Any

from pydantic import BaseModel, Field


class DeviceInfo(BaseModel):
    """Metadata about a discovered camera device.

    Returned by :meth:`~physicalai.capture.camera.Camera.discover` and
    :func:`discover_all`.
    """

    device_id: str = Field(description="Backend-specific identifier (e.g. '/dev/video0', index, IP address).")
    index: int = Field(description="Numeric device index when one exists for the backend.")
    name: str = Field(default="", description="Human-readable name (e.g. 'Logitech C920', 'D435').")
    driver: str = Field(default="", description="Backend that found the device (e.g. 'v4l2', 'realsense').")
    hardware_payload: dict[str, Any] | None = Field(
        default=None,
        description="Backend-specific identifying fields (e.g. serial, USB bus path, sensor port). Shape and "
        "presence vary by backend and device; there is no guaranteed key, and no field of it is guaranteed "
        "stable across reboot/replug/port-change. Callers resolve a device by handing this back to the "
        "backend, which finds the best match -- an unambiguous match is not guaranteed either.",
    )
    manufacturer: str | None = Field(default=None, description="Device manufacturer (e.g. 'Intel', 'Basler').")
    model: str | None = Field(default=None, description="Device model when available.")
    metadata: dict[str, Any] | None = Field(default=None, description="Backend-specific extras.")


def discover_all(*, only_usable: bool = True) -> dict[str, list[DeviceInfo]]:
    """Discover available cameras across all supported camera types.

    Each camera type is tried independently; failures are silently
    skipped so that a missing SDK does not prevent discovery of other
    camera types.

    Args:
        only_usable: When True (default), only return devices that can
            actually be opened.  For UVC cameras, devices already in use
            by another process will not appear in the results.  Set to
            False to include all detected devices regardless of
            availability.  Only applies to backends that support this
            filter (currently UVC).

    Returns:
        Dict mapping camera type name to list of discovered devices.
        Types that are not installed or find no devices return an
        empty list.
    """
    from physicalai.capture.plugins import load_camera_plugin  # noqa: PLC0415

    results: dict[str, list[DeviceInfo]] = {}

    with contextlib.suppress(Exception):
        results["uvc"] = load_camera_plugin("physicalai_uvc_plugin", "uvc").discover_uvc(only_usable=only_usable)

    with contextlib.suppress(Exception):
        results["ip"] = load_camera_plugin("physicalai_ip_camera_plugin", "ip").IPCamera.discover()

    with contextlib.suppress(Exception):
        results["realsense"] = load_camera_plugin("physicalai_realsense_plugin", "realsense").RealSenseCamera.discover()

    with contextlib.suppress(Exception):
        results["basler"] = load_camera_plugin("physicalai_basler_plugin", "basler").BaslerCamera.discover()

    return results
