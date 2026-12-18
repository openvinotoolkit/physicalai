# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Backward-compatible V4L2 API forwarded to the UVC plugin."""

from typing import TYPE_CHECKING

from physicalai.capture.plugins import load_camera_plugin

if TYPE_CHECKING:
    from physicalai_uvc_plugin.v4l2 import V4L2Camera, V4L2CameraControls, discover_v4l2

__all__ = ["V4L2Camera", "V4L2CameraControls", "discover_v4l2"]


def __getattr__(name: str) -> object:
    if name in __all__:
        return getattr(load_camera_plugin("physicalai_uvc_plugin.v4l2", "uvc"), name)
    msg = f"module {__name__!r} has no attribute {name!r}"
    raise AttributeError(msg)
