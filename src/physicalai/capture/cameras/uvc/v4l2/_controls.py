# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Backward-compatible V4L2 controls module forwarded to the UVC plugin."""

from typing import TYPE_CHECKING

from physicalai.capture.plugins import load_camera_plugin

if TYPE_CHECKING:
    from physicalai_uvc_plugin.v4l2 import V4L2CameraControls

__all__ = ["V4L2CameraControls"]


def __getattr__(name: str) -> object:
    return getattr(load_camera_plugin("physicalai_uvc_plugin.v4l2._controls", "uvc"), name)
