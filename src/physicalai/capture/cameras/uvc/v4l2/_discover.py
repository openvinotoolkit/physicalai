# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Backward-compatible V4L2 discovery module forwarded to the UVC plugin."""

from physicalai.capture.plugins import load_camera_plugin


def __getattr__(name: str) -> object:
    return getattr(load_camera_plugin("physicalai_uvc_plugin.v4l2._discover", "uvc"), name)
