# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Backward-compatible RealSense driver module forwarded to the plugin."""

from typing import TYPE_CHECKING

from physicalai.capture.plugins import load_camera_plugin

if TYPE_CHECKING:
    from physicalai_realsense_plugin import RealSenseCamera

__all__ = ["RealSenseCamera"]


def __getattr__(name: str) -> object:
    return getattr(load_camera_plugin("physicalai_realsense_plugin._camera", "realsense"), name)
