# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Backward-compatible RealSense discovery module forwarded to the plugin."""

from physicalai.capture.plugins import load_camera_plugin


def __getattr__(name: str) -> object:
    return getattr(load_camera_plugin("physicalai_realsense_plugin._discover", "realsense"), name)
